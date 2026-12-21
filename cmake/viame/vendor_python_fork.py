#!/usr/bin/env python3
"""Vendor a python fork into the `viame` package, under a name we own.

Run at build time from `packages/pytorch-libs/<fork>`, so the submodule stays
a clean checkout and an upstream merge never conflicts with this rewrite.

Used for `rfdetr` and `sam2`, whose PyPI names resolve to different software.

Imports are rewritten rather than aliased: with the real package installed,
an alias would let the vendored code's own imports resolve against *that*
copy through the path finder. A fork VIAME patches gets its patch overlay
applied first. `.yaml` is rewritten too -- sam2 names modules in Hydra
configs, and renaming without them gives a package that imports and then
fails at model construction.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def import_rules(name, target):
    """Rewrites for python import statements naming `name`.

    Ordered longest-first so `from x.y import` is not half-matched by the
    `from x import` rule.
    """
    n = re.escape(name)
    parent = target.rsplit(".", 1)[0]
    return [
        (re.compile(rf"(?m)^(\s*)from {n}\.(\S+) import "),
         lambda m: f"{m.group(1)}from {target}.{m.group(2)} import "),
        (re.compile(rf"(?m)^(\s*)from {n} import "),
         lambda m: f"{m.group(1)}from {target} import "),
        # `import a.b.c` without an `as` binds `a`; rewriting it would bind
        # `viame` instead and break every use of the old name. Checked for
        # each fork before adding it here.
        (re.compile(rf"(?m)^(\s*)import {n}\.(\S+) as "),
         lambda m: f"{m.group(1)}import {target}.{m.group(2)} as "),
        (re.compile(rf"(?m)^(\s*)import {n}[ \t]*$"),
         lambda m: f"{m.group(1)}from {parent} import {name}"),
        (re.compile(rf"(?m)^(\s*)import {n} as (\w+)[ \t]*$"),
         lambda m: f"{m.group(1)}import {target} as {m.group(2)}"),
        # `import a.b.c` binds `a` and loads `a.b.c`. Rewritten as written it
        # would bind `viame` instead, so the submodule is loaded under a
        # throwaway name and `a` bound to the vendored package, whose `b.c`
        # attribute the load has set.
        (re.compile(rf"(?m)^(\s*)import {n}\.([\w.]+)[ \t]*(#.*)?$"),
         lambda m: f"{m.group(1)}import {target}.{m.group(2)} as "
                   f"_vendored_submodule; from {parent} import {name}"),
    ]


def string_rule(name, target):
    """Module paths written as strings: `import_module("x.y")` and friends.

    Only where an identifier follows the dot: `"sam3.1"` is a version, and
    `"sam3.1_config.json"` a file, not modules.
    """
    return (re.compile(rf"([\"']){re.escape(name)}\.(?=[A-Za-z_])"),
            lambda m: f"{m.group(1)}{target}.")


def config_rules(name, target):
    """Dotted paths in configuration data, not python.

    sam2 resolves its model graph through Hydra, so 125 `_target_: sam2.x.Y`
    lines in its YAML name modules the same way an import does, and
    `initialize_config_module("sam2")` registers the config package itself by
    name. Renaming the package without these gives a package that imports and
    then fails at model construction, which is a worse failure than not
    building.
    """
    n = re.escape(name)
    return [
        (re.compile(rf"(_target_:\s*){n}\."), lambda m: f"{m.group(1)}{target}."),
        # Hydra's search path for a config package, `pkg://litdet.configs`
        (re.compile(rf"(pkg://){n}(?=[./\"'\s]|$)"),
         lambda m: f"{m.group(1)}{target}"),
        (re.compile(rf"(initialize_config_module\(\s*[\"']){n}([\"'])"),
         lambda m: f"{m.group(1)}{target}{m.group(2)}"),
    ]


def leftover_re(name):
    n = re.escape(name)
    return re.compile(rf"(?m)^\s*(from {n}[\s.]|import {n}[\s.]|import {n}$)")


def rewrite(text, name, target, is_config):
    """Returns (text, imports rewritten, other references rewritten)."""
    imports = other = 0
    if not is_config:
        for pattern, repl in import_rules(name, target):
            text, n = pattern.subn(repl, text)
            imports += n
        pattern, repl = string_rule(name, target)
        text, n = pattern.subn(repl, text)
        other += n
    for pattern, repl in config_rules(name, target):
        text, n = pattern.subn(repl, text)
        other += n
    return text, imports, other


def rewrite_all(text, renames, is_config):
    """`rewrite` for each `(name, target)` in turn."""
    imports = other = 0
    for name, target in renames:
        text, n_imp, n_oth = rewrite(text, name, target, is_config)
        imports += n_imp
        other += n_oth
    return text, imports, other


def fork_root(source):
    """The checkout `source` is in -- the nearest directory with a `.git`
    (a submodule's is a file) -- or None."""
    root = Path(source)
    while root.parent != root and not (root / ".git").exists():
        root = root.parent
    return None if root == root.parent else root


def symlink_stubs(root, git="git"):
    """`{path: target}`, relative to `root`, for each file git records as a
    symlink (mode 120000) that the working tree holds as a plain file.

    Without symlink support git writes the link's target path as the file's
    contents. A real link is left out: reading through it already gives the
    target. So is a stub whose target is missing or outside the checkout.
    Without git, nothing is resolved and the stubs are copied as they are.
    """
    try:
        listed = subprocess.run([git, "-C", str(root), "ls-files", "-s", "-z"],
                                capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    top = Path(root).resolve()
    stubs = {}
    for entry in listed.split(b"\0"):
        if not entry.startswith(b"120000 "):
            continue
        rel = Path(entry.split(b"\t", 1)[1].decode("utf-8"))
        stub = Path(root) / rel
        if stub.is_symlink() or not stub.is_file():
            continue
        link = stub.read_text(encoding="utf-8", errors="replace").strip()
        target = (stub.parent / link).resolve()
        if target.is_file() and top in target.parents:
            stubs[rel] = target.relative_to(top)
    return stubs


CONFIG_SUFFIXES = (".yaml", ".yml")
TEXT_SUFFIXES = (".py",) + CONFIG_SUFFIXES


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="the fork's package directory")
    p.add_argument("--patches",
                   help="a directory of whole-file replacements to overlay on "
                        "the source before rewriting; `packages/patches/<fork>`")
    p.add_argument("--diff",
                   help="a unified diff to apply to the source before "
                        "rewriting; `packages/patches/<fork>.patch`. Applied "
                        "to the staged copy, so the submodule is not touched")
    p.add_argument("--name", required=True, help="the fork's own package name, e.g. sam2")
    p.add_argument("--target", required=True, help="where it lands, e.g. viame.sam2")
    p.add_argument("--also", action="append", default=[], metavar="NAME=TARGET",
                   help="another top-level name the fork's code imports, and "
                        "where it is vendored; for a fork that installs more "
                        "than one package, e.g. foundation-stereo's `core` "
                        "and `depth_anything`. Repeatable")
    p.add_argument("--extra-dir", action="append", default=[], metavar="SRC=REL",
                   help="a directory outside --source to vendor as REL "
                        "beneath it, rewritten the same way; e.g. DEIMv2's "
                        "`configs` as `deimv2.configs`. Repeatable")
    p.add_argument("--git", default="git",
                   help="the git that applies --diff and lists symlinks; CMake "
                        "passes the one it found, since a Windows build shell need "
                        "not have git on PATH")
    p.add_argument("--licence", help="LICENSE to copy beside the vendored code")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    source = Path(args.source)
    if not (source / "__init__.py").is_file():
        raise SystemExit(
            f"vendor_python_fork: {source} has no __init__.py.\n"
            f"  The submodule is probably not checked out:\n"
            f"    git submodule update --init <its path>")

    output = Path(args.output)
    staged = output.with_name(output.name + ".staging")
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)

    # The patch overlay first, so the rewrite sees patched text. A fork VIAME
    # patches has whole files copied over its source before it is built, and
    # vendoring the raw submodule instead would silently drop those edits.
    patched = set()
    if args.patches:
        patches = Path(args.patches)
        if not patches.is_dir():
            raise SystemExit(f"vendor_python_fork: {patches} is not a directory")
        for src in sorted(patches.rglob("*")):
            if src.is_dir() or "__pycache__" in src.parts:
                continue
            patched.add(src.relative_to(patches))

    diff = Path(args.diff) if args.diff else None

    if diff is not None and not diff.is_file():
        raise SystemExit(f"vendor_python_fork: no such diff: {diff}")

    renames = [(args.name, args.target)]
    for spec in args.also:
        name, sep, target = spec.partition("=")
        if not sep or not name or not target:
            raise SystemExit(f"vendor_python_fork: --also takes NAME=TARGET, not {spec}")
        renames.append((name, target))
    leftovers = [(name, leftover_re(name)) for name, _ in renames]
    files = imports = others = 0
    # A unified diff needs the *whole* fork on disk to apply against, because
    # its paths are relative to the fork root and this vendors a subdirectory
    # of it. So the fork is copied to a scratch tree, patched there, and the
    # rewrite reads the subdirectory out of that -- the submodule is never
    # touched, which is the same promise the overlay makes.
    root = fork_root(source)
    if diff is not None:
        if root is None:
            raise SystemExit(
                f"vendor_python_fork: cannot find the fork root above {source}")

        scratch = output.with_name(output.name + ".patched")
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.copytree(root, scratch, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", ".git"))

        # The scratch copy is not a repository, but a build tree inside the
        # VIAME checkout puts it inside one. There `git apply` reads a git
        # diff's paths from that repository's top and skips every path
        # outside the current directory -- all of them -- and exits 0: the
        # 0.23.8 win_amd64 build vendored sam3 and sleap-nn unpatched that
        # way. A ceiling above the copy keeps git from finding the checkout,
        # and a skip that happens anyway is an error.
        apply_env = dict(os.environ,
                         GIT_CEILING_DIRECTORIES=str(scratch.resolve().parent))

        def git_apply(*flags):
            run = subprocess.run(
                [args.git, "apply", "--verbose", *flags, "--ignore-whitespace",
                 str(diff.resolve())],
                cwd=scratch, env=apply_env, capture_output=True, text=True)
            if "Skipped patch" in run.stderr:
                raise SystemExit(
                    f"vendor_python_fork: git skipped files of {diff} in "
                    f"{scratch}; it is applying them relative to some other "
                    f"directory.\n{run.stderr}")
            return run

        # Already in? The copy came from a working tree the build may have
        # patched in place for the wheel, so the diff is often applied
        # already. `--reverse --check` is the question "would undoing this
        # work", which is only true when it is.
        already = git_apply("--reverse", "--check")

        if already.returncode != 0:
            applied = git_apply()

            if applied.returncode != 0:
                raise SystemExit(
                    f"vendor_python_fork: could not apply {diff} to a copy of "
                    f"{root}.\n"
                    f"  The submodule has probably moved and the diff needs "
                    f"rebuilding.\n{applied.stderr}")

        source = scratch / source.relative_to(root)

    # Symlinks the fork commits arrive as plain files holding the link's
    # target path where git checks out without them, as on Windows by
    # default: sam2's four root `sam2_hiera_*.yaml` came out of the 0.23.7
    # win_amd64 wheels as 30-byte stubs. Ask git which paths are links and
    # copy what they point at. In the scratch tree when there is one, so a
    # diff that touches the target is honoured.
    stubs = {}
    if root is not None:
        on_disk = scratch if diff is not None else root
        stubs = {on_disk / rel: on_disk / target
                 for rel, target in symlink_stubs(root, args.git).items()}

    trees = [(source, Path())]
    for spec in args.extra_dir:
        src_dir, sep, rel_dir = spec.partition("=")
        if not sep or not Path(src_dir).is_dir():
            raise SystemExit(f"vendor_python_fork: --extra-dir takes SRC=REL "
                             f"with SRC a directory, not {spec}")
        trees.append((Path(src_dir), Path(rel_dir)))

    for src, rel in ((s, base / s.relative_to(tree))
                     for tree, base in trees for s in sorted(tree.rglob("*"))):
        if "__pycache__" in src.parts:
            continue
        dst = staged / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = stubs.get(src, src)
        if rel in patched:
            src = Path(args.patches) / rel        # the patched copy wins
        if src.suffix in TEXT_SUFFIXES:
            text = src.read_text(encoding="utf-8", errors="surrogateescape")
            text, n_imp, n_oth = rewrite_all(text, renames,
                                             src.suffix in CONFIG_SUFFIXES)
            if src.suffix == ".py":
                for name, leftover in leftovers:
                    bad = leftover.findall(text)
                    if bad:
                        raise SystemExit(
                            f"vendor_python_fork: {rel} still imports `{name}` "
                            f"after the rewrite: {bad[:3]}\n"
                            f"  An import form this script does not know about "
                            f"has appeared upstream; add a rule for it.")
            dst.write_text(text, encoding="utf-8", errors="surrogateescape")
            files += 1
            imports += n_imp
            others += n_oth
        else:
            shutil.copy2(src, dst)

    if args.licence and Path(args.licence).is_file():
        shutil.copy2(args.licence, staged / "LICENSE")

    def _clean_scratch():
        if diff is not None:
            shutil.rmtree(output.with_name(output.name + ".patched"),
                          ignore_errors=True)

    if output.is_dir() and _same(staged, output):
        shutil.rmtree(staged)
        _clean_scratch()
        print(f"  {args.target}: unchanged ({files} files)")
        return 0
    shutil.rmtree(output, ignore_errors=True)
    staged.rename(output)
    _clean_scratch()
    extra = f", {len(patched)} patched" if patched else ""
    if diff is not None:
        extra += f", {diff.name} applied"
    print(f"  {args.target}: vendored {files} files{extra}, "
          f"{imports} imports and {others} module paths rewritten")
    return 0


def _same(a, b):
    a_files = {p.relative_to(a) for p in a.rglob("*") if p.is_file()}
    b_files = {p.relative_to(b) for p in b.rglob("*") if p.is_file()}
    if a_files != b_files:
        return False
    return all((a / r).read_bytes() == (b / r).read_bytes() for r in a_files)


if __name__ == "__main__":
    sys.exit(main())
