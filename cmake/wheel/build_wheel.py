#!/usr/bin/env python3
"""Build a PEP 427 wheel from a VIAME install prefix.

The wheel's contents are *data*, not code: `contents.txt` beside this file
says which paths of the install prefix go in and where they land. That is the
whole reason this is written the way it is -- `main` installs a `kwiver`
package beside `viame` and 65 separate shared libraries, `lite` installs one
`viame` package and a single `libviame.so`, and the two branches have to share
this script so that merging one into the other is a change to a list rather
than a conflict in a builder.

Native libraries are not relocated. VIAME's extension modules already carry a
`$ORIGIN`-relative RUNPATH --

    $ORIGIN/../../../../../lib

-- which, from `site-packages/<pkg>/<sub>/x.so`, resolves to the environment's
`lib/`. A wheel can put a file exactly there through the `.data/data/` scheme,
so the libraries go to `<name>-<version>.data/data/lib/` and the RUNPATH that
worked in the install prefix keeps working in the installed wheel. See
`docs/wheels.md` for the layouts where that does not hold.

What *is* patched is the CUDA search path: RUNPATH entries are appended so
`libcudart` and friends come from the `nvidia/*` pip wheels torch installs
rather than from a system `/usr/local/cuda`. That needs `patchelf`, and
degrades to a note rather than a failure without it. See `add_cuda_rpath`.
"""

import argparse
import base64
import csv
import configparser
import hashlib
import io
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


# ----------------------------------------------------------------------------
# The contents file
#
#   include <glob> -> <destination>
#   exclude <glob>
#
# Globs are relative to the install prefix and matched against POSIX paths.
# `**` crosses directory separators; a trailing `/` on the destination means
# "a directory, keep the part of the path the glob's own directory prefix did
# not consume". Excludes are applied after includes and win, so a package can
# be taken whole and then thinned.
# ----------------------------------------------------------------------------

class Rule:
    __slots__ = ("action", "pattern", "dest", "lineno")

    def __init__(self, action, pattern, dest, lineno):
        self.action = action
        self.pattern = pattern
        self.dest = dest
        self.lineno = lineno


def read_contents(path):
    rules = []
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "->" in line:
            head, dest = (p.strip() for p in line.split("->", 1))
        else:
            head, dest = line, None
        parts = head.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"{path}:{lineno}: expected '<action> <glob>', got {raw!r}")
        action, pattern = parts[0], parts[1].strip()
        if action not in ("include", "exclude"):
            raise SystemExit(f"{path}:{lineno}: unknown action {action!r}")
        if action == "include" and not dest:
            raise SystemExit(f"{path}:{lineno}: an include needs '-> <destination>'")
        rules.append(Rule(action, pattern, dest, lineno))
    if not rules:
        raise SystemExit(f"{path}: no rules")
    return rules


def _translate(pattern):
    """Regex for a glob, capturing what the last `**` matches.

    The capture is what makes a destination directory work: `include
    lib/python3.*/site-packages/viame/** -> viame/` has to mean "whatever
    `**` matched is the path under `viame/`". Deriving that from the glob's
    leading literal directories instead -- which is what this did first --
    stops at the first wildcard, so `python3.*` left `python3.10/site-packages`
    on the front of every destination and the wheel installed a `kwiver`
    package containing a `kwiver` package.
    """
    out, i = [], 0
    stars = [j for j in range(len(pattern)) if pattern.startswith("**", j)]
    last = stars[-1] if stars else -1
    while i < len(pattern):
        if i == last:
            if pattern.startswith("**/", i):
                out.append("(?:(.*)/)?")
                i += 3
            else:
                out.append("(.*)")
                i += 2
        elif pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z"), last >= 0


def _match(pattern, rel):
    """True if `rel` matches `pattern`."""
    return _translate(pattern)[0].match(rel) is not None


def _match_tail(pattern, rel):
    """(matched, tail) -- `tail` is what the last `**` consumed, else None."""
    rx, has_star = _translate(pattern)
    m = rx.match(rel)
    if not m:
        return False, None
    if not has_star:
        return True, None
    return True, (m.group(1) or "")


def _static_prefix(pattern):
    """The leading directories of a glob that contain no wildcard.

    Only used to avoid walking the whole prefix; it is not what decides a
    destination path any more. See `_translate`.
    """
    parts = []
    for part in pattern.split("/"):
        if any(ch in part for ch in "*?["):
            break
        parts.append(part)
    return "/".join(parts)


def read_manifest(path):
    """The set of files a build installed, from CMake's `install_manifest.txt`.

    An install prefix is an accumulation: `make install` only ever adds, so a
    prefix that has been built into for months holds files whose sources were
    deleted long ago. Selecting a wheel's contents by walking it therefore
    packs other builds' leavings. On this branch that was twelve files --
    two `.bak_prereid` backups, `video_io/image_viewer.py` and
    `video_io/pil_image_io.py` at the path they had before the `image_io`
    split moved them, and a `viame/home/local/.../core.py` tree left by a
    build that resolved an absolute path as a relative one.

    None of them would have broken the wheel, which is what makes this worth
    a filter rather than a cleanup: a stale module that still imports is how
    a package ends up shipping code nobody can find in the tree.
    """
    manifest = Path(path)
    if not manifest.is_file():
        # The manifest only exists after an install, and a superbuild may put
        # it somewhere other than the top of the build tree. Missing is not
        # fatal: the filter is an improvement on walking the prefix, not a
        # precondition for building a wheel. Said loudly, because without it
        # the wheel can carry files from builds whose sources are gone.
        print(f"  note: {path} does not exist, so the wheel is selected by "
              f"walking the prefix. Anything an earlier build left there and "
              f"the contents file matches will be packed.", file=sys.stderr)
        return None

    files = set()
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if line:
            files.add(str(Path(line).resolve()))
    if not files:
        raise SystemExit(f"{path}: empty manifest")
    return files


def select(prefix, rules, data_dir, scripts_dir=None, manifest=None):
    """Return {wheel-relative path: source Path}.

    Two placeholders, being the two install schemes this needs.

    `{data}` is `<name>-<version>.data/data`, which pip unpacks into the
    environment prefix. `{data}/lib/` is therefore `<env>/lib`, the one place
    a wheel can put a shared library where an `$ORIGIN/../../../../../lib`
    RUNPATH will find it.

    `{scripts}` is `<name>-<version>.data/scripts`, unpacked into `<env>/bin`
    and marked executable. It is deliberately **not** spelled
    `{data}/scripts`: that is `.data/data/scripts`, which installs to
    `<env>/scripts`, a directory nothing looks in. It packs, the mode bits
    are right, and the command is simply not on the PATH.
    """
    prefix = Path(prefix)
    if not prefix.is_dir():
        raise SystemExit(f"{prefix}: not a directory")

    chosen = {}
    skipped = []
    for rule in (r for r in rules if r.action == "include"):
        base = _static_prefix(rule.pattern)
        root = prefix / base if base else prefix
        if not root.exists():
            print(f"  note: nothing at {base or '.'} for line {rule.lineno}", file=sys.stderr)
            continue
        walk = root.rglob("*") if root.is_dir() else [root]
        hits = 0
        for src in walk:
            if not src.is_file() or src.is_symlink():
                continue
            rel = src.relative_to(prefix).as_posix()
            matched, tail = _match_tail(rule.pattern, rel)
            if not matched:
                continue
            if manifest is not None and str(src.resolve()) not in manifest:
                skipped.append(rel)
                continue
            rule_dest = rule.dest.replace("{data}", data_dir)
            if scripts_dir is not None:
                rule_dest = rule_dest.replace("{scripts}", scripts_dir)
            if rule_dest.endswith("/"):
                # No `**` in the pattern means the glob names files in one
                # directory, so the file's own name is the tail. A shared
                # library goes under its SONAME, which is what its dependants
                # ask the loader for; see `soname`.
                if tail is None:
                    so = soname(src) if ".so" in src.name else None
                    dest = rule_dest + (so or src.name)
                else:
                    dest = rule_dest + tail
            else:
                dest = rule_dest
            chosen[dest] = src
            hits += 1
        if not hits:
            print(f"  note: line {rule.lineno} matched nothing: {rule.pattern}", file=sys.stderr)

    for rule in (r for r in rules if r.action == "exclude"):
        for dest in [d for d, s in chosen.items()
                     if _match(rule.pattern, s.relative_to(prefix).as_posix())]:
            del chosen[dest]

    # Report only what an exclude rule would not have dropped anyway. Most of
    # what a prefix holds beyond its manifest is `__pycache__`, and burying
    # the interesting entries under three hundred of those is the same as not
    # reporting them.
    notable = [rel for rel in skipped
               if not any(_match(r.pattern, rel)
                          for r in rules if r.action == "exclude")]
    if notable:
        print(f"  {len(notable)} file(s) in the prefix but not in this build's "
              f"install manifest, left out:", file=sys.stderr)
        for rel in sorted(notable)[:12]:
            print(f"    {rel}", file=sys.stderr)
        if len(notable) > 12:
            print(f"    ... and {len(notable) - 12} more", file=sys.stderr)

    if not chosen:
        raise SystemExit(
            f"the contents file selected no files under {prefix}.\n"
            f"Every rule naming a path that is not there usually means the "
            f"contents file is for another platform: a windows install has "
            f"viame.exe and Lib/site-packages, not bin/viame and "
            f"lib/python3.X, so it needs contents-windows.txt.")
    return chosen


# ----------------------------------------------------------------------------
# SONAME
#
# A shared library has to be packed under the name its dependants ask for,
# which is its SONAME and not necessarily its filename. In an install prefix
# the two are bridged by a symlink -- `libviame.so.1 -> libviame.so.1.0.0` --
# and a wheel cannot rely on carrying symlinks, so the real file is packed
# under the SONAME instead. Packing three copies under all three names would
# also work and would cost 105 MB for one 52 MB library.
#
# `main` does not need this and `lite` does: there `libvital_types.so.2.4.1`
# is its own SONAME, here `libviame.so.1.0.0`'s is `libviame.so.1`. The first
# version of this script skipped symlinks and packed real files under their
# own names, which is why the lite wheel built, installed, and failed at
# import with `libviame.so.1: cannot open shared object file`.
#
# Read here rather than shelled out to `objdump` so that building a wheel
# needs nothing but python.
# ----------------------------------------------------------------------------

def elf_info(path):
    """`path`'s SONAME, DT_NEEDED list and the symbol versions it requires.

    Returns `{"soname", "needed", "versions"}`, or None if `path` is not a
    64-bit ELF. `versions` maps a library name to the set of version labels
    this object asks it for -- `libc.so.6` -> `{"GLIBC_2.35", ...}` -- which
    is what decides the manylinux tag.

    Pure python on purpose: the wheel is built wherever VIAME was, and
    requiring binutils to package it would be a new build dependency for
    something this small. Checked against `objdump -p` on every ELF in the
    wheel; see `--audit` output.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return None
    if data[4] != 2:            # 64-bit only; VIAME ships no 32-bit library
        return None
    endian = "<" if data[5] == 1 else ">"
    u16 = lambda o: struct.unpack_from(endian + "H", data, o)[0]
    u32 = lambda o: struct.unpack_from(endian + "I", data, o)[0]
    u64 = lambda o: struct.unpack_from(endian + "Q", data, o)[0]

    e_phoff, e_phentsize, e_phnum = u64(0x20), u16(0x36), u16(0x38)
    loads, dynamic = [], None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(data):
            return None
        p_type = struct.unpack_from(endian + "I", data, off)[0]
        p_offset, p_vaddr = u64(off + 0x08), u64(off + 0x10)
        p_filesz = u64(off + 0x20)
        if p_type == 1:                       # PT_LOAD
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 2:                     # PT_DYNAMIC
            dynamic = (p_offset, p_filesz)
    if not dynamic:
        return None

    def to_offset(vaddr):
        for v, o, sz in loads:
            if v <= vaddr < v + sz:
                return o + (vaddr - v)
        return None

    d_off, d_size = dynamic
    strtab = name_off = verneed = None
    needed_offs = []
    for i in range(d_size // 16):
        o = d_off + i * 16
        if o + 16 > len(data):
            break
        tag, val = u64(o), u64(o + 8)
        if tag == 0:                          # DT_NULL
            break
        if tag == 1:                          # DT_NEEDED
            needed_offs.append(val)
        elif tag == 5:                        # DT_STRTAB
            strtab = val
        elif tag == 14:                       # DT_SONAME
            name_off = val
        elif tag == 0x6ffffffe:               # DT_VERNEED
            verneed = val
    if strtab is None:
        return None
    base = to_offset(strtab)
    if base is None:
        return None

    def string(off):
        end = data.find(b"\0", base + off)
        return (data[base + off:end].decode("ascii", "replace")
                if end >= 0 else "")

    info = {
        "soname": (string(name_off) or None) if name_off is not None else None,
        "needed": [s for s in (string(o) for o in needed_offs) if s],
        "versions": {},
    }

    # DT_VERNEED is a chain of Elf64_Verneed, each with its own chain of
    # Elf64_Vernaux. This is where `GLIBC_2.35` actually lives -- the symbol
    # table records an index into it, not the string.
    vn = to_offset(verneed) if verneed is not None else None
    seen = 0
    while vn is not None and vn + 16 <= len(data) and seen < 256:
        seen += 1
        vn_cnt, vn_file, vn_aux, vn_next = (u16(vn + 2), u32(vn + 4),
                                            u32(vn + 8), u32(vn + 12))
        lib = string(vn_file)
        aux, want = vn + vn_aux, info["versions"].setdefault(lib, set())
        for _ in range(min(vn_cnt, 256)):
            if aux + 16 > len(data):
                break
            vna_name, vna_next = u32(aux + 8), u32(aux + 12)
            label = string(vna_name)
            if label:
                want.add(label)
            if not vna_next:
                break
            aux += vna_next
        if not vn_next:
            break
        vn += vn_next
    return info


def soname(path):
    """The ELF SONAME of `path`, or None if it has none or is not an ELF."""
    info = elf_info(path)
    return info["soname"] if info else None


# ----------------------------------------------------------------------------
# Stripping
#
# Symbol tables are ~40% of what this installs and there is no DWARF behind
# them. Stripped into a scratch copy, never in place: people run from the
# install prefix.
# ----------------------------------------------------------------------------

def strip_into(src, scratch, seen):
    """On Windows this is a no-op: MSVC puts debug information in a separate
    `.pdb`, so the binary is already what `strip` would leave behind, and
    there is no `strip` to run."""
    """A stripped copy of `src` under `scratch`, or `src` if stripping fails.

    Returns the path to pack. `seen` maps an already-stripped source to its
    copy so that a library packed under two names is only stripped once.
    """
    if src in seen:
        return seen[src]
    if WINDOWS:
        return src
    try:
        with open(src, "rb") as f:
            if f.read(4) != b"\x7fELF":
                seen[src] = src
                return src
    except OSError:
        seen[src] = src
        return src

    dst = scratch / f"{len(seen)}-{src.name}"
    try:
        shutil.copy2(src, dst)
        r = subprocess.run(["strip", "--strip-all", str(dst)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            # A library that will not strip is packed as it is rather than
            # failing the build; the size target is not worth a wheel that
            # cannot be produced on a machine without binutils.
            print(f"  note: strip failed for {src.name}: {r.stderr.strip()[:120]}",
                  file=sys.stderr)
            dst.unlink(missing_ok=True)
            seen[src] = src
            return src
    except (OSError, FileNotFoundError) as e:
        print(f"  note: cannot strip ({e}); packing unstripped", file=sys.stderr)
        seen[src] = src
        return src
    seen[src] = dst
    return dst


# ----------------------------------------------------------------------------
# CUDA from the pip wheels
#
# The binaries link `libcudart` and friends with no path for them, so a fresh
# environment finds whatever `/usr/local/cuda` holds, or nothing. torch ships
# those libraries as wheels; RUNPATH entries here point at them.
#
# Done when packing rather than at link time because the relative path
# differs per destination, and only the packer knows where a file lands.
# Existing entries are kept so `libviame` still resolves, and a component
# whose wheel is absent falls through to the system copy.
#
# Requires `patchelf` (on PyPI); degrades to a note without it.
# ----------------------------------------------------------------------------

# Where the nvidia wheels put their libraries, which differs by CUDA major:
# cu12 uses one directory per component, cu13 consolidated the core runtime
# into `nvidia/cu13/lib` and dropped the suffix on those distributions.
# Both sets are listed for either variant -- an entry that does not exist
# costs nothing, and it keeps resolving when torch and VIAME disagree.
# Windows keeps its DLLs in `bin` and only the import libraries in `lib`, so
# the directories a binary has to reach differ from the ELF case. Nothing is
# patched there in any event -- Windows has no RUNPATH, and the package's
# `__init__` calls `os.add_dll_directory` instead -- but the tag and the
# layout still have to be right.
WINDOWS = sys.platform == "win32"

CUDA_WHEEL_DIRS = {
    12: (
        "nvidia/cuda_runtime/lib",   # libcudart
        "nvidia/cublas/lib",         # libcublas, libcublasLt
        "nvidia/curand/lib",         # libcurand
        "nvidia/cudnn/lib",          # libcudnn and its engines
        "nvidia/cuda_nvrtc/lib",     # libnvrtc, via cudnn's JIT path
    ),
    13: (
        "nvidia/cu13/lib",           # libcudart, libcublas, libcurand, nvrtc
        "nvidia/cudnn/lib",          # still its own, still suffixed
    ),
}

if WINDOWS:
    CUDA_WHEEL_DIRS = {
        major: tuple(d[:-len("/lib")] + "/bin" for d in dirs)
        for major, dirs in CUDA_WHEEL_DIRS.items()
    }


def _env_relative(dest, dist, purelib):
    """Where a wheel entry lands under the environment prefix."""
    scripts = f"{dist}.data/scripts/"
    data = f"{dist}.data/data/"
    if dest.startswith(scripts):
        return "bin/" + dest[len(scripts):]
    if dest.startswith(data):
        return dest[len(data):]
    return f"{purelib}/{dest}"


def cuda_rpath_entries(dest, dist, purelib, major=None):
    """`$ORIGIN`-relative RUNPATH entries reaching the nvidia wheels."""
    here = posixpath.dirname(_env_relative(dest, dist, purelib))
    components = []
    for dirs in ([CUDA_WHEEL_DIRS[major]] if major in CUDA_WHEEL_DIRS
                 else CUDA_WHEEL_DIRS.values()):
        for c in dirs:
            if c not in components:
                components.append(c)
    return [f"$ORIGIN/{posixpath.relpath(f'{purelib}/{c}', here or '.')}"
            for c in components]


def add_cuda_rpath(path, dest, dist, purelib, state, major=None):
    """Append the nvidia wheel directories to `path`'s RUNPATH, in place.

    Windows has no RUNPATH. There the same job is done at import time by
    `_add_windows_dll_directories` in the package's `__init__`, so this does
    nothing rather than pretending to.
    """
    if WINDOWS:
        return False
    if state["patchelf"] is None:
        state["patchelf"] = shutil.which("patchelf") or False
    if not state["patchelf"]:
        state["skipped"] += 1
        return False
    try:
        current = subprocess.run([state["patchelf"], "--print-rpath", str(path)],
                                 capture_output=True, text=True)
        if current.returncode != 0:
            return False          # not a dynamic executable; nothing to do
        existing = [e for e in current.stdout.strip().split(":") if e]
        wanted = [e for e in cuda_rpath_entries(dest, dist, purelib, major)
                  if e not in existing]
        if not wanted:
            return False
        r = subprocess.run(
            [state["patchelf"], "--set-rpath", ":".join(existing + wanted), str(path)],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  note: patchelf failed on {dest}: {r.stderr.strip()[:120]}",
                  file=sys.stderr)
            return False
    except OSError as e:
        print(f"  note: patchelf unusable ({e})", file=sys.stderr)
        state["patchelf"] = False
        return False
    state["patched"] += 1
    return True


# ----------------------------------------------------------------------------
# The platform tag
#
# PyPI refuses `linux_x86_64`: a wheel has to say which glibc it needs, as a
# manylinux tag (PEP 600). The tag is computed from the binaries rather than
# declared, because a declared one that is wrong installs cleanly and then
# fails at import on the machine it was wrong about.
#
# `auditwheel` is the usual tool and is not used here. It assumes the native
# libraries sit inside the importable package, and this wheel's do not --
# `libviame.so.1` is in `.data/data/lib/` and the tools are in
# `.data/scripts/`. Pointed at that layout it would relocate the library into
# the package and rewrite the RUNPATHs, undoing the `$ORIGIN` paths that make
# CUDA resolve from the nvidia wheels. What it does that we want is two
# things -- compute the glibc floor, and check nothing outside the policy is
# relied on -- and both are done here directly.
# ----------------------------------------------------------------------------

# PEP 600's allowlist: what a manylinux wheel may expect the system to have.
# Anything else must be in the wheel or come from a declared dependency.
MANYLINUX_ALLOWLIST = frozenset({
    "libgcc_s.so.1", "libstdc++.so.6", "libm.so.6", "libdl.so.2",
    "librt.so.1", "libc.so.6", "libnsl.so.1", "libutil.so.1",
    "libpthread.so.0", "ld-linux-x86-64.so.2", "libresolv.so.2",
    "libX11.so.6", "libXext.so.6", "libXrender.so.1", "libICE.so.6",
    "libSM.so.6", "libGL.so.1", "libgobject-2.0.so.0",
    "libgthread-2.0.so.0", "libglib-2.0.so.0",
})

# Not in the allowlist, but not the system's to provide either: these arrive
# with a package this wheel declares a dependency on, at a path the RUNPATH
# already reaches. `libpython` is the interpreter running the import.
def _from_a_dependency(lib):
    return (lib.startswith(("libcud", "libcub", "libcur", "libnv", "libnccl"))
            or lib.startswith(("libtorch", "libpython")) or lib == "libc10.so")


def _version_key(label):
    """`GLIBC_2.35` -> `(2, 35)`; None for a label that is not a version."""
    _, _, rest = label.partition("_")
    if not rest or not rest[0].isdigit():
        return None
    try:
        return tuple(int(x) for x in rest.split("."))
    except ValueError:
        return None


def windows_tag():
    """The wheel platform tag for this Windows interpreter."""
    import sysconfig
    return (sysconfig.get_platform() or "win_amd64").replace("-", "_").replace(".", "_")


def audit_platform(paths, arch="x86_64"):
    """The manylinux tag `paths` need, and what they rely on from outside.

    Returns `(tag, floor, outside)`: the computed tag, the glibc version it
    encodes, and a mapping of library name -> how many objects need it for
    everything neither in the wheel, on the allowlist, nor from a declared
    dependency.
    """
    if WINDOWS:
        # No glibc to bound and no allowlist to audit: a `win_amd64` wheel
        # says which CPU it is for and nothing about the C runtime.
        return windows_tag(), None, {}

    inside = {posixpath.basename(d) for d in paths}
    inside |= {soname(s) for s in paths.values() if soname(s)}
    floor, outside = (2, 5), {}
    for dest, src in sorted(paths.items()):
        info = elf_info(src)
        if not info:
            continue
        for lib, labels in info["versions"].items():
            if not lib.startswith("libc.so") and not lib.startswith("libm.so") \
               and not lib.startswith("ld-linux"):
                continue
            for label in labels:
                if label.startswith("GLIBC_"):
                    key = _version_key(label)
                    if key and key > floor:
                        floor = key
        for lib in info["needed"]:
            if lib in inside or lib in MANYLINUX_ALLOWLIST or _from_a_dependency(lib):
                continue
            outside[lib] = outside.get(lib, 0) + 1
    tag = f"manylinux_{floor[0]}_{floor[1] if len(floor) > 1 else 0}_{arch}"
    return tag, floor, outside


def find_system_library(name):
    """The real file behind a system `libfoo.so.N`, or None.

    For bundling something the manylinux policy does not cover. `ldconfig`
    first because it knows the configured paths; the usual directories after,
    for a system without it.
    """
    if WINDOWS:
        return None          # no ldconfig, and no manylinux policy to satisfy
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True,
                             text=True, timeout=30).stdout
        for line in out.splitlines():
            left, _, path = line.partition(" => ")
            if left.strip().split(" ")[0] == name and path.strip():
                resolved = Path(path.strip()).resolve()
                if resolved.is_file():
                    return resolved
    except (OSError, subprocess.SubprocessError):
        pass
    for d in ("/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu",
              "/usr/lib64", "/usr/lib", "/lib64"):
        candidate = Path(d) / name
        if candidate.is_file():
            return candidate.resolve()
    return None


# ----------------------------------------------------------------------------
# Tool launchers
#
# `bin/viame` is an ELF that links `libpython3.X.so.1.0`, and its RUNPATH
# reaches the environment's `lib` and the nvidia wheels but not the
# interpreter's own library directory. Whether it starts therefore depends on
# whether libpython happens to be somewhere the loader already looks.
#
# On a distribution python it is -- Ubuntu puts libpython3.10 in
# /usr/lib/x86_64-linux-gnu, which is in the ldconfig cache. On a standalone
# interpreter, which is what pyenv, conda, uv and python.org's own builds all
# are, it is not, and the tool dies before `main` with
#
#   viame: error while loading shared libraries: libpython3.11.so.1.0
#
# RUNPATH cannot fix this: the path is only known once you know which
# interpreter is running, which is not a build-time fact. So the wheel ships
# the ELF out of the way and puts a python script on the PATH in its place.
# The script runs in the interpreter, asks it where its own library lives,
# and execs the real binary with that on LD_LIBRARY_PATH.
# ----------------------------------------------------------------------------

WINDOWS_LAUNCHER = '''"""Launch native VIAME tools from a Windows Python environment."""
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


def run(name):
    prefix = Path(sys.prefix)
    runtime = prefix / "Library" / "bin"
    executable = runtime / (name + ".exe")
    if not executable.is_file():
        sys.exit(str(executable) + " is missing; the install is incomplete")
    env = os.environ.copy()
    paths = [str(Path(sys.executable).parent), str(runtime), sys.base_prefix,
             str(Path(getattr(sys, "_base_executable", sys.executable)).parent)]
    # CUDA wheels keep their runtime DLLs below site-packages/nvidia.
    for entry in sys.path:
        nvidia = Path(entry) / "nvidia"
        if nvidia.is_dir():
            paths.extend(str(p) for p in nvidia.glob("*/bin") if p.is_dir())
    env["PATH"] = os.pathsep.join(paths + [env.get("PATH", "")])
    env["VIAME_INSTALL"] = str(prefix)
    # The tool embeds CPython, and an embedded interpreter builds sys.path
    # from the interpreter it links rather than from the environment the tool
    # was installed into. Without this `import viame` fails and every
    # python-registered algorithm, process and scheduler is missing from the
    # registry -- with the tool still exiting 0, which is the dangerous part.
    site = sysconfig.get_path("purelib")
    env["PYTHONPATH"] = os.pathsep.join(
        [site] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    plugins = [prefix / "lib" / family / category
               for family, categories in (
                   ("kwiver/plugins", ("algorithms", "modules", "processes", "applets")),
                   ("viame", ("modules", "processes", "applets")))
               for category in categories]
    plugins = [str(p) for p in plugins if p.is_dir()]
    if plugins:
        env["KWIVER_PLUGIN_PATH"] = os.pathsep.join(
            plugins + [env.get("KWIVER_PLUGIN_PATH", "")])
        env.setdefault("KWIVER_PLUGIN_PATH_NO_DEFAULTS", "1")
    # A pipeline's `include` is resolved against the working directory, this
    # variable, and the standard locations under the executable's parent. The
    # wheel's tools are not one level below the prefix -- they sit beside
    # their DLLs -- so the last of those misses the configs shipped with them,
    # and an absolute path to a .pipe failed on its first include unless the
    # caller happened to be standing in the pipelines directory.
    configs = [str(prefix / "configs" / "pipelines"), str(prefix / "configs")]
    configs = [c for c in configs if os.path.isdir(c)]
    if configs:
        env["KWIVER_CONFIG_PATH"] = os.pathsep.join(
            configs + ([env["KWIVER_CONFIG_PATH"]]
                       if env.get("KWIVER_CONFIG_PATH") else []))
    return subprocess.call([str(executable)] + sys.argv[1:], env=env)
'''


LAUNCHER = '''#!python
"""Start the real `{name}`, with libpython findable.

Generated by cmake/wheel/build_wheel.py. See the note beside LAUNCHER there
for why this is not simply the binary.
"""
import os
import sys
import sysconfig


def main():
    real = os.path.join(sys.prefix, "libexec", "{name}")

    if not os.path.exists(real):
        sys.exit("{name}: {{}} is missing; the install is incomplete".format(real))

    # Applets invoke python and other tools by name. Keep them in the same
    # environment even when this launcher is called by its absolute path.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

    # Pipeline templates can refer to $ENV{VIAME_INSTALL}. Resolve that
    # against this environment when no explicit installation was selected.
    os.environ.setdefault("VIAME_INSTALL", sys.prefix)

    # The tool embeds CPython, and an embedded interpreter builds sys.path
    # from the interpreter it links rather than from the environment the tool
    # was installed into, so `import viame` has to be pointed at it. Without
    # this the python-registered plugins are missing and nothing says so.
    site = sysconfig.get_path("purelib")
    existing = os.environ.get("PYTHONPATH", "")
    if site not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [site] + ([existing] if existing else []))

    # Main uses dynamic plugins; lite registers its built-in plugins. Locate
    # any packaged plugin directories instead of relying on build-machine paths.
    plugin_dirs = []
    for family, categories in (("kwiver/plugins", ("algorithms", "modules", "processes", "applets")),
                               ("viame", ("modules", "processes", "applets"))):
        for category in categories:
            directory = os.path.join(sys.prefix, "lib", family, category)
            if os.path.isdir(directory):
                plugin_dirs.append(directory)
    if plugin_dirs:
        existing = os.environ.get("KWIVER_PLUGIN_PATH", "")
        os.environ["KWIVER_PLUGIN_PATH"] = os.pathsep.join(plugin_dirs + ([existing] if existing else []))
        os.environ.setdefault("KWIVER_PLUGIN_PATH_NO_DEFAULTS", "1")

    # A pipeline's `include` is resolved against the working directory, this
    # variable, and the standard locations under the executable's parent. The
    # tools live in `libexec`, not one level below the prefix, so the last of
    # those misses the configs shipped beside them and an absolute path to a
    # .pipe failed on its first include from anywhere but that directory.
    config_dirs = [os.path.join(sys.prefix, "configs", "pipelines"),
                   os.path.join(sys.prefix, "configs")]
    config_dirs = [d for d in config_dirs if os.path.isdir(d)]
    if config_dirs:
        existing = os.environ.get("KWIVER_CONFIG_PATH", "")
        os.environ["KWIVER_CONFIG_PATH"] = os.pathsep.join(
            config_dirs + ([existing] if existing else []))

    # Where this interpreter keeps libpython. A standalone build keeps it to
    # itself, and the loader will not find it without being told.
    paths = []
    for var in ("LIBDIR", "LIBPL"):
        value = sysconfig.get_config_var(var)
        if value and os.path.isdir(value):
            paths.append(value)

    if paths:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        merged = [p for p in paths if p not in existing.split(os.pathsep)]
        if merged:
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
                merged + ([existing] if existing else []))

    try:
        os.execv(real, [real] + sys.argv[1:])
    except OSError as e:
        sys.exit("{name}: cannot run {{}}: {{}}".format(real, e))


if __name__ == "__main__":
    main()
'''

# ----------------------------------------------------------------------------
# Wheel metadata
# ----------------------------------------------------------------------------

def _hash(path):
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    digest = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()
    return f"sha256={digest}", size


DESCRIPTION = """\
# VIAME

**Video and Image Analytics for Multiple Environments.**

Originally made for marine life detection, VIAME has evolved into a general
open-source computer vision toolkit for analysing imagery and video:
detection, tracking, classification, size measurement, stereo/multi-camera
processing, search and training, assembled into configurable pipelines.

This wheel carries the VIAME runtime and the `viame` command line tool.

## Install

```
pip install viame
```

Bring your own GPU stack: `torch` comes with the CUDA runtime this build
links against, and nothing CUDA is bundled here.

## Use

Every tool is a subcommand of `viame`. `viame help` lists them with a one
line description each, and `viame help <tool>` prints that tool's options.

```
viame help                                       # list every tool
viame run my_pipeline.pipe                       # run a single pipeline file as-is
viame run my_pipeline.pipe video.mp4             # run a pipeline on a video
viame run detector.zip video.mp4                 # run a detector on a video
viame run detector.zip image_list.txt            # ... or a list of images
viame run detector.pipe videos/                  # run a pipeline over a folder
viame train data/ train_detector.conf            # train a model on some data
viame score detections.csv groundtruth.csv       # score file against groundtruth
viame score computed/ groundtruth/               # score folder against groundtruth
viame csv detections.csv --print-types           # inspect a VIAME csv
viame json tracks.json --print-types             # inspect a DIVE or COCO json
viame add-ons                                    # list and install model add-ons
```

```python
import viame
```

## Models

The pipelines that ship are those whose models are small enough to travel
with the code. Larger models are add-on packs, fetched at runtime into the
environment alongside the shipped pipelines:

```
viame add-ons
```

## Links

* [viametoolkit.org](https://www.viametoolkit.org)
* [Source](https://github.com/VIAME/VIAME)
* [Documentation](https://viame.github.io/VIAME/)

BSD 3-Clause licensed.
"""


# What the project page shows. Markdown, because the description is written
# as markdown and PyPI otherwise reads it as reStructuredText and renders it
# wrong -- `twine check` warns about exactly this.
CLASSIFIERS = (
    "Development Status :: 5 - Production/Stable",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: BSD License",
    "Operating System :: POSIX :: Linux",
    "Programming Language :: C++",
    "Programming Language :: Python :: 3",
    "Topic :: Scientific/Engineering :: Image Recognition",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
)

PROJECT_URLS = (
    ("Homepage", "https://www.viametoolkit.org"),
    ("Source", "https://github.com/VIAME/VIAME"),
    ("Documentation", "https://viame.github.io/VIAME/"),
    ("Issues", "https://github.com/VIAME/VIAME/issues"),
)


def read_extras(path):
    """`{extra: [requirement, ...]}` from a file of `[extra]` sections.

    Each line under a `[name]` header is one requirement of that extra, `#`
    comments ignored, the same as a `--requires-from` file. A line may carry
    its own environment marker; it is joined to the extra's with `and`.
    """
    extras, current = {}, None
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", current):
                raise SystemExit(f"{path}:{number}: extra names are lowercase "
                                 f"words joined by `-`, not `{current}`")
            extras.setdefault(current, [])
            continue
        if current is None:
            raise SystemExit(f"{path}:{number}: a requirement before any "
                             f"`[extra]` header")
        extras[current].append(line)
    return extras


def extra_requirements(extras):
    """Requires-Dist entries for `extras`, plus an `all` that takes them all.

    `all` is generated rather than written so that it cannot fall behind the
    extras it is meant to be the union of.
    """
    if "all" in extras:
        raise SystemExit("`all` is generated from the other extras; "
                         "do not declare it")
    union = []
    for reqs in extras.values():
        union += [r for r in reqs if r not in union]
    lines = []
    for name, reqs in list(extras.items()) + [("all", union)]:
        for req in reqs:
            spec, _, marker = req.partition(";")
            marker = marker.strip()
            cond = f'extra == "{name}"'
            if marker:
                cond = f"({marker}) and {cond}"
            lines.append(f"{spec.strip()} ; {cond}")
    return list(extras) + ["all"], lines


def metadata(name, version, summary, requires, description, requires_python,
             provides_extra=()):
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        f"Summary: {summary}",
        "License: BSD-3-Clause",
        f"Requires-Python: {requires_python}",
        "Description-Content-Type: text/markdown",
    ]
    lines += [f"Project-URL: {label}, {url}" for label, url in PROJECT_URLS]
    lines += [f"Classifier: {c}" for c in CLASSIFIERS]
    lines += [f"Provides-Extra: {e}" for e in provides_extra]
    lines += [f"Requires-Dist: {r}" for r in requires]
    return "\n".join(lines) + "\n\n" + description + "\n"


def wheel_metadata(root_is_purelib, tag):
    return (
        "Wheel-Version: 1.0\n"
        "Generator: viame cmake/wheel/build_wheel.py\n"
        f"Root-Is-Purelib: {'true' if root_is_purelib else 'false'}\n"
        f"Tag: {tag}\n"
    )


def python_requirement(abi_tag, declared=None):
    """The Requires-Python this wheel should carry.

    A floor, not the exact version the wheel runs on, and the difference
    matters because of how PyPI models it. `Requires-Python` is stored **per
    release**, not per file: PyPI takes it from the first file uploaded and
    advertises that for every file in the release. So five wheels sharing one
    version cannot each declare their own.

    0.23.2 shipped with `==3.10.*` for exactly that reason and was
    installable only on 3.10 -- the cp311 to cp314 wheels were on the index
    and unreachable, filtered out before pip ever looked at their tags. pip
    selects by wheel tag perfectly well on its own; the release-level field
    only has to not exclude anything.
    """
    if declared:
        return declared
    return ">=3.10"


def build(args):
    rules = [r for f in args.contents for r in read_contents(f)]
    version = (f"{args.version}+{args.local_version}"
               if args.local_version else args.version)
    dist = f"{args.name}-{version}"
    manifest = read_manifest(args.manifest) if args.manifest else None
    chosen = select(args.prefix, rules, f"{dist}.data/data",
                    f"{dist}.data/scripts", manifest)

    # Libraries the manylinux policy does not cover, packed beside
    # `libviame.so.1` in `{data}/lib/`. That directory is the environment
    # prefix's `lib/`, and libviame's RUNPATH already has `$ORIGIN`, so a
    # bundled library is found with nothing to patch.
    #
    # Only what is actually needed: which of these a build depends on follows
    # from its options -- no OpenMP, no libgomp -- and packing one nothing
    # asks for would put a second copy of it in the process for nothing.
    audit_tag, floor, outside = audit_platform(chosen)
    for name in (args.bundle or []):
        if name not in outside:
            continue
        src = find_system_library(name)
        if src is None:
            raise SystemExit(
                f"build_wheel: {name} is needed and outside the manylinux "
                f"allowlist, but is not on this system to bundle")
        chosen[f"{dist}.data/data/lib/{soname(src) or name}"] = src
        outside.pop(name)
        print(f"  bundled {name} ({src.stat().st_size / 1024:.0f} KB, "
              f"from {src})")

    platform_tag = args.platform_tag
    if platform_tag == "auto":
        platform_tag = audit_tag
        # `floor` is the glibc version the tag encodes. Windows has none --
        # `audit_platform` returns None there -- and the tag says only which
        # CPU the wheel is for.
        if floor is None:
            print(f"  platform tag: {audit_tag}")
        else:
            print(f"  platform tag: {audit_tag} "
                  f"(glibc {floor[0]}.{floor[1] if len(floor) > 1 else 0})")
    elif platform_tag != audit_tag:
        print(f"  note: tagged {platform_tag}, but the binaries need "
              f"{audit_tag}", file=sys.stderr)
    if outside:
        listed = ", ".join(f"{k} (x{v})" for k, v in sorted(outside.items()))
        print(f"  note: relies on {listed}, which manylinux does not promise "
              f"-- `--bundle` it, or declare what provides it", file=sys.stderr)

    tag = f"{args.python_tag}-{args.abi_tag}-{platform_tag}"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    whl = out / f"{dist}-{tag}.whl"

    requires = [r for r in (args.requires or []) if r]
    for path in (args.requires_from or []):
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                requires.append(line)
    if not requires:
        print("  note: the wheel declares no dependencies", file=sys.stderr)
    provides_extra = []
    if args.extras_from:
        provides_extra, extra_lines = extra_requirements(
            read_extras(args.extras_from))
        requires += extra_lines
    records = []
    staged = {}
    raw = packed = 0
    scratch = Path(tempfile.mkdtemp(prefix="viame-wheel-"))
    cuda = {"patchelf": None, "patched": 0, "skipped": 0}
    # Where a purelib entry lands under the environment prefix, which is what
    # the `$ORIGIN`-relative CUDA paths are measured from. Derived from the
    # wheel's own python tag, so it agrees with the interpreter the extension
    # modules were built against by construction.
    purelib = f"lib/python{args.python_tag[2]}.{args.python_tag[3:]}/site-packages"

    try:
        with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
            for dest in sorted(chosen):
                src = chosen[dest]
                raw += src.stat().st_size
                # A scratch copy whenever the bytes are to be modified. The
                # install prefix is never written to: people run from it.
                if (args.strip or args.cuda_from_wheels) and (src, dest) not in staged:
                    work = strip_into(src, scratch, {}) if args.strip else src
                    if args.cuda_from_wheels:
                        if work is src:          # stripping declined to copy
                            work = scratch / f"{len(staged)}-{src.name}"
                            shutil.copy2(src, work)
                        add_cuda_rpath(work, dest, dist, purelib, cuda,
                                       args.cuda_major)
                    staged[(src, dest)] = work
                src = staged.get((src, dest), src)
                packed += src.stat().st_size
                z.write(src, dest)
                digest, size = _hash(src)
                records.append((dest, digest, size))

            info = f"{dist}.dist-info"
            launchers = {}
            windows_tools = []
            for name in (args.launcher or []):
                dest = f"{dist}.data/scripts/{name}"
                if f"{dist}.data/data/Library/bin/{name}.exe" in chosen:
                    windows_tools.append(name)
                    continue
                # Windows keeps the native .exe in Scripts. A Linux launcher
                # would point at a libexec binary that this wheel does not ship.
                if dest + ".exe" in chosen:
                    continue
                if f"{dist}.data/data/libexec/{name}" not in chosen:
                    raise SystemExit(
                        f"build_wheel: --launcher {name} has no libexec binary")
                if dest in chosen:
                    raise SystemExit(
                        f"build_wheel: --launcher {name} collides with a "
                        f"contents rule that already packs {dest}. The binary "
                        f"belongs under {{data}}/libexec/, not in scripts.")
                launchers[dest] = LAUNCHER.replace("{name}", name)

            extras = {
                f"{info}/METADATA": metadata(args.name, version, args.summary,
                                             requires, args.description,
                                             python_requirement(
                                                 args.abi_tag,
                                                 args.requires_python),
                                             provides_extra),
                f"{info}/WHEEL": wheel_metadata(False, tag),
                f"{info}/top_level.txt": "".join(
                    n + "\n" for n in sorted(args.top_level or [])),
            }
            if args.entry_points and Path(args.entry_points).is_file():
                extras[f"{info}/entry_points.txt"] = Path(args.entry_points).read_text()
            if windows_tools:
                entries = configparser.ConfigParser(interpolation=None)
                entries.optionxform = str
                entries.read_string(extras.get(f"{info}/entry_points.txt", ""))
                if not entries.has_section("console_scripts"):
                    entries.add_section("console_scripts")
                module = WINDOWS_LAUNCHER
                for index, name in enumerate(windows_tools):
                    function = f"tool_{index}"
                    if entries.has_option("console_scripts", name):
                        raise SystemExit(f"Duplicate console entry point: {name}")
                    entries.set("console_scripts", name,
                                f"viame._wheel_tools:{function}")
                    module += f"\ndef {function}():\n    return run({name!r})\n"
                extras["viame/_wheel_tools.py"] = module
                stream = io.StringIO()
                entries.write(stream)
                extras[f"{info}/entry_points.txt"] = stream.getvalue()
            if args.license_file and Path(args.license_file).is_file():
                extras[f"{info}/LICENSE"] = Path(args.license_file).read_text(errors="replace")

            for dest, text in {**launchers, **extras}.items():
                data = text.encode()
                if dest in launchers:
                    # 0o755 through the scripts scheme, as pip would for a
                    # console script; a launcher that is not executable is
                    # the same as no launcher.
                    zi = zipfile.ZipInfo(dest, date_time=(1980, 1, 1, 0, 0, 0))
                    zi.external_attr = (0o100755 << 16)   # S_IFREG | 0755
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(zi, data)
                else:
                    z.writestr(dest, data)
                digest = base64.urlsafe_b64encode(
                    hashlib.sha256(data).digest()).rstrip(b"=").decode()
                records.append((dest, f"sha256={digest}", len(data)))

            # RECORD lists itself with neither hash nor size
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            for row in sorted(records):
                w.writerow(row)
            w.writerow([f"{info}/RECORD", "", ""])
            z.writestr(f"{info}/RECORD", buf.getvalue())
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    total = sum(r[2] for r in records)
    print(f"  {whl}")
    print(f"  {len(chosen)} files, {total / 1048576:.1f} MB uncompressed, "
          f"{whl.stat().st_size / 1048576:.1f} MB compressed")
    if args.strip and raw:
        print(f"  stripped {raw / 1048576:.1f} -> {packed / 1048576:.1f} MB "
              f"({100 * (raw - packed) / raw:.0f}% off before compression)")
    if args.cuda_from_wheels:
        if cuda["patched"]:
            print(f"  CUDA from the pip wheels: RUNPATH added to "
                  f"{cuda['patched']} binaries")
        if cuda["skipped"]:
            print(f"  note: patchelf not found, so {cuda['skipped']} binaries "
                  f"keep whatever CUDA the loader finds -- `pip install "
                  f"patchelf` to point them at the nvidia wheels",
                  file=sys.stderr)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", required=True, help="install prefix to take files from")
    p.add_argument("--contents", required=True, action="append",
                   help="a contents file; repeatable, so a generated selection "
                        "can be layered over the hand-written list")
    p.add_argument("--manifest",
                   help="CMake install_manifest.txt; restricts the wheel to what "
                        "this build installed, rather than whatever the prefix "
                        "has accumulated")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--name", default="viame")
    p.add_argument("--version", required=True)
    p.add_argument("--local-version",
                   help="a PEP 440 local segment, e.g. `cu12`, appended as "
                        "`+cu12`. The default build carries none. Note PyPI "
                        "refuses local versions, so a variant wheel needs an "
                        "index of its own.")
    p.add_argument("--summary", default="VIAME: Video and Image Analytics for Multiple Environments")
    p.add_argument("--description", default=DESCRIPTION)
    p.add_argument("--requires", action="append", help="a Requires-Dist entry; repeatable")
    p.add_argument("--requires-python", default=None,
                   help="a literal Requires-Python specifier, overriding the "
                        "one derived from the ABI tag (e.g. '>=3.10'). The "
                        "derived value is what the wheel actually runs on.")
    p.add_argument("--requires-from", action="append",
                   help="a file of Requires-Dist entries, one per line, `#` "
                        "comments ignored; kept as a file so the reasoning for "
                        "each can live beside it. Repeatable, so a CUDA "
                        "variant's list layers over the common one.")
    p.add_argument("--extras-from",
                   help="a file of `[extra]` sections, each listing that "
                        "extra's requirements one per line; an `all` extra "
                        "is generated as their union")
    p.add_argument("--top-level", action="append", help="a top-level package name; repeatable")
    p.add_argument("--entry-points", help="an entry_points.txt to embed")
    p.add_argument("--license-file")
    p.add_argument("--python-tag", default=f"cp{sys.version_info.major}{sys.version_info.minor}")
    p.add_argument("--abi-tag", default=f"cp{sys.version_info.major}{sys.version_info.minor}")
    p.add_argument("--platform-tag", default="auto",
                   help="`auto` computes the manylinux tag from the binaries' "
                        "glibc symbol versions, which is what PyPI requires "
                        "(it refuses `linux_x86_64`). A literal tag is used "
                        "as given, with a note if the binaries disagree.")
    p.add_argument("--launcher", action="append", metavar="NAME",
                   help="put a python launcher for this tool on the PATH, "
                        "and expect the real binary at "
                        "{data}/libexec/NAME. Repeatable. See the note "
                        "beside LAUNCHER for why the ELF cannot go on the "
                        "PATH directly.")
    p.add_argument("--bundle", action="append", metavar="libfoo.so.N",
                   help="pack this system library into the wheel; repeatable. "
                        "For what the manylinux allowlist does not cover.")
    p.add_argument("--strip", action="store_true",
                   help="strip symbol tables from packed binaries; see `strip_into`")
    p.add_argument("--no-strip", dest="strip", action="store_false")
    p.set_defaults(strip=True)
    p.add_argument("--cuda-from-wheels", action="store_true",
                   help="add RUNPATH entries for the nvidia pip wheels, so "
                        "CUDA comes from the copy torch installed rather than "
                        "a system one; see `add_cuda_rpath`")
    p.add_argument("--no-cuda-from-wheels", dest="cuda_from_wheels",
                   action="store_false")
    p.add_argument("--cuda-major", type=int, choices=sorted(CUDA_WHEEL_DIRS),
                   help="the CUDA major this was built against, which decides "
                        "which nvidia wheel layout the RUNPATH targets. Omit "
                        "to target every known layout.")
    p.set_defaults(cuda_from_wheels=True)
    return build(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
