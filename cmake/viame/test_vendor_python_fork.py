#!/usr/bin/env python3
"""Tests for `vendor_python_fork.py`'s rewrites.

    python3 cmake/viame/test_vendor_python_fork.py      # no pytest needed

Each case is a form some vendored fork actually uses; a form the rules do not
know is caught at build time by the leftover check, but a rule that rewrites
the wrong thing is caught nowhere else.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import vendor_python_fork as vf  # noqa: E402


def code(text, name="sam3", target="viame.sam3"):
    return vf.rewrite(text, name, target, False)[0]


def test_from_imports():
    assert code("from sam3.model import x\n") == "from viame.sam3.model import x\n"
    assert code("    from sam3 import y\n") == "    from viame.sam3 import y\n"


def test_import_as():
    # imgaug: `import imgaug as ia`
    assert (code("import imgaug as ia\n", "imgaug", "viame.imgaug")
            == "import viame.imgaug as ia\n")


def test_bare_import_binds_the_old_name():
    assert code("import sam3\n") == "from viame import sam3\n"
    assert (code("import core\n", "core", "viame.foundation_stereo.core")
            == "from viame.foundation_stereo import core\n")


def test_dotted_import_still_binds_the_old_name():
    # sam3: `import sam3.model.x` then `sam3.model.x.Y`
    out = code("import sam3.model.sam3_video_base\n")
    assert out == ("import viame.sam3.model.sam3_video_base as "
                   "_vendored_submodule; from viame import sam3\n")
    # imgaug carries a comment after it
    out = code("import imgaug.augmenters.pillike  # use via: iaa.pillike\n",
               "imgaug", "viame.imgaug")
    assert out.startswith("import viame.imgaug.augmenters.pillike as ")


def test_version_and_file_strings_are_not_module_paths():
    # sam3 names its 3.1 release "sam3.1" and writes "sam3.1_config.json"
    for text in ('v = "sam3.1"\n', "n = 'sam3.1_config.json'\n",
                 'if v in ("sam3", "3.0"):\n'):
        assert code(text) == text
    assert (code('importlib.import_module("sam3.model")\n')
            == 'importlib.import_module("viame.sam3.model")\n')


def test_hydra_targets_and_search_paths():
    target = "viame.lightning_hydra_detection"
    name = "lightning_hydra_detection"
    yaml = vf.rewrite("_target_: lightning_hydra_detection.data.X\n",
                      name, target, True)[0]
    assert yaml == "_target_: viame.lightning_hydra_detection.data.X\n"
    py = vf.rewrite('config_path="pkg://lightning_hydra_detection.configs"\n',
                    name, target, False)[0]
    assert py == 'config_path="pkg://viame.lightning_hydra_detection.configs"\n'


def test_other_names_are_left_alone():
    text = "import sam2\nfrom sam30 import x\nimport sam3x\n"
    assert code(text) == text


def test_leftover_check_sees_what_the_rules_miss():
    assert vf.leftover_re("sam3").findall("import sam3.a, os\n")


def test_symlink_stubs_vendor_their_targets():
    # sam2 commits `sam2/sam2_hiera_l.yaml -> ../configs/...`; a checkout
    # without symlinks (Windows by default) holds the target path as text
    import shutil
    import subprocess
    import tempfile
    if shutil.which("git") is None:
        print("        (no git: skipped)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        fork = Path(tmp) / "fork"
        pkg = fork / "sam2"
        (fork / "configs").mkdir(parents=True)
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (fork / "configs" / "m.yaml").write_text("_target_: sam2.x.Y\n")

        def git(*a, **kw):
            return subprocess.run(["git", "-C", str(fork), *a], check=True,
                                  capture_output=True, **kw)
        git("init", "-q")
        git("config", "core.symlinks", "false")
        git("add", "-A")
        blob = git("hash-object", "-w", "--stdin",
                   input=b"../configs/m.yaml").stdout.decode().strip()
        git("update-index", "--add", "--cacheinfo", f"120000,{blob},sam2/m.yaml")
        git("checkout", "--", "sam2/m.yaml")
        assert (pkg / "m.yaml").read_text() == "../configs/m.yaml"

        assert vf.symlink_stubs(fork) == {Path("sam2/m.yaml"):
                                          Path("configs/m.yaml")}
        out = Path(tmp) / "out"
        assert vf.main(["--source", str(pkg), "--name", "sam2",
                        "--target", "viame.sam2", "--output", str(out)]) == 0
        assert (out / "m.yaml").read_text() == "_target_: viame.sam2.x.Y\n"


def test_diff_applies_inside_another_checkout():
    # A build tree inside the VIAME checkout puts the scratch copy in a git
    # repository, where `git apply` reads paths from that repository's top
    # and skips every one outside the current directory -- exit 0, nothing
    # patched. The 0.23.8 win_amd64 build did, for sam3 and sleap-nn.
    import shutil
    import subprocess
    import tempfile
    if shutil.which("git") is None:
        print("        (no git: skipped)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        outer = Path(tmp)
        subprocess.run(["git", "-C", str(outer), "init", "-q"], check=True)
        fork = outer / "src" / "fork"
        pkg = fork / "f"
        pkg.mkdir(parents=True)
        (fork / ".git").write_text("gitdir: elsewhere\n")  # as a submodule
        (pkg / "__init__.py").write_text("x = 1\n")
        diff = outer / "f.patch"
        # a git diff, as sam3.patch is: its paths are taken from the top of
        # the repository the scratch copy is in, not from the current directory
        diff.write_text("diff --git a/f/__init__.py b/f/__init__.py\n"
                        "--- a/f/__init__.py\n+++ b/f/__init__.py\n"
                        "@@ -1 +1 @@\n-x = 1\n+x = 2\n")
        out = outer / "build" / "vendored" / "f"
        assert vf.main(["--source", str(pkg), "--name", "f", "--target",
                        "viame.f", "--diff", str(diff), "--output", str(out)]) == 0
        assert (out / "__init__.py").read_text() == "x = 2\n"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"  {len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
