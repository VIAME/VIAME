#!/usr/bin/env python3
"""Tests for `build_wheel.py`.

    python3 cmake/wheel/test_build_wheel.py      # no pytest needed
    pytest cmake/wheel/test_build_wheel.py

The glob translation carries most of the risk here, and one case in it is not
hypothetical: the first version derived a destination from the glob's leading
literal directories, which stop at the first wildcard. With
`lib/python3.*/site-packages/kwiver/**` that prefix is `lib`, so every
destination kept `python3.10/site-packages/` on the front and the wheel
installed a `kwiver` package whose contents were another `kwiver` package. It
built, it passed a size check, and it failed at `import kwiver.vital`. The
`tail_*` cases below are that bug written down.
"""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_wheel as bw  # noqa: E402


# ----------------------------------------------------------------------------
# Glob matching
# ----------------------------------------------------------------------------

def test_star_does_not_cross_separators():
    assert bw._match("lib/*.so", "lib/a.so")
    assert not bw._match("lib/*.so", "lib/python3.10/a.so")


def test_doublestar_crosses_separators():
    assert bw._match("lib/**", "lib/a/b/c.so")
    assert bw._match("**/__pycache__/**", "a/b/__pycache__/c.pyc")


def test_anchored_at_both_ends():
    # `viame` must not also match `viame_extra`
    assert not bw._match("lib/python3.*/site-packages/viame/**",
                         "lib/python3.10/site-packages/viame_extra/a.py")
    assert not bw._match("lib/libviame*.so*", "lib/python3.10/libviame.so")


def test_tail_is_what_doublestar_consumed():
    ok, tail = bw._match_tail("lib/python3.*/site-packages/viame/**",
                              "lib/python3.10/site-packages/viame/a/b.py")
    assert ok and tail == "a/b.py"


def test_tail_with_wildcard_before_the_doublestar():
    """The regression: a wildcard mid-path must not leak into the tail."""
    ok, tail = bw._match_tail("lib/python3.*/site-packages/kwiver/**",
                              "lib/python3.10/site-packages/kwiver/vital/types/x.so")
    assert ok
    assert tail == "vital/types/x.so", f"tail leaked the wildcard segment: {tail!r}"


def test_tail_is_none_without_a_doublestar():
    ok, tail = bw._match_tail("lib/libviame*.so*", "lib/libviame.so.1.0.0")
    assert ok and tail is None


# ----------------------------------------------------------------------------
# Selection and packing, against a prefix built for the purpose
# ----------------------------------------------------------------------------

def _prefix(tmp):
    root = Path(tmp)
    for rel in ("lib/python3.10/site-packages/pkg/__init__.py",
                "lib/python3.10/site-packages/pkg/sub/mod.so",
                "lib/python3.10/site-packages/pkg/__pycache__/x.pyc",
                "lib/python3.10/site-packages/pkg/tests/test_a.py",
                "lib/libthing.so.1",
                "lib/libthing.a",
                "include/thing.h"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel)
    return root


CONTENTS = """
include lib/python3.*/site-packages/pkg/** -> pkg/
include lib/libthing*.so*                  -> {data}/lib/
exclude **/__pycache__/**
exclude **/tests/**
exclude **/*.a
"""


def _select(tmp):
    root = _prefix(tmp)
    cf = root / "contents.txt"
    cf.write_text(CONTENTS)
    return bw.select(root, bw.read_contents(cf), "d-1.0.data/data")


def test_selection_maps_and_excludes(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        chosen = _select(tmp)
        assert "pkg/__init__.py" in chosen
        assert "pkg/sub/mod.so" in chosen
        assert "d-1.0.data/data/lib/libthing.so.1" in chosen
        # excluded
        assert not any("__pycache__" in d for d in chosen)
        assert not any(d.endswith("test_a.py") for d in chosen)
        assert not any(d.endswith(".a") for d in chosen)
        # not selected at all
        assert not any("thing.h" in d for d in chosen)


def test_wheel_is_a_valid_zip_with_a_record(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = _prefix(tmp)
        cf = root / "contents.txt"
        cf.write_text(CONTENTS)
        out = Path(tmp) / "out"
        bw.main(["--prefix", str(root), "--contents", str(cf),
                 "--output-dir", str(out), "--name", "d", "--version", "1.0",
                 "--top-level", "pkg"])
        whl = next(out.glob("*.whl"))
        with zipfile.ZipFile(whl) as z:
            assert z.testzip() is None
            names = z.namelist()
            assert "d-1.0.dist-info/RECORD" in names
            assert "d-1.0.dist-info/METADATA" in names
            assert "d-1.0.dist-info/WHEEL" in names
            record = z.read("d-1.0.dist-info/RECORD").decode()
            # every packed file is listed, and RECORD lists itself bare
            for n in names:
                assert n in record, f"{n} missing from RECORD"
            assert "d-1.0.dist-info/RECORD,," in record
            assert "Root-Is-Purelib: false" in z.read("d-1.0.dist-info/WHEEL").decode()


# ----------------------------------------------------------------------------
# SONAME
# ----------------------------------------------------------------------------

def test_soname_is_read_from_a_real_library():
    """A regression, and the reason `soname` exists at all.

    `lite` installs `libviame.so.1.0.0` whose SONAME is `libviame.so.1`, and
    the bridge between the two is a symlink the wheel cannot carry. Packing
    the real file under its own name produced a wheel that built, installed,
    and failed at import with

        libviame.so.1: cannot open shared object file

    Skipped rather than failed where no such library is at hand, so the suite
    still runs on a checkout with no build.
    """
    import glob
    candidates = (glob.glob("/home/local/KHQ/matt.dawkins/Dev/viame-lite/build/install/lib/libviame.so.*")
                  + glob.glob("/usr/lib/x86_64-linux-gnu/libz.so.*"))
    real = [c for c in candidates if not Path(c).is_symlink()]
    if not real:
        print("      (skipped: no unversioned shared library to read)")
        return
    got = bw.soname(real[0])
    assert got, f"no SONAME read from {real[0]}"
    assert got.startswith("lib") and ".so" in got, f"implausible SONAME {got!r}"


def test_soname_of_a_non_elf_is_none():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "not.so"
        p.write_text("this is not an ELF file")
        assert bw.soname(p) is None


def test_library_is_packed_under_its_soname():
    """A directory destination renames a shared library to its SONAME."""
    import glob, tempfile
    real = [c for c in glob.glob(
        "/home/local/KHQ/matt.dawkins/Dev/viame-lite/build/install/lib/libviame.so.*")
        if not Path(c).is_symlink()]
    if not real:
        print("      (skipped: no built libviame to pack)")
        return
    src = Path(real[0])
    want = bw.soname(src)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "prefix" / "lib"
        root.mkdir(parents=True)
        (root / src.name).write_bytes(src.read_bytes())
        cf = Path(tmp) / "contents.txt"
        cf.write_text("include lib/libviame.so* -> {data}/lib/\n")
        chosen = bw.select(root.parent, bw.read_contents(cf), "d-1.0.data/data")
        assert f"d-1.0.data/data/lib/{want}" in chosen, \
            f"packed as {list(chosen)}, wanted the SONAME {want}"



def test_lite_manifest_keeps_merged_library_without_kwiver():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp)
        for manifest, paths in (
            ('contents.txt', ('lib/python3.10/site-packages/viame/__init__.py',
                              'lib/libviame.so')),
            ('contents-windows.txt', ('Lib/site-packages/viame/__init__.py',
                                      'bin/viame.dll')),
        ):
            for path in paths:
                target = prefix / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('fixture')
            chosen = bw.select(prefix, bw.read_contents(
                Path(__file__).parent / manifest), 'd.data/data', 'd.data/scripts')
            assert 'viame/__init__.py' in chosen
            assert 'kwiver/__init__.py' not in chosen
            for path in paths:
                assert prefix / path in chosen.values(), path


def test_windows_executable_does_not_get_a_linux_launcher():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'bin').mkdir()
        (root / 'bin/viame.exe').write_bytes(b'MZ fixture')
        contents = root / 'contents.txt'
        contents.write_text('include bin/viame.exe -> {scripts}/\n')
        bw.main(['--prefix', str(root), '--contents', str(contents),
                 '--output-dir', str(root / 'out'), '--version', '1.0',
                 '--launcher', 'viame'])
        with zipfile.ZipFile(next((root / 'out').glob('*.whl'))) as wheel:
            assert any(p.endswith('/scripts/viame.exe') for p in wheel.namelist())
            assert not any(p.endswith('/scripts/viame') for p in wheel.namelist())


def test_launcher_keeps_child_tools_in_its_environment():
    from unittest.mock import patch
    code = bw.LAUNCHER.replace('{name}', 'viame')
    # pip replaces this special shebang with the installing interpreter.
    assert code.startswith('#!python\n')
    namespace = {'__name__': 'launcher_test'}
    exec(compile(code, '<launcher>', 'exec'), namespace)
    # The launcher joins with `os.path.join`, so the paths it builds use the
    # running platform's separator. Build the expectations the same way: the
    # logic under test is the same on both, and hardcoding POSIX here made
    # this the one test that could not run on Windows.
    import os
    bin_dir = os.path.join('/venv', 'bin')
    applets = os.path.join('/venv', 'lib', 'viame', 'applets')
    with patch('sys.executable', os.path.join(bin_dir, 'python')), \
         patch('sys.prefix', '/venv'), \
         patch('os.path.exists', return_value=True), \
         patch('os.path.isdir', side_effect=lambda p: p in (applets, os.path.join('/venv', 'configs', 'pipelines'), os.path.join('/venv', 'configs'))), \
         patch.dict('os.environ', {'PATH': '/other/bin'}, clear=True), \
         patch('os.execv') as execute:
        namespace['main']()
        assert os.environ['PATH'].split(os.pathsep)[0] == bin_dir
        assert execute.call_args.args[0] == os.path.join('/venv', 'libexec', 'viame')
        assert os.environ['VIAME_INSTALL'] == '/venv'
        assert os.environ['KWIVER_PLUGIN_PATH'].split(os.pathsep)[0] == applets
        assert os.environ['KWIVER_CONFIG_PATH'].split(os.pathsep)[0] == \
            os.path.join('/venv', 'configs', 'pipelines')
        import sysconfig
        assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == \
            sysconfig.get_path('purelib')



def test_windows_console_launcher_finds_runtime_and_preserves_arguments():
    import configparser
    import os
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prefix = root / 'build'
        (prefix / 'bin').mkdir(parents=True)
        (prefix / 'bin/viame.exe').write_bytes(b'MZ fixture')
        (prefix / 'bin/viame.dll').write_bytes(b'MZ fixture')
        entries = root / 'entries.txt'
        entries.write_text('[other_plugins]\nexample = example:factory\n')
        bw.main(['--prefix', str(prefix), '--contents',
                 str(Path(__file__).parent / 'contents-windows.txt'),
                 '--output-dir', str(root / 'out'), '--version', '1.0',
                 '--launcher', 'viame', '--entry-points', str(entries)])
        with zipfile.ZipFile(next((root / 'out').glob('*.whl'))) as wheel:
            names = wheel.namelist()
            assert any(n.endswith('/Library/bin/viame.exe') for n in names)
            assert not any(n.endswith('/scripts/viame.exe') for n in names)
            entry_text = wheel.read(next(n for n in names if n.endswith('/entry_points.txt'))).decode()
            config = configparser.ConfigParser()
            config.read_string(entry_text)
            assert config['console_scripts']['viame'] == 'viame._wheel_tools:tool_0'
            assert config['other_plugins']['example'] == 'example:factory'
            namespace = {'__name__': 'launcher_test'}
            exec(compile(wheel.read('viame/_wheel_tools.py'), '<launcher>', 'exec'), namespace)
        env_root = root / 'environment with spaces'
        native = env_root / 'Library/bin/viame.exe'
        native.parent.mkdir(parents=True)
        native.touch()
        plugin_dir = env_root / 'lib/viame/applets'
        (env_root / 'configs' / 'pipelines').mkdir(parents=True)
        plugin_dir.mkdir(parents=True)
        python = str(env_root / 'Scripts/python.exe')
        arguments = ['viame', 'run', 'a file.pipe', '-s', 'key=a b']
        with patch('sys.prefix', str(env_root)), patch('sys.executable', python), \
             patch('sys.argv', arguments), patch.dict(os.environ, {'VIAME_INSTALL': '/old'}), \
             patch('subprocess.call', return_value=7) as call:
            assert namespace['tool_0']() == 7
            assert call.call_args.args[0] == [str(native)] + arguments[1:]
            env = call.call_args.kwargs['env']
            assert env['VIAME_INSTALL'] == str(env_root)
            assert env['PATH'].split(os.pathsep)[:2] == [str(env_root / 'Scripts'), str(native.parent)]
            assert env['KWIVER_PLUGIN_PATH'].split(os.pathsep)[0] == str(plugin_dir)
            # An `include` in a .pipe resolves against the working
            # directory, this variable, and locations under the exe's
            # parent -- which for a wheel misses its own configs.
            assert env['KWIVER_CONFIG_PATH'].split(os.pathsep)[0] == \
                str(env_root / 'configs' / 'pipelines')
            assert os.environ['VIAME_INSTALL'] == '/old'
            # The embedded interpreter would otherwise build sys.path from
            # the python it links, not this environment, and every
            # python-registered plugin would be missing with exit code 0.
            import sysconfig
            assert env['PYTHONPATH'].split(os.pathsep)[0] == \
                sysconfig.get_path('purelib')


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


def test_optional_cuda_library_selected():
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        prefix = Path(directory)
        paths = ["lib/libviame_image_kernels_cuda.so.1",
                 "lib/python3.10/site-packages/viame/image_kernels/_cuda.so"]
        for path in paths:
            file = prefix / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"test placeholder")
        rules = bw.read_contents(Path(__file__).with_name("contents.txt"))
        manifest = {str((prefix / path).resolve()) for path in paths}
        selected = bw.select(prefix, rules, "viame-1.0.data/data", manifest=manifest)
        destinations = set(selected)
        assert "viame-1.0.data/data/lib/libviame_image_kernels_cuda.so.1" in destinations
        assert "viame/image_kernels/_cuda.so" in destinations


def test_extras_carry_their_marker_and_an_all():
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "extras.txt"
        path.write_text("# comment\n[ultralytics]\nultralytics<=8.4.17\n\n"
                        "[sleap]\nsleap-io>=0.9 ; python_version < \"3.14\"\n"
                        "ultralytics<=8.4.17  # shared\n")
        names, lines = bw.extra_requirements(bw.read_extras(path))
    assert names == ["ultralytics", "sleap", "all"]
    assert 'ultralytics<=8.4.17 ; extra == "ultralytics"' in lines
    assert ('sleap-io>=0.9 ; (python_version < "3.14") and extra == "sleap"'
            in lines)
    # `all` takes each requirement once, with its own marker kept
    assert sum(l.endswith('extra == "all"') for l in lines) == 2
    assert ('sleap-io>=0.9 ; (python_version < "3.14") and extra == "all"'
            in lines)


def test_extras_reject_a_declared_all_and_a_stray_requirement():
    import tempfile
    for text in ("[all]\nfoo\n", "foo\n[x]\nbar\n", "[Bad_Name]\nfoo\n"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extras.txt"
            path.write_text(text)
            try:
                bw.extra_requirements(bw.read_extras(path))
            except SystemExit:
                continue
            raise AssertionError(f"accepted {text!r}")


def test_metadata_lists_provided_extras():
    text = bw.metadata("viame", "1.0", "s", ['a ; extra == "x"'], "d",
                       ">=3.10", ["x", "all"])
    assert "Provides-Extra: x\nProvides-Extra: all\n" in text


if __name__ == "__main__":
    sys.exit(main())
