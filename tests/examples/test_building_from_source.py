# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for the building_from_source example.

The example script clones VIAME and runs a full superbuild, which takes
hours and needs network access, so these tests check that the installed
example is complete and well formed instead of running it.
"""

import shutil
import subprocess
import sys

import pytest
from test_utilities import get_examples_dir

CATEGORY = "building_from_source"


class TestExample:
    """Tests for the installed building_from_source example."""

    def test_readme_installed(self):
        readme = get_examples_dir(CATEGORY) / "README.rst"
        assert readme.is_file(), f"{readme} is not installed"
        assert "Building VIAME From Source" in readme.read_text(errors="replace")

    @pytest.mark.skipif(sys.platform == "win32",
                        reason="example.sh is only installed on Linux and macOS")
    def test_example_script_is_valid(self):
        script = get_examples_dir(CATEGORY) / "example.sh"
        assert script.is_file(), f"{script} is not installed"
        text = script.read_text()
        assert "git clone https://github.com/VIAME/VIAME.git" in text
        assert "git submodule update --init --recursive" in text
        bash = shutil.which("bash")
        if bash is None:
            pytest.skip("bash is not available to syntax-check the script")
        result = subprocess.run([bash, "-n", str(script)],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
