# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for stereo_measurement example scripts.
"""

import os
import shutil
import pytest
from viame_env import get_viame_source
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            require_prerequisite, get_examples_dir)

CATEGORY = "stereo_measurement"

# Tracks written by measure_via_default_fish that measure_over_manual_annotations
# measures in place of hand-made annotations (see the stereo_fish_tracks fixture in
# CMakeLists.txt)
FISH_TRACKS = ["computed_tracks1.csv", "computed_tracks2.csv"]

# No checkerboard imagery ships with the examples, so calibrate_cameras uses
# the stereo checkerboards downloaded for the pipeline tests
CHECKERBOARDS = (get_viame_source() / "tests" / "pipelines" /
                 "pipelines_test_data" / "images" / "stereo" / "checkerboards")


class TestCalibrateCameras:
    """Tests for calibrate_cameras script."""

    def test_calibrate_cameras(self):
        """Test that calibrate_cameras runs without error and produces output."""
        script = get_script_path(CATEGORY, "calibrate_cameras.sh")
        left = sorted(CHECKERBOARDS.glob("L_*.jpg"))
        right = sorted(CHECKERBOARDS.glob("R_*.jpg"))
        if not left or not right:
            pytest.skip(f"Stereo checkerboard images not found in {CHECKERBOARDS}")
        args = ["--left", (CHECKERBOARDS / "L_*.jpg").as_posix(),
                "--right", (CHECKERBOARDS / "R_*.jpg").as_posix()]
        assert_script_runs_successfully(script, script_args=args)


class TestComputeDepthMaps:
    """Tests for compute_depth_maps script."""

    def test_compute_depth_maps(self):
        """Test that compute_depth_maps runs and writes a depth map per pair.

        The disparity computer returns nothing (and the pipeline still exits
        0) when it rejects a pair, so check the maps rather than the exit code.
        """
        script = get_script_path(CATEGORY, "compute_depth_maps.sh")
        output = get_examples_dir(CATEGORY) / "depth_maps"
        try:
            assert_script_runs_successfully(script, keep_outputs=["depth_maps"])
            assert list(output.glob("*.png")), f"no depth maps written to {output}"
        finally:
            shutil.rmtree(output, ignore_errors=True)


class TestGmmStandaloneTool:
    """Tests for gmm_standalone_tool script."""

    def test_gmm_standalone_tool(self):
        """Test that gmm_standalone_tool runs without error and produces output."""
        script = get_script_path(CATEGORY, "gmm_standalone_tool.sh")
        assert_script_runs_successfully(script)


class TestMeasureOverManualAnnotations:
    """Tests for measure_over_manual_annotations script."""

    def test_measure_over_manual_annotations(self):
        """Test that measure_over_manual_annotations runs without error and produces output."""
        script = get_script_path(CATEGORY, "measure_over_manual_annotations.sh")
        for name in FISH_TRACKS:
            require_prerequisite(get_examples_dir(CATEGORY) / name,
                                 "measure_via_default_fish")
        assert_script_runs_successfully(script)


class TestMeasureViaDefaultFish:
    """Tests for measure_via_default_fish script."""

    def test_measure_via_default_fish(self):
        """Test that measure_via_default_fish runs without error and produces output."""
        script = get_script_path(CATEGORY, "measure_via_default_fish.sh")
        # The default fish detector takes ~5 min/image on CPU, so the full
        # 51-pair example would run for hours; stop after two pairs there.
        args = None
        if os.environ.get("VIAME_TEST_CPU_ONLY"):
            args = ["-s", "downsampler:end_frame=1"]
        assert_script_runs_successfully(script, script_args=args,
                                        keep_outputs=FISH_TRACKS)


class TestMeasureViaGmmOrientedBoxes:
    """Tests for measure_via_gmm_oriented_boxes script."""

    def test_measure_via_gmm_oriented_boxes(self):
        """Test that measure_via_gmm_oriented_boxes runs without error and produces output."""
        script = get_script_path(CATEGORY, "measure_via_gmm_oriented_boxes.sh")
        assert_script_runs_successfully(script)
