# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for registration_and_mosaicing example scripts.
"""

import pytest
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            get_examples_dir)

CATEGORY = "registration_and_mosaicing"


class TestGenerateMosaicForList:
    """Tests for generate_mosaic_for_list script."""

    def test_generate_mosaic_for_list(self):
        """Test that generate_mosaic_for_list runs without error and produces output."""
        script = get_script_path(CATEGORY, "generate_mosaic_for_list.sh")
        assert_script_runs_successfully(script)


class TestGenerateMosaicsForFolder:
    """Tests for generate_mosaics_for_folder script."""

    def test_generate_mosaics_for_folder(self):
        """Test that generate_mosaics_for_folder runs without error and produces output."""
        script = get_script_path(CATEGORY, "generate_mosaics_for_folder.sh")
        assert_script_runs_successfully(script)


class TestGenerateMosaicsXcameraOnly:
    """Tests for generate_mosaics_xcamera_only script."""

    def test_generate_mosaics_xcamera_only(self, tmp_path):
        """Test that generate_mosaics_xcamera_only runs without error and produces output.

        No shipped multi-camera set suits a cross-camera homography (the
        camtrawl stereo pair has too much close-range parallax), so two
        overlapping "cameras" are cut from the shipped MOUSS sequence: each
        sees the same scene shifted sideways, which a homography relates
        exactly. The script takes the folder as its first argument.
        """
        script = get_script_path(CATEGORY, "generate_mosaics_xcamera_only.sh")
        pair = _make_overlapping_camera_pair(tmp_path / "cameras")
        assert_script_runs_successfully(script, script_args=[str(pair)])


def _make_overlapping_camera_pair(dest, frames=3):
    """Write left/right camera folders holding overlapping crops of the
    first frames of the MOUSS example sequence."""
    import numpy as np
    from PIL import Image
    source = get_examples_dir("example_imagery") / "mouss_example_image_set1"
    images = sorted(source.glob("*.png"))[:frames]
    if len(images) < frames:
        pytest.skip(f"MOUSS example sequence not found at {source}")
    for camera in ("left", "right"):
        (dest / camera).mkdir(parents=True)
    for image in images:
        pixels = np.asarray(Image.open(image))
        cut = pixels.shape[1] // 4
        Image.fromarray(pixels[:, :-cut]).save(dest / "left" / image.name)
        Image.fromarray(pixels[:, cut:]).save(dest / "right" / image.name)
    return dest






class TestRegisterEoIrPerFrameOcv:
    """Tests for register_eo_ir_per_frame_ocv script."""

    def test_register_eo_ir_per_frame_ocv(self):
        """Test that register_eo_ir_per_frame_ocv runs without error and produces output."""
        script = get_script_path(CATEGORY, "register_eo_ir_per_frame_ocv.sh")
        assert_script_runs_successfully(script)
