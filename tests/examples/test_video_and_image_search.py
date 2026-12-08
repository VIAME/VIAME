# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for video_and_image_search example scripts.
"""

import pytest
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            require_prerequisite, get_examples_dir)

CATEGORY = "video_and_image_search"

# The search index create_index_around_detections builds for perform_cli_query
# (chained by the search_index fixture in CMakeLists.txt)
INDEX = "database"
INDEX_PRODUCER = "create_index_around_detections"

# .svm models the *_using_svm_model examples apply. They are exported from a
# search after refining it (Query -> Export IQR Model); no example writes them
# from the command line yet, so those tests skip unless models are present.
SVM_MODELS = "trained_model"


def require_svm_models():
    models = get_examples_dir(CATEGORY) / SVM_MODELS
    if not any(models.glob("*.svm")):
        pytest.skip(f"no .svm models in {models}; export a refined search "
                    "model there (Query -> Export IQR Model) to run this example")


class TestCreateIndexAroundDetections:
    """Tests for create_index.around_detections script."""

    def test_create_index_around_detections(self):
        """Test that create_index.around_detections runs without error and produces output."""
        script = get_script_path(CATEGORY, "create_index.around_detections.sh")
        assert_script_runs_successfully(script, keep_outputs=[INDEX])


class TestCreateIndexAroundExistingDetections:
    """Tests for create_index.around_existing_detections script."""

    def test_create_index_around_existing_detections(self):
        """Test that create_index.around_existing_detections runs without error and produces output."""
        script = get_script_path(CATEGORY, "create_index.around_existing_detections.sh")
        assert_script_runs_successfully(script)


class TestCreateIndexDetectionAndTracking:
    """Tests for create_index.detection_and_tracking script."""

    def test_create_index_detection_and_tracking(self):
        """Test that create_index.detection_and_tracking runs without error and produces output."""
        script = get_script_path(CATEGORY, "create_index.detection_and_tracking.sh")
        assert_script_runs_successfully(script)


class TestCreateIndexFullFrameOnly:
    """Tests for create_index.full_frame_only script."""

    def test_create_index_full_frame_only(self):
        """Test that create_index.full_frame_only runs without error and produces output."""
        script = get_script_path(CATEGORY, "create_index.full_frame_only.sh")
        assert_script_runs_successfully(script)


class TestGenerateDetectionsUsingSvmModel:
    """Tests for generate_detections_using_svm_model script."""

    def test_generate_detections_using_svm_model(self):
        """Test that generate_detections_using_svm_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "generate_detections_using_svm_model.sh")
        require_svm_models()
        assert_script_runs_successfully(script)


class TestPerformCliQuery:
    """Tests for perform_cli_query script."""

    def test_perform_cli_query(self):
        """Test that perform_cli_query runs without error and produces output."""
        script = get_script_path(CATEGORY, "perform_cli_query.sh")
        require_prerequisite(get_examples_dir(CATEGORY) / INDEX, INDEX_PRODUCER)
        assert_script_runs_successfully(script)


class TestProcessDatabaseUsingSvmModel:
    """Tests for process_database_using_svm_model script."""

    def test_process_database_using_svm_model(self):
        """Test that process_database_using_svm_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "process_database_using_svm_model.sh")
        require_svm_models()
        # Reads tracks and descriptors from a PostgreSQL-backed index; the
        # create_index examples build the default file-backed one instead
        sql = get_examples_dir(CATEGORY) / INDEX / "SQL"
        if not sql.is_dir():
            pytest.skip(f"{sql} not found; this example needs an index built "
                        "with 'viame index add --backend postgres'")
        assert_script_runs_successfully(script)


class TestProcessFullFramesUsingSvmModel:
    """Tests for process_full_frames_using_svm_model script."""

    def test_process_full_frames_using_svm_model(self):
        """Test that process_full_frames_using_svm_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "process_full_frames_using_svm_model.sh")
        require_svm_models()
        assert_script_runs_successfully(script)
