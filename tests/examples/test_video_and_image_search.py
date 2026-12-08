# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for video_and_image_search example scripts.
"""

import shutil
import subprocess
import sys

import pytest
from viame_env import get_sourced_env
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            require_prerequisite, get_examples_dir,
                            get_viame_install)

CATEGORY = "video_and_image_search"

# The search index create_index_around_detections builds for perform_cli_query
# (chained by the search_index fixture in CMakeLists.txt)
INDEX = "database"
INDEX_PRODUCER = "create_index_around_detections"

# .svm models the *_using_svm_model examples apply. A user exports them from
# a refined search (Query -> Export IQR Model); the tests take the ones the
# SVM training examples write instead (svm_*_model fixtures in CMakeLists.txt)
# and pass the folder as the script's first argument.
SVM_MODELS = "trained_model"
GENERIC_SVM_MODELS = ("object_detector_training", "train_svm_over_generic_dets")
FRAME_SVM_MODELS = ("frame_level_classification", "train_svm_frame_classifier")


def require_svm_models(source=None):
    """Return the folder of .svm models to apply, skipping without any."""
    if source is None:
        models = get_examples_dir(CATEGORY) / SVM_MODELS
        producer = "an exported search (Query -> Export IQR Model)"
    else:
        models = get_examples_dir(source[0]) / SVM_MODELS
        producer = source[1]
    if not any(models.glob("*.svm")):
        pytest.skip(f"no .svm models in {models}; they come from {producer}")
    return models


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
        models = require_svm_models(GENERIC_SVM_MODELS)
        assert_script_runs_successfully(script, script_args=[str(models)])


class TestPerformCliQuery:
    """Tests for perform_cli_query script."""

    def test_perform_cli_query(self):
        """Test that perform_cli_query runs without error and produces output."""
        script = get_script_path(CATEGORY, "perform_cli_query.sh")
        require_prerequisite(get_examples_dir(CATEGORY) / INDEX, INDEX_PRODUCER)
        assert_script_runs_successfully(script)


class TestProcessDatabaseUsingSvmModel:
    """Tests for process_database_using_svm_model script."""

    def test_process_database_using_svm_model(self, tmp_path):
        """Test that process_database_using_svm_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "process_database_using_svm_model.sh")
        models = require_svm_models(GENERIC_SVM_MODELS)
        # It reads tracks and descriptors from a PostgreSQL-backed index,
        # which no other example builds (they use the file-backed default), so
        # build one over the same images in a scratch folder and pass it in.
        install = get_viame_install()
        env = get_sourced_env(install)
        database = tmp_path / "postgres_index"
        viame = "viame.exe" if sys.platform == "win32" else "viame"
        db_tool = [sys.executable, str(install / "configs" / "database.py")]
        try:
            # Output to a file, not a pipe: the server this starts outlives the
            # command and would hold a pipe open, so run() would never return
            log = tmp_path / "index_add.log"
            with open(log, "w") as out:
                built = subprocess.run(
                    [viame, "index", "add", "--backend", "postgres", "--init", "--yes",
                     "-o", str(database), "-l", "ingest_list.txt"],
                    cwd=get_examples_dir(CATEGORY), env=env,
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            assert built.returncode == 0, (
                "building the PostgreSQL index failed:\n"
                + log.read_text(encoding="utf-8", errors="replace")[-4000:])
            # The script starts and stops the server itself
            subprocess.run(db_tool + ["stop", str(database)], env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            assert_script_runs_successfully(
                script, script_args=[str(models), str(database)])
        finally:
            subprocess.run(db_tool + ["stop", str(database)], env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            shutil.rmtree(database, ignore_errors=True)


class TestProcessFullFramesUsingSvmModel:
    """Tests for process_full_frames_using_svm_model script."""

    def test_process_full_frames_using_svm_model(self):
        """Test that process_full_frames_using_svm_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "process_full_frames_using_svm_model.sh")
        models = require_svm_models(FRAME_SVM_MODELS)
        assert_script_runs_successfully(script, script_args=[str(models)])
