# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for frame_level_classification example scripts.
"""

import pytest
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            require_prerequisite, get_examples_dir)

CATEGORY = "frame_level_classification"

# The model pack written by train_deep_frame_classifier, which run_trained_model
# runs (see the frame_classifier_model fixture in CMakeLists.txt)
TRAINED_MODEL = "trained_model.zip"

# The full 100-epoch schedule takes over an hour; two epochs still run the
# whole train, pack and run cycle.
SHORT_DEEP_TRAINING = ["-s", "detector_trainer:netharn:max_epochs=2"]


class TestContinueTrainingDeepClassifier:
    """Tests for continue_training_deep_classifier script."""

    def test_continue_training_deep_classifier(self):
        """Test that continue_training_deep_classifier runs without error and produces output."""
        script = get_script_path(CATEGORY, "continue_training_deep_classifier.sh")
        require_prerequisite(get_examples_dir(CATEGORY) / TRAINED_MODEL,
                             "train_deep_frame_classifier")
        assert_script_runs_successfully(script, script_args=SHORT_DEEP_TRAINING)


class TestRunTrainedModel:
    """Tests for run_trained_model script."""

    def test_run_trained_model(self):
        """Test that run_trained_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "run_trained_model.sh")
        require_prerequisite(get_examples_dir(CATEGORY) / TRAINED_MODEL,
                             "train_deep_frame_classifier")
        assert_script_runs_successfully(script)


class TestTrainDeepFrameClassifier:
    """Tests for train_deep_frame_classifier script."""

    def test_train_deep_frame_classifier(self):
        """Test that train_deep_frame_classifier runs without error and produces output."""
        script = get_script_path(CATEGORY, "train_deep_frame_classifier.sh")
        assert_script_runs_successfully(script, script_args=SHORT_DEEP_TRAINING,
                                        keep_outputs=[TRAINED_MODEL])
        assert (get_examples_dir(CATEGORY) / TRAINED_MODEL).is_file()


class TestTrainSvmFrameClassifier:
    """Tests for train_svm_frame_classifier script."""

    def test_train_svm_frame_classifier(self):
        """Test that train_svm_frame_classifier runs without error and produces output."""
        script = get_script_path(CATEGORY, "train_svm_frame_classifier.sh")
        # The SVMs are kept for process_full_frames_using_svm_model
        # (svm_frame_model fixture); the descriptors computed on the way are not
        assert_script_runs_successfully(script, keep_outputs=["trained_model"])
        models = get_examples_dir(CATEGORY) / "trained_model"
        assert any(models.glob("*.svm")), f"no .svm models written to {models}"
