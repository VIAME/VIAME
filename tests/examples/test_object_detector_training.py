# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Tests for object_detector_training example scripts.
"""

import pytest
from test_utilities import (get_script_path, assert_script_runs_successfully,
                            require_prerequisite, get_examples_dir)

CATEGORY = "object_detector_training"

# The model pack written by train_rf_detr_n_384, which run_trained_model runs
# (see the detector_model fixture in CMakeLists.txt)
TRAINED_MODEL = "trained_model.zip"

# The full 50-epoch schedule is not needed to check the train, pack and run
# cycle end to end; two epochs produce a complete model pack.
SHORT_RF_DETR_TRAINING = ["-s", "detector_trainer:ocv_windowed:trainer:rf_detr:max_epochs=2"]

# Timeout for training scripts that we just want to verify start correctly.
# Must be long enough for CUDA init + model loading (~60-90s on Windows).
TRAINING_TIMEOUT = 120  # seconds


def assert_svm_models_usable(models):
    """Every .svm is one refine_detections_svm can apply: it carries the
    probability estimates the refiner scores with (it rejects a model without
    them), and each support vector is a clean 1..n run of feature indices --
    the trainer once freed its training data while the model still pointed
    into it, and saved allocator bookkeeping as the first features."""
    found = sorted(models.glob("*.svm"))
    assert found, f"no .svm models written to {models}"
    for model in found:
        header, vectors = {}, []
        lines = model.read_text().splitlines()
        sv = lines.index("SV")
        for line in lines[:sv]:
            key, *values = line.split()
            header[key] = values
        assert "probA" in header and "probB" in header, \
            f"{model.name} has no probability estimates"
        for line in lines[sv + 1:]:
            indices = [int(n.split(":")[0]) for n in line.split() if ":" in n]
            assert indices == list(range(1, len(indices) + 1)), \
                f"{model.name}: support vector feature indices {indices[:4]}... are not 1..n"


class TestContinueTrainingCfrnn:
    """Tests for continue_training_cfrnn script."""

    def test_continue_training_cfrnn(self):
        """Test that continue_training_cfrnn runs without error and produces output."""
        examples = get_examples_dir(CATEGORY)
        if not (examples / "deep_training").exists():
            pytest.skip("no in-progress cfrnn training (deep_training) to continue; "
                        "start one with train_netharn_cfrnn")
        script = get_script_path(CATEGORY, "continue_training_cfrnn.sh")
        assert_script_runs_successfully(script)


class TestRunTrainedModel:
    """Tests for run_trained_model script."""

    def test_run_trained_model(self):
        """Test that run_trained_model runs without error and produces output."""
        script = get_script_path(CATEGORY, "run_trained_model.sh")
        require_prerequisite(get_examples_dir(CATEGORY) / TRAINED_MODEL,
                             "train_rf_detr_n_384")
        assert_script_runs_successfully(script)


class TestTrainRfDetrN384:
    """Tests for train_rf_detr_n_384 script."""

    def test_train_rf_detr_n_384(self):
        """Test that train_rf_detr_n_384 trains to completion and writes a model pack."""
        script = get_script_path(CATEGORY, "train_rf_detr_n_384.sh")
        assert_script_runs_successfully(script, script_args=SHORT_RF_DETR_TRAINING,
                                        keep_outputs=[TRAINED_MODEL])
        assert (get_examples_dir(CATEGORY) / TRAINED_MODEL).is_file()


class TestTrainNetharnCfrnnFromHabcamCsv:
    """Tests for train_netharn_cfrnn_habcam_csv script."""

    def test_train_netharn_cfrnn_from_habcam_csv(self):
        """Test that train_netharn_cfrnn_habcam_csv runs without error and produces output."""
        script = get_script_path(CATEGORY, "train_netharn_cfrnn_habcam.sh")
        assert_script_runs_successfully(script, timeout=TRAINING_TIMEOUT, timeout_is_success=True)


class TestTrainNetharnCfrnnFromViameCsv:
    """Tests for train_netharn_cfrnn script."""

    def test_train_netharn_cfrnn_from_viame_csv(self):
        """Test that train_netharn_cfrnn starts successfully.

        Training scripts are long-running, so we use a short timeout and consider
        reaching the timeout as success (the script started and is running).
        """
        script = get_script_path(CATEGORY, "train_netharn_cfrnn.sh")
        assert_script_runs_successfully(script, timeout=TRAINING_TIMEOUT, timeout_is_success=True)




class TestTrainSvmOverFishDetsFromViameCsv:
    """Tests for train_svm_over_fish_dets_from_viame_csv script."""

    def test_train_svm_over_fish_dets_from_viame_csv(self):
        """Test that train_svm_over_fish_dets_from_viame_csv runs without error and produces output."""
        script = get_script_path(CATEGORY, "train_svm_over_fish_dets.sh")
        assert_script_runs_successfully(script)


class TestTrainSvmOverGenericDetsFromViameCsv:
    """Tests for train_svm_over_generic_dets_from_viame_csv script."""

    def test_train_svm_over_generic_dets_from_viame_csv(self):
        """Test that train_svm_over_generic_dets_from_viame_csv runs without error and produces output."""
        script = get_script_path(CATEGORY, "train_svm_over_generic_dets.sh")
        # The SVMs are kept for generate_detections_using_svm_model
        # (svm_generic_model fixture)
        assert_script_runs_successfully(script, keep_outputs=["trained_model"])
        assert_svm_models_usable(get_examples_dir(CATEGORY) / "trained_model")


class TestTrainYoloFromHabcamCsv:
    """Tests for train_yolo_from_habcam_csv script."""

    def test_train_yolo_from_habcam_csv(self):
        """Test that train_yolo_from_habcam_csv starts successfully.

        Training scripts are long-running, so we use a short timeout and consider
        reaching the timeout as success (the script started and is running).
        """
        script = get_script_path(CATEGORY, "train_darknet_yolo_habcam.sh")
        assert_script_runs_successfully(script, timeout=TRAINING_TIMEOUT, timeout_is_success=True)




class TestTrainYoloFromViameCsv:
    """Tests for train_yolo_from_viame_csv script."""

    def test_train_yolo_from_viame_csv(self):
        """Test that train_yolo_from_viame_csv starts successfully.

        Training scripts are long-running, so we use a short timeout and consider
        reaching the timeout as success (the script started and is running).
        """
        script = get_script_path(CATEGORY, "train_darknet_yolo.sh")
        assert_script_runs_successfully(script, timeout=TRAINING_TIMEOUT, timeout_is_success=True)
