# VIAME PyTorch Plugin Tests
#
# Tests for SRNN tracker, pytorch descriptor processes, and SAM3.
# These source setup_viame.sh (SOURCE_SETUP) so native torch/kwiver modules
# resolve at import time.

if( VIAME_ENABLE_PYTHON )
  set( VIAME_INSTALL_DIR "${VIAME_BUILD_INSTALL_PREFIX}" )

  # CRITICAL, and labelled so deliberately. The critical set already ran a
  # training test -- viame_examples:train_netharn_cfrnn_from_viame_csv -- and
  # it passed on a build whose torch returned garbage for every threaded CPU
  # result, because training completed. It completed on blank images. This
  # checks the arithmetic instead, in under a second, at sizes either side of
  # ATen's GRAIN_SIZE where the failure appears.
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:threaded_arithmetic
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_torch_parallel_arithmetic.py"
    LABELS CRITICAL UNIT PYTORCH
    TIMEOUT 120
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  viame_add_pytest_test(
    NAME viame_plugins:pytorch:netharn_peer_probe
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_netharn_peer_probe.py"
    LABELS UNIT PYTORCH
    TIMEOUT 120
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  # Trains real RF-DETR Nano networks on the CPU, which takes minutes where
  # torch is built without MKL (matrix multiplies run on Eigen)
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:netharn_rfdetr_training
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_netharn_rfdetr_training.py"
    LABELS UNIT PYTORCH
    TIMEOUT 600
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  # Runs the DEIMv2 fork's training loop against a scripted validation mAP;
  # needs the submodule checked out but no DEIMv2 install, model or GPU.
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:deimv2_early_stopping
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_deimv2_early_stopping.py"
    LABELS UNIT PYTORCH
    TIMEOUT 120
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  # The DEIMv2 trainer fetches a missing seed_model from its fallback URL;
  # loads the resolver alone, with the download faked.
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:deimv2_seed_fallback
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_deimv2_seed_fallback.py"
    LABELS UNIT PYTORCH
    TIMEOUT 60
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  # The RF-DETR plateau learning-rate schedule's settings and callbacks, in a
  # small PyTorch-Lightning fit on the CPU; skips without torch and Lightning.
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:rfdetr_plateau
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_rfdetr_plateau.py"
    LABELS UNIT PYTORCH
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  viame_add_pytest_test(
    NAME viame_plugins:pytorch:rfdetr_multipolygon
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_rfdetr_multipolygon.py"
    LABELS UNIT PYTORCH
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  if( VIAME_ENABLE_PYTORCH-SLEAP )
    viame_add_pytest_test(
      NAME viame_plugins:pytorch:sleap_keypoints
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sleap_keypoints.py"
      LABELS UNIT PYTORCH SLEAP
      TIMEOUT 300
      SOURCE_SETUP
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
    )
  endif()

  # SRNN Tracker and Descriptor Tests
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:srnn_tracker
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_processes.py" -k test_srnn_tracker
    LABELS UNIT PYTORCH
    TIMEOUT 600
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  if( VIAME_ENABLE_PYTORCH-VISION )
    viame_add_pytest_test(
      NAME viame_plugins:pytorch:alexnet_descriptors
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_processes.py" -k test_alexnet_descriptors
      LABELS UNIT PYTORCH
      TIMEOUT 600
      SOURCE_SETUP
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
    )
    viame_add_pytest_test(
      NAME viame_plugins:pytorch:resnet_descriptors
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_processes.py" -k test_resnet_descriptors
      LABELS UNIT PYTORCH
      TIMEOUT 600
      SOURCE_SETUP
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
    )
    viame_add_pytest_test(
      NAME viame_plugins:pytorch:desc_augmentation
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_processes.py" -k test_desc_augmentation
      LABELS UNIT PYTORCH
      TIMEOUT 600
      SOURCE_SETUP
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
    )
  endif()

  # ============================================================================
  # SAM3 Tests
  # ============================================================================
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_utilities
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3Utilities
    LABELS UNIT PYTORCH SAM3
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_model_manager
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3ModelManager
    LABELS UNIT PYTORCH SAM3
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_refiner
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3Refiner
    LABELS UNIT PYTORCH SAM3
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_pipelines
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3Pipelines
    LABELS INTEGRATION PYTORCH SAM3
    TIMEOUT 900
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_text_queries
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3TextQueries
    LABELS INTEGRATION PYTORCH SAM3
    TIMEOUT 600
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_point_click
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3PointClickSegmentation
    LABELS INTEGRATION PYTORCH SAM3
    TIMEOUT 600
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_registration
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3AlgorithmRegistration
    LABELS UNIT PYTORCH SAM3
    TIMEOUT 300
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_integration
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py" -k TestSAM3Integration
    LABELS INTEGRATION PYTORCH SAM3
    TIMEOUT 900
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

  # Run all SAM3 tests together (convenience target)
  viame_add_pytest_test(
    NAME viame_plugins:pytorch:sam3_all
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_sam3.py"
    LABELS INTEGRATION PYTORCH SAM3
    TIMEOUT 1800
    SOURCE_SETUP
    WORKING_DIRECTORY "${VIAME_INSTALL_DIR}"
  )

endif()
