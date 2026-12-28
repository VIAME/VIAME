# VIAME Core Plugin Tests

project( test_viame_core )

include( kwiver-test-setup )

# Include directories for plugin headers
include_directories( ${VIAME_SOURCE_DIR}/plugins/core )

set( test_libraries
  viame_core
  kwiver::vital
  kwiver::vital_algo
  GTest::gtest_main )

kwiver_discover_gtests( viame_core measurement_utilities
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core resample_object_tracks
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core pair_stereo_detections
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core windowed_refiner_utils
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core padding_and_csv_ids
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core evaluate_models
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core viame_csv_tot_once
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core utilities_model_card
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core utilities_training
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core manipulate_pipelines
  LIBRARIES ${test_libraries} )

kwiver_discover_gtests( viame_core label_files
  LIBRARIES ${test_libraries} )

# TODO: Enable when tracks_pairing_from_stereo.h is implemented
# kwiver_discover_gtests( viame_core tracks_pairing_from_stereo LIBRARIES ${test_libraries} )
# target_compile_features( test-viame_core-tracks_pairing_from_stereo PRIVATE cxx_std_17 )
# target_compile_definitions( test-viame_core-tracks_pairing_from_stereo PRIVATE TEST_DATA_DIR="${VIAME_SOURCE_DIR}/tests/data" )

# SOURCE_SETUP sources setup_viame.sh under bash on Linux and calls
# setup_viame.bat from a generated script on Windows (no bash there).
if( VIAME_ENABLE_PYTHON )
  viame_add_pytest_test(
    NAME viame_plugins:core:coco_writers
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_coco_writers.py"
    LABELS UNIT CORE
    TIMEOUT 300
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )

  viame_add_pytest_test(
    NAME viame_plugins:core:query_service_layout
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_query_service_layout.py"
    LABELS UNIT CORE
    TIMEOUT 300
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )

  viame_add_pytest_test(
    NAME viame_plugins:core:model_wrap
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_model_wrap.py"
    LABELS UNIT CORE
    TIMEOUT 300
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )
endif()

if( VIAME_ENABLE_PYTHON AND VIAME_ENABLE_OPENCV )
  viame_add_pytest_test(
    NAME viame_plugins:core:curved_measurement
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_curved_measurement.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_interactive_stereo.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_interactive_stereo_points.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_stereo_line_readiness.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_dense_stereo_grid.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_measure_curved_process.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_segmentation_line_scale.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_segmentation_prompt_instances.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_multipolygon_keypoints.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_interactive_text_query_discovery.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_interactive_box_prompt.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_interactive_vlm.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_ollama_vlm.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_query_service_exemplars.py"
    LABELS UNIT CORE
    TIMEOUT 300
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )
endif()

kwiver_discover_gtests( viame_core embedded_pipeline
  LIBRARIES viame_embedded_pipeline kwiver::vital_vpm GTest::gtest_main )

if( VIAME_ENABLE_PYTHON AND VIAME_ENABLE_VXL )
  viame_add_pytest_test(
    NAME viame_plugins:core:gfit_motion
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_gfit_motion.py"
    LABELS UNIT CORE
    TIMEOUT 120
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )
endif()

if( VIAME_ENABLE_PYTHON )
  viame_add_pytest_test(
    NAME viame_plugins:core:maxn_and_label_transfer
    TARGET
      "${CMAKE_CURRENT_SOURCE_DIR}/test_maxn_and_label_transfer.py"
    LABELS UNIT CORE
    TIMEOUT 120
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )
endif()

kwiver_discover_gtests( viame_core utilities_target_clfr
  LIBRARIES ${test_libraries} )
