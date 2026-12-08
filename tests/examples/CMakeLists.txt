# VIAME Examples Tests
#
# Integration tests for VIAME example scripts.
# These tests run the actual example scripts and verify they produce output.
#
# Test Categories:
#   CRITICAL - Essential tests that must pass for a valid build
#   EXAMPLES - Standard example script tests
#   UNIT     - Unit tests (outside examples tree)
#
# To run only critical tests:
#   ctest -L CRITICAL
#
# To run only example tests:
#   ctest -L EXAMPLES
#
# To check if critical tests pass (for CI/CD):
#   ctest -L CRITICAL --output-on-failure

if( VIAME_ENABLE_PYTHON )
  # Common test properties
  set( EXAMPLE_TEST_TIMEOUT 600 )

  # CPU-only builds run the default models far slower (the default fish
  # fusion pipeline takes ~5 min/frame on CPU vs seconds on GPU), so give
  # their example scripts much more time. The limit also reaches each script's
  # own timeout through VIAME_TEST_TIMEOUT (see tests/common/add_pytest_test.cmake).
  if( NOT VIAME_ENABLE_CUDA )
    set( EXAMPLE_TEST_TIMEOUT 2700 )
  endif()

  # Labels for test categories
  set( CRITICAL_TEST_LABELS "CRITICAL" "EXAMPLES" )
  set( EXAMPLE_TEST_LABELS "EXAMPLES" )

  set( VIAME_INSTALL_DIR "${VIAME_BUILD_INSTALL_PREFIX}" )

  # Tells a test it runs on a CPU-only build (VIAME_TEST_CPU_ONLY), so a
  # script can trim work that would take hours without a GPU.
  function( viame_mark_cpu_only_test TEST_NAME )
    if( NOT VIAME_ENABLE_CUDA )
      set_property( TEST "${TEST_NAME}" APPEND PROPERTY ENVIRONMENT
              "VIAME_TEST_CPU_ONLY=1" )
    endif()
  endfunction()

  # Chains examples that consume another example's output (a trained model,
  # a built index): SETUP runs before every REQUIRED test, and a cleanup test
  # deletes ARTIFACTS (relative to install/examples) after the last of them.
  # Each producer keeps its ARTIFACTS through keep_outputs=, and each consumer
  # calls require_prerequisite() so it skips if SETUP failed.
  #
  #   viame_example_fixture( NAME svm_model SETUP viame_examples:train_svm
  #     REQUIRED viame_examples:run_svm ARTIFACTS frame_level_classification/svm )
  function( viame_example_fixture )
    cmake_parse_arguments( FX "" "NAME" "SETUP;REQUIRED;ARTIFACTS" ${ARGN} )
    set( _fixture "example_${FX_NAME}" )
    set( _paths )
    foreach( _artifact ${FX_ARTIFACTS} )
      list( APPEND _paths "${VIAME_INSTALL_DIR}/examples/${_artifact}" )
    endforeach()
    set( _cleanup "viame_examples:cleanup_${FX_NAME}" )
    add_test( NAME "${_cleanup}"
      COMMAND "${CMAKE_COMMAND}" -E rm -rf ${_paths} )
    set_tests_properties( "${_cleanup}" PROPERTIES
      LABELS "${EXAMPLE_TEST_LABELS}"
      FIXTURES_CLEANUP "${_fixture}" )
    set_property( TEST ${FX_SETUP} APPEND PROPERTY FIXTURES_SETUP "${_fixture}" )
    set_property( TEST ${FX_REQUIRED} APPEND PROPERTY FIXTURES_REQUIRED "${_fixture}" )
  endfunction()

  # Thin wrappers over the shared viame_add_pytest_test() helper
  # (tests/common/add_pytest_test.cmake), keeping the per-test call sites
  # below unchanged.
  function( add_example_script_test TEST_NAME TEST_FILE TEST_CLASS WORKING_DIR )
    viame_add_pytest_test(
      NAME "${TEST_NAME}"
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/${TEST_FILE}" -k "${TEST_CLASS}"
      LABELS "${EXAMPLE_TEST_LABELS}"
      TIMEOUT "${EXAMPLE_TEST_TIMEOUT}"
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}/examples/${WORKING_DIR}"
      PYTHONPATH_DIRS "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    viame_mark_cpu_only_test( "${TEST_NAME}" )
    # Each test deletes whatever appeared in its folder while it ran, so two
    # examples in the same folder must not run at once under ctest -j
    set_property( TEST "${TEST_NAME}" APPEND PROPERTY
      RESOURCE_LOCK "examples_${WORKING_DIR}" )
    # A pytest.skip (missing prerequisite, missing install piece) still exits
    # 0; report it to ctest as skipped rather than passed. Only a summary
    # that is nothing but skips matches ("1 failed, 1 skipped" does not).
    set_property( TEST "${TEST_NAME}" PROPERTY SKIP_REGULAR_EXPRESSION
      "=+ [0-9]+ skipped(, [0-9]+ (deselected|warnings?))* in " )
  endfunction()

  function( add_critical_example_test TEST_NAME TEST_FILE TEST_CLASS WORKING_DIR )
    viame_add_pytest_test(
      NAME "${TEST_NAME}"
      TARGET "${CMAKE_CURRENT_SOURCE_DIR}/${TEST_FILE}" -k "${TEST_CLASS}"
      LABELS "${CRITICAL_TEST_LABELS}"
      TIMEOUT "${EXAMPLE_TEST_TIMEOUT}"
      WORKING_DIRECTORY "${VIAME_INSTALL_DIR}/examples/${WORKING_DIR}"
      PYTHONPATH_DIRS "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    viame_mark_cpu_only_test( "${TEST_NAME}" )
    # Each test deletes whatever appeared in its folder while it ran, so two
    # examples in the same folder must not run at once under ctest -j
    set_property( TEST "${TEST_NAME}" APPEND PROPERTY
      RESOURCE_LOCK "examples_${WORKING_DIR}" )
    # A pytest.skip (missing prerequisite, missing install piece) still exits
    # 0; report it to ctest as skipped rather than passed. Only a summary
    # that is nothing but skips matches ("1 failed, 1 skipped" does not).
    set_property( TEST "${TEST_NAME}" PROPERTY SKIP_REGULAR_EXPRESSION
      "=+ [0-9]+ skipped(, [0-9]+ (deselected|warnings?))* in " )
  endfunction()

  # ============================================================================
  # User Interfaces Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:draw_detections_on_frames
    test_user_interfaces.py
    TestDrawDetectionsOnFrames
    user_interfaces
  )
  add_example_script_test(
    viame_examples:extract_chips_from_detections
    test_user_interfaces.py
    TestExtractChipsFromDetections
    user_interfaces
  )
  add_example_script_test(
    viame_examples:extract_frames
    test_user_interfaces.py
    TestExtractFrames
    user_interfaces
  )
  add_example_script_test(
    viame_examples:extract_frames_with_dets_only
    test_user_interfaces.py
    TestExtractFramesWithDetsOnly
    user_interfaces
  )
  add_example_script_test(
    viame_examples:simple_pipeline_display
    test_user_interfaces.py
    TestSimplePipelineDisplay
    user_interfaces
  )

  # ============================================================================
  # Archive Summarization Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:summarize_and_index_videos
    test_archive_summarization.py
    TestSummarizeAndIndexVideos
    archive_summarization
  )
  add_example_script_test(
    viame_examples:summarize_videos
    test_archive_summarization.py
    TestSummarizeVideos
    archive_summarization
  )

  # ============================================================================
  # Building From Source Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:building_example
    test_building_from_source.py
    TestExample
    building_from_source
  )

  # ============================================================================
  # Detection File Conversions Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:bulk_convert
    test_detection_file_conversions.py
    TestBulkConvert
    detection_file_conversions
  )

  add_example_script_test(
    viame_examples:bulk_convert_gt_only
    test_detection_file_conversions.py
    TestBulkConvertGtOnly
    detection_file_conversions
  )

  # ============================================================================
  # Frame Level Classification Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:continue_training_deep_classifier
    test_frame_level_classification.py
    TestContinueTrainingDeepClassifier
    frame_level_classification
  )
  add_example_script_test(
    viame_examples:run_trained_model_classification
    test_frame_level_classification.py
    TestRunTrainedModel
    frame_level_classification
  )
  add_example_script_test(
    viame_examples:train_deep_frame_classifier
    test_frame_level_classification.py
    TestTrainDeepFrameClassifier
    frame_level_classification
  )
  add_example_script_test(
    viame_examples:train_svm_frame_classifier
    test_frame_level_classification.py
    TestTrainSvmFrameClassifier
    frame_level_classification
  )
  # run_trained_model runs, and continue_training_deep_classifier seeds from,
  # the model pack written by train_deep_frame_classifier
  viame_example_fixture(
    NAME frame_classifier_model
    SETUP viame_examples:train_deep_frame_classifier
    REQUIRED viame_examples:run_trained_model_classification
             viame_examples:continue_training_deep_classifier
    ARTIFACTS frame_level_classification/trained_model.zip
  )

  # ============================================================================
  # Hello World Pipeline Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:run_example
    test_example_pipeline.py
    TestRunExample
    example_pipeline
  )
  add_example_script_test(
    viame_examples:run_python_example
    test_example_pipeline.py
    TestRunPythonExample
    example_pipeline
  )

  # ============================================================================
  # Image Enhancement Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:debayer_and_enhance
    test_image_enhancement.py
    TestDebayerAndEnhance
    image_enhancement
  )
  # CRITICAL: viame_examples:enhance
  add_critical_example_test(
    viame_examples:enhance
    test_image_enhancement.py
    TestEnhance
    image_enhancement
  )
  add_example_script_test(
    viame_examples:normalize_16bit
    test_16bit_normalization.py
    TestNormalize16bit
    image_enhancement
  )

  # ============================================================================
  # Object Detection Tests - CRITICAL
  # ============================================================================
  # CRITICAL: viame_examples:run_generic_proposals
  add_critical_example_test(
    viame_examples:run_generic_proposals
    test_object_detection.py
    TestGenericProposalsExample
    object_detection
  )
  # CRITICAL: viame_examples:run_fish_without_motion
  add_critical_example_test(
    viame_examples:run_fish_without_motion
    test_object_detection.py
    TestFishDetectorExample
    object_detection
  )

  # ============================================================================
  # Object Detector Training Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:continue_training_cfrnn
    test_object_detector_training.py
    TestContinueTrainingCfrnn
    object_detector_training
  )
  add_example_script_test(
    viame_examples:run_trained_model_detection
    test_object_detector_training.py
    TestRunTrainedModel
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_netharn_cfrnn_from_habcam_csv
    test_object_detector_training.py
    TestTrainNetharnCfrnnFromHabcamCsv
    object_detector_training
  )
  # CRITICAL: viame_examples:train_netharn_cfrnn_from_viame_csv
  add_critical_example_test(
    viame_examples:train_netharn_cfrnn_from_viame_csv
    test_object_detector_training.py
    TestTrainNetharnCfrnnFromViameCsv
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_rf_detr_n_384
    test_object_detector_training.py
    TestTrainRfDetrN384
    object_detector_training
  )
  # run_trained_model runs the model pack written by train_rf_detr_n_384
  viame_example_fixture(
    NAME detector_model
    SETUP viame_examples:train_rf_detr_n_384
    REQUIRED viame_examples:run_trained_model_detection
    ARTIFACTS object_detector_training/trained_model.zip
  )
  add_example_script_test(
    viame_examples:train_rf_detr_default_16bit
    test_16bit_normalization.py
    TestTrainRfDetrDefault16bit
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_svm_over_fish_dets_from_viame_csv
    test_object_detector_training.py
    TestTrainSvmOverFishDetsFromViameCsv
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_svm_over_generic_dets_from_viame_csv
    test_object_detector_training.py
    TestTrainSvmOverGenericDetsFromViameCsv
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_yolo_from_habcam_csv
    test_object_detector_training.py
    TestTrainYoloFromHabcamCsv
    object_detector_training
  )
  add_example_script_test(
    viame_examples:train_yolo_from_viame_csv
    test_object_detector_training.py
    TestTrainYoloFromViameCsv
    object_detector_training
  )

  # ============================================================================
  # Object Tracker Training Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:train_st_tracker_viame_csv
    test_object_tracker_training.py
    TestTrainStTrackerViameCsv
    object_tracker_training
  )

  # ============================================================================
  # Object Tracking Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:bulk_run_user_init_tracking
    test_object_tracking.py
    TestBulkRunUserInitTracking
    object_tracking
  )
  # CRITICAL: viame_examples:run_fish_tracker
  add_critical_example_test(
    viame_examples:run_fish_tracker
    test_object_tracking.py
    TestRunFishTracker
    object_tracking
  )
  # CRITICAL: viame_examples:run_generic_tracker
  add_critical_example_test(
    viame_examples:run_generic_tracker
    test_object_tracking.py
    TestRunGenericTracker
    object_tracking
  )
  add_example_script_test(
    viame_examples:run_user_init_tracker
    test_object_tracking.py
    TestRunUserInitTracker
    object_tracking
  )

  # ============================================================================
  # Registration and Mosaicing Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:generate_mosaic_for_list
    test_registration_and_mosaicing.py
    TestGenerateMosaicForList
    registration_and_mosaicing
  )
  add_example_script_test(
    viame_examples:generate_mosaics_for_folder
    test_registration_and_mosaicing.py
    TestGenerateMosaicsForFolder
    registration_and_mosaicing
  )
  add_example_script_test(
    viame_examples:generate_mosaics_xcamera_only
    test_registration_and_mosaicing.py
    TestGenerateMosaicsXcameraOnly
    registration_and_mosaicing
  )
  add_example_script_test(
    viame_examples:register_eo_ir_per_frame_ocv
    test_registration_and_mosaicing.py
    TestRegisterEoIrPerFrameOcv
    registration_and_mosaicing
  )

  # ============================================================================
  # Scoring and Evaluation Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:detection_prcs_and_conf_mat_across_all
    test_scoring_and_evaluation.py
    TestDetectionPrcsAndConfMatAcrossAll
    scoring_and_evaluation
  )
  add_example_script_test(
    viame_examples:detection_prcs_and_conf_mat_per_category
    test_scoring_and_evaluation.py
    TestDetectionPrcsAndConfMatPerCategory
    scoring_and_evaluation
  )
  add_example_script_test(
    viame_examples:detection_and_track_metrics_across_all
    test_scoring_and_evaluation.py
    TestDetectionAndTrackMetricsAcrossAll
    scoring_and_evaluation
  )
  add_example_script_test(
    viame_examples:detection_and_track_metrics_per_category
    test_scoring_and_evaluation.py
    TestDetectionAndTrackMetricsPerCategory
    scoring_and_evaluation
  )
  add_example_script_test(
    viame_examples:track_mot_stats_across_all
    test_scoring_and_evaluation.py
    TestTrackMotStatsAcrossAll
    scoring_and_evaluation
  )
  add_example_script_test(
    viame_examples:track_mot_stats_per_category
    test_scoring_and_evaluation.py
    TestTrackMotStatsPerCategory
    scoring_and_evaluation
  )

  # ============================================================================
  # Search and Rapid Model Generation Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:create_index_around_detections
    test_video_and_image_search.py
    TestCreateIndexAroundDetections
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:create_index_around_existing_detections
    test_video_and_image_search.py
    TestCreateIndexAroundExistingDetections
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:create_index_detection_and_tracking
    test_video_and_image_search.py
    TestCreateIndexDetectionAndTracking
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:create_index_full_frame_only
    test_video_and_image_search.py
    TestCreateIndexFullFrameOnly
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:generate_detections_using_svm_model
    test_video_and_image_search.py
    TestGenerateDetectionsUsingSvmModel
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:perform_cli_query
    test_video_and_image_search.py
    TestPerformCliQuery
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:process_database_using_svm_model
    test_video_and_image_search.py
    TestProcessDatabaseUsingSvmModel
    video_and_image_search
  )
  add_example_script_test(
    viame_examples:process_full_frames_using_svm_model
    test_video_and_image_search.py
    TestProcessFullFramesUsingSvmModel
    video_and_image_search
  )
  # perform_cli_query searches the index create_index_around_detections
  # keeps. All create_index examples and the index readers share one
  # 'database' folder, so they never run at the same time.
  viame_example_fixture( NAME search_index
    SETUP viame_examples:create_index_around_detections
    REQUIRED viame_examples:perform_cli_query
    ARTIFACTS video_and_image_search/database )

  # The SVM search examples apply models the SVM training examples write
  viame_example_fixture( NAME svm_generic_model
    SETUP viame_examples:train_svm_over_generic_dets_from_viame_csv
    REQUIRED viame_examples:generate_detections_using_svm_model
             viame_examples:process_database_using_svm_model
    ARTIFACTS object_detector_training/trained_model )
  viame_example_fixture( NAME svm_frame_model
    SETUP viame_examples:train_svm_frame_classifier
    REQUIRED viame_examples:process_full_frames_using_svm_model
    ARTIFACTS frame_level_classification/trained_model )
  # The fish SVM trainer writes the same trained_model folder and category
  # names; run it first so it cannot overwrite the generic models kept above
  set_tests_properties( viame_examples:train_svm_over_generic_dets_from_viame_csv
    PROPERTIES DEPENDS viame_examples:train_svm_over_fish_dets_from_viame_csv )
  set_tests_properties(
    viame_examples:create_index_around_detections
    viame_examples:create_index_around_existing_detections
    viame_examples:create_index_detection_and_tracking
    viame_examples:create_index_full_frame_only
    viame_examples:perform_cli_query
    viame_examples:process_database_using_svm_model
    PROPERTIES RESOURCE_LOCK video_and_image_search_database )

  # ============================================================================
  # Stereo Measurement Tests
  # ============================================================================
  add_example_script_test(
    viame_examples:calibrate_cameras
    test_stereo_measurement.py
    TestCalibrateCameras
    stereo_measurement
  )
  add_example_script_test(
    viame_examples:compute_depth_maps_measurement
    test_stereo_measurement.py
    TestComputeDepthMaps
    stereo_measurement
  )
  add_example_script_test(
    viame_examples:gmm_standalone_tool
    test_stereo_measurement.py
    TestGmmStandaloneTool
    stereo_measurement
  )
  add_example_script_test(
    viame_examples:measure_over_manual_annotations
    test_stereo_measurement.py
    TestMeasureOverManualAnnotations
    stereo_measurement
  )
  # CRITICAL: viame_examples:measure_via_default_fish
  add_critical_example_test(
    viame_examples:measure_via_default_fish
    test_stereo_measurement.py
    TestMeasureViaDefaultFish
    stereo_measurement
  )
  add_example_script_test(
    viame_examples:measure_via_gmm_oriented_boxes
    test_stereo_measurement.py
    TestMeasureViaGmmOrientedBoxes
    stereo_measurement
  )
  # measure_over_manual_annotations measures the fish tracks written by
  # measure_via_default_fish in place of hand-made annotations
  viame_example_fixture(
    NAME stereo_fish_tracks
    SETUP viame_examples:measure_via_default_fish
    REQUIRED viame_examples:measure_over_manual_annotations
    ARTIFACTS stereo_measurement/computed_tracks1.csv
              stereo_measurement/computed_tracks2.csv
  )

endif()
