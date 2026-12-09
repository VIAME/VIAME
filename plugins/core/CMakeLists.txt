# Build / Install Plugin containing core algorithm implementations

set( plugin_headers
  adaptive_detector_trainer.h
  adaptive_tracker_trainer.h
  add_timestamp_from_filename.h
  applet_attributes.h
  atomic_output.h
  auto_detect_transform.h
  average_track_descriptors.h
  camera_io.h
  camera_rig_io.h
  utilities_target_clfr.h
  convert_head_tail_points.h
  convert_notes_to_attributes.h
  convert_polygons_to_mask.h
  detect_shot_breaks.h
  empty_detector.h
  evaluate_models.h
  filename_to_timestamp.h
  full_frame_detector.h
  manipulate_pipelines.h
  measurement_utilities.h
  disparity_segment.h
  merge_detections_suppress_in_regions.h
  equalize_via_percentiles.h
  pair_stereo_detections.h
  pair_stereo_tracks.h
  python_script_applet.h
  read_detected_object_set_auto.h
  read_detected_object_set_cvat.h
  read_detected_object_set_dive.h
  read_detected_object_set_fishnet.h
  read_detected_object_set_habcam.h
  read_detected_object_set_oceaneyes.h
  read_detected_object_set_viame_csv.h
  read_detected_object_set_yolo.h
  read_object_track_set_auto.h
  read_object_track_set_dive.h
  read_object_track_set_viame_csv.h
  query_track_descriptor_set_csv.h
  read_transform_homography_json.h
  refine_detections_add_fixed.h
  refine_detections_nms.h
  refine_tracks_average_tot.h
  utilities_file.h
  utilities_image.h
  utilities_model_card.h
  utilities_segmentation.h
  utilities_tracks.h
  utilities_training.h
  windowed_detector.h
  windowed_refiner.h
  windowed_trainer.h
  windowed_utils.h
  write_detected_object_set_viame_csv.h
  write_disparity_maps.h
  write_object_track_set_viame_csv.h
  write_object_track_set_dive.h
  convert_annotations.h
  write_detected_object_set_dive.h
)

set( plugin_sources
  adaptive_detector_trainer.cxx
  adaptive_tracker_trainer.cxx
  add_timestamp_from_filename.cxx
  auto_detect_transform.cxx
  average_track_descriptors.cxx
  camera_io.cxx
  camera_rig_io.cxx
  utilities_target_clfr.cxx
  convert_head_tail_points.cxx
  convert_notes_to_attributes.cxx
  convert_polygons_to_mask.cxx
  detect_shot_breaks.cxx
  empty_detector.cxx
  evaluate_models.cxx
  filename_to_timestamp.cxx
  full_frame_detector.cxx
  manipulate_pipelines.cxx
  measurement_utilities.cxx
  disparity_segment.cxx
  merge_detections_suppress_in_regions.cxx
  equalize_via_percentiles.cxx
  pair_stereo_detections.cxx
  pair_stereo_tracks.cxx
  python_script_applet.cxx
  read_detected_object_set_auto.cxx
  read_detected_object_set_cvat.cxx
  read_detected_object_set_dive.cxx
  read_detected_object_set_fishnet.cxx
  read_detected_object_set_habcam.cxx
  read_detected_object_set_oceaneyes.cxx
  read_detected_object_set_viame_csv.cxx
  read_detected_object_set_yolo.cxx
  read_object_track_set_auto.cxx
  read_object_track_set_dive.cxx
  read_object_track_set_viame_csv.cxx
  query_track_descriptor_set_csv.cxx
  read_transform_homography_json.cxx
  refine_detections_add_fixed.cxx
  refine_detections_nms.cxx
  refine_tracks_average_tot.cxx
  utilities_file.cxx
  utilities_image.cxx
  utilities_model_card.cxx
  utilities_segmentation.cxx
  utilities_tracks.cxx
  utilities_training.cxx
  windowed_detector.cxx
  windowed_refiner.cxx
  windowed_trainer.cxx
  windowed_utils.cxx
  write_detected_object_set_viame_csv.cxx
  write_disparity_maps.cxx
  write_object_track_set_viame_csv.cxx
  write_object_track_set_dive.cxx
  convert_annotations.cxx
  write_detected_object_set_dive.cxx
)

kwiver_install_headers(
  SUBDIR     viame
  ${plugin_headers}
  )

kwiver_install_headers(
  ${CMAKE_CURRENT_BINARY_DIR}/viame_core_export.h
  NOPATH   SUBDIR     viame
  )

kwiver_add_library( viame_core
  ${plugin_headers}
  ${plugin_sources}
  )

target_include_directories( viame_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )

# Add KWIVER internal include path for cereal headers used by camera_rig_io
if( NOT KWIVER_SOURCE_DIR )
  set( KWIVER_SOURCE_DIR "${VIAME_PACKAGES_DIR}/kwiver" )
endif()
target_include_directories( viame_core PRIVATE
  ${KWIVER_SOURCE_DIR}/vital/internal
  )

set( CORE_LINK_LIBRARIES
  kwiver::vital
  kwiver::vital_algo
  kwiver::vital_applets
  kwiver::vital_config
  kwiver::vital_exceptions
  kwiver::vital_logger
  kwiver::vital_util
  kwiver::kwiversys
  kwiver::kwiver_algo_mvg
  kwiver::sprokit_pipeline
  kwiver::kwiver_adapter
  )

# Eigen is used by metadata parsers
find_package( Eigen3 REQUIRED NO_MODULE )

# VXL is used in some parsers for aux functionality if enabled
if( VIAME_ENABLE_VXL )
  find_package( VXL REQUIRED )
  include( ${VXL_CMAKE_DIR}/UseVXL.cmake )
  include_directories( SYSTEM ${VXL_CORE_INCLUDE_DIR} )
  include_directories( SYSTEM ${VXL_VGL_INCLUDE_DIR} )
  link_directories( ${VXL_LIBRARY_DIR} )
  set( AUX_LINK_LIBRARIES vgl ${AUX_LINK_LIBRARIES} )
  set( AUX_COMPILE_DEFINITIONS VIAME_ENABLE_VXL ${AUX_COMPILE_DEFINITIONS} )
endif()

# OpenCV is used in some parsers for aux functionality if enabled
if( VIAME_ENABLE_OPENCV )
  find_package( OpenCV REQUIRED )
  include_directories( "${OpenCV_INCLUDE_DIRS}" )
  link_directories( "${OpenCV_LIBRARY_DIR}" )
  set( AUX_LINK_LIBRARIES
       ${OpenCV_LIBRARIES}
       kwiver::kwiver_algo_ocv
       ${AUX_LINK_LIBRARIES} )
  set( AUX_COMPILE_DEFINITIONS VIAME_ENABLE_OPENCV ${AUX_COMPILE_DEFINITIONS} )
endif()

# ZLIB is used for reading NPZ files in camera_rig_io
find_package( ZLIB )
if( ZLIB_FOUND )
  set( AUX_LINK_LIBRARIES
       ${ZLIB_LIBRARIES}
       ${AUX_LINK_LIBRARIES} )
  include_directories( ${ZLIB_INCLUDE_DIRS} )
  set( AUX_COMPILE_DEFINITIONS VIAME_ENABLE_ZLIB ${AUX_COMPILE_DEFINITIONS} )
endif()

# OpenMP is used for parallel evaluation in evaluate_models
find_package( OpenMP )
if( OpenMP_CXX_FOUND )
  set( AUX_LINK_LIBRARIES
       OpenMP::OpenMP_CXX
       ${AUX_LINK_LIBRARIES} )
endif()

# TinyXML is used for CVAT XML parsing
find_package( TinyXML REQUIRED )
include_directories( SYSTEM ${TinyXML_INCLUDE_DIR} )
set( AUX_LINK_LIBRARIES
     ${TinyXML_LIBRARY}
     ${AUX_LINK_LIBRARIES} )

# Python is used for DINOv3 feature matching via Python C API
if( VIAME_ENABLE_PYTHON )
  include_directories( SYSTEM ${PYTHON_INCLUDE_DIRS} )
  get_filename_component( PYTHON_LIBRARY_DIR "${PYTHON_LIBRARY}" DIRECTORY )
  set( AUX_LINK_LIBRARIES
       ${PYTHON_LIBRARIES}
       ${AUX_LINK_LIBRARIES} )
  set( AUX_COMPILE_DEFINITIONS VIAME_ENABLE_PYTHON ${AUX_COMPILE_DEFINITIONS} )
endif()

target_link_libraries( viame_core
  PUBLIC               ${CORE_LINK_LIBRARIES}
                       ${AUX_LINK_LIBRARIES}
  )

if( VIAME_ENABLE_PYTHON )
  target_link_directories( viame_core PUBLIC ${PYTHON_LIBRARY_DIR} )
endif()

# Propagate compile definitions to dependent targets (important for ABI compatibility)
if( AUX_COMPILE_DEFINITIONS )
  target_compile_definitions( viame_core PUBLIC ${AUX_COMPILE_DEFINITIONS} )
endif()

set_target_properties( viame_core PROPERTIES
  SOVERSION            ${VIAME_VERSION_MAJOR}
  )

algorithms_create_plugin( viame_core
  register_algorithms.cxx
  )

target_link_libraries( viame_core_plugin
  PUBLIC               kwiver::vital_vpm
  )

# Add process library
set( process_headers
  accumulate_image_statistics_process.h
  accumulate_object_tracks_process.h
  align_multimodal_imagery_process.h
  calibrate_cameras_from_tracks_process.h
  create_database_query_process.h
  detect_shot_breaks_process.h
  extract_desc_ids_for_training_process.h
  fetch_descriptors_process.h
  filter_frame_index_process.h
  filter_frame_process.h
  timed_image_filter_process.h
  filter_object_tracks_process.h
  image_to_image_set_process.h
  ingest_descriptors_process.h
  measure_objects_process.h
  object_track_descriptors_process.h
  pair_stereo_detections_process.h
  read_habcam_metadata_process.h
  refine_measurements_process.h
  resample_object_tracks_process.h
  select_database_query_process.h
  split_tracks_to_feature_landmarks_process.h
  stack_frames_process.h
  store_descriptors_csv.h
  track_conductor_process.h
  warp_detections_process.h
  warp_image_process.h
  write_homography_list_process.h
  write_query_results_as_tracks_process.h
)

set( process_sources
  register_processes.cxx
  accumulate_image_statistics_process.cxx
  accumulate_object_tracks_process.cxx
  align_multimodal_imagery_process.cxx
  calibrate_cameras_from_tracks_process.cxx
  create_database_query_process.cxx
  detect_shot_breaks_process.cxx
  extract_desc_ids_for_training_process.cxx
  fetch_descriptors_process.cxx
  filter_frame_index_process.cxx
  filter_frame_process.cxx
  timed_image_filter_process.cxx
  filter_object_tracks_process.cxx
  image_to_image_set_process.cxx
  ingest_descriptors_process.cxx
  measure_objects_process.cxx
  object_track_descriptors_process.cxx
  pair_stereo_detections_process.cxx
  read_habcam_metadata_process.cxx
  refine_measurements_process.cxx
  resample_object_tracks_process.cxx
  select_database_query_process.cxx
  split_tracks_to_feature_landmarks_process.cxx
  stack_frames_process.cxx
  store_descriptors_csv.cxx
  track_conductor_process.cxx
  warp_detections_process.cxx
  warp_image_process.cxx
  write_homography_list_process.cxx
  write_query_results_as_tracks_process.cxx
)

kwiver_add_plugin( viame_processes_core
  SUBDIR           ${viame_plugin_process_subdir}
  SOURCES          ${process_sources}
                   ${private_headers}
  PRIVATE          ${CORE_LINK_LIBRARIES}
                   kwiver::sprokit_pipeline
                   kwiver::kwiver_algo_core
                   kwiver::kwiver_adapter
                   kwiver::vital_util
                   kwiver::vital_vpm
                   Eigen3::Eigen
                   kwiver::kwiver_algo_mvg
                   viame_core
 )

target_include_directories( viame_processes_core PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )

if( VIAME_ENABLE_PYTHON )

  kwiver_create_python_init( core )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/__init__.py
    core
    __init__ )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/model_wrap.py
    core
    model_wrap )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/bytetrack_tracker.py
    core
    bytetrack_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/tree_link_tracker.py
    core
    tree_link_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/bytetrack_trainer.py
    core
    bytetrack_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/tree_link_trainer.py
    core
    tree_link_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/training_data.py
    core
    training_data )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/tracker_param_search.py
    core
    tracker_param_search )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/detection_fusion_core.py
    core
    detection_fusion_core )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/merge_detections_nms_fusion.py
    core
    merge_detections_nms_fusion )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/merge_detections_coverage_reinforce.py
    core
    merge_detections_coverage_reinforce )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/merge_detections_simple.py
    core
    merge_detections_simple )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/merge_tracks_tube_iou.py
    core
    merge_tracks_tube_iou )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/multicam_homog_blackout.py
    core
    multicam_homog_blackout )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/multicam_homog_det_suppressor.py
    core
    multicam_homog_det_suppressor )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/multicam_homog_mosaic.py
    core
    multicam_homog_mosaic )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/multicam_homog_tracker.py
    core
    multicam_homog_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/equalize_via_percentiles.py
    core
    equalize_via_percentiles )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/optical_flow.py
    core
    optical_flow )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/frame_diff_trainer.py
    core
    frame_diff_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/homog_iou_tracker.py
    core
    homog_iou_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/homog_iou_trainer.py
    core
    homog_iou_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/ocsort_tracker.py
    core
    ocsort_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/ocsort_trainer.py
    core
    ocsort_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/read_detected_object_set_coco.py
    core
    read_detected_object_set_coco )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/read_object_track_set_coco.py
    core
    read_object_track_set_coco )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/utilities_ply.py
    core
    utilities_ply )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/utilities_coco.py
    core
    utilities_coco )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/write_detected_object_set_coco.py
    core
    write_detected_object_set_coco )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/write_object_track_set_coco.py
    core
    write_object_track_set_coco )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/segmentation_utils.py
    core
    segmentation_utils )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/stitched_media.py
    core
    stitched_media )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/survey_metadata.py
    core
    survey_metadata )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/simple_homog_tracker.py
    core
    simple_homog_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/stabilize_many_images.py
    core
    stabilize_many_images )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/utility_processes.py
    core
    utility_processes )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/utils.py
    core
    utils )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/vital_registration.py
    core
    vital_registration )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/interactive_segmentation.py
    core
    interactive_segmentation )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/curved_measurement.py
    core
    curved_measurement )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/measure_curved_process.py
    core
    measure_curved_process )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/interactive_stereo.py
    core
    interactive_stereo )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/align_cameras_process.py
    core
    align_cameras_process )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/alignment_core.py
    core
    alignment_core )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/interactive_service.py
    core
    interactive_service )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/interactive_vlm.py
    core
    interactive_vlm )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/ollama_vlm.py
    core
    ollama_vlm )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/query_service.py
    core
    query_service )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/index_descriptors.py
    core
    index_descriptors )

  # Compiled bindings exposing the C++ stereo measurement (compute_stereo_measurement,
  # aggregate_lengths) to Python so the interactive stereo service reuses them rather
  # than duplicating the math. The bindings live at the bottom of measurement_utilities.cxx
  # guarded by VIAME_MEASUREMENT_PYTHON_BINDINGS; defining it here makes this build of the
  # file emit only the module (linking viame_core for the implementations).
  find_package( pybind11 REQUIRED )
  kwiver_add_python_library( _measurement
    core
    SOURCES measurement_utilities.cxx )
  target_compile_definitions( python-core-_measurement
    PRIVATE VIAME_MEASUREMENT_PYTHON_BINDINGS )
  target_link_libraries( python-core-_measurement
    PRIVATE ${PYTHON_LIBRARIES} pybind11::pybind11 viame_core )

endif()


# Pipeline adaptation is usable from C++ without the Python loader or algorithm
# implementations in viame_core. Keep the dependency and build footprint small.
kwiver_add_library( viame_embedded_pipeline SHARED
  embedded_pipeline.h embedded_pipeline.cxx )
target_compile_features( viame_embedded_pipeline PUBLIC cxx_std_17 )
target_include_directories( viame_embedded_pipeline PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}> )
target_link_libraries( viame_embedded_pipeline
  PUBLIC kwiver::kwiver_adapter
  PRIVATE kwiver::sprokit_pipeline_util kwiver::vital_config )
# pipeline_builder.h is a private sprokit header, and the installed copy of
# pipe_bakery.h it pulls in includes the private cluster_info.h, which KWIVER
# does not install. Point the quote-include search at the private headers.
find_path( SPROKIT_PIPELINE_UTIL_PRIVATE_DIR cluster_info.h
  PATHS ${KWIVER_INCLUDE_DIRS} PATH_SUFFIXES sprokit/pipeline_util
  NO_DEFAULT_PATH )
if( SPROKIT_PIPELINE_UTIL_PRIVATE_DIR )
  target_include_directories( viame_embedded_pipeline PRIVATE
    ${SPROKIT_PIPELINE_UTIL_PRIVATE_DIR} )
endif()
set_target_properties( viame_embedded_pipeline PROPERTIES
  SOVERSION ${VIAME_VERSION_MAJOR} )
kwiver_install_headers( embedded_pipeline.h SUBDIR viame )
kwiver_install_headers(
  ${CMAKE_CURRENT_BINARY_DIR}/viame_embedded_pipeline_export.h
  NOPATH SUBDIR viame )

if( VIAME_ENABLE_PYTHON )
  kwiver_add_python_library( embedded_pipeline core
    SOURCES embedded_pipeline_python.cxx
    PRIVATE viame_embedded_pipeline ${PYTHON_LIBRARIES} )
endif()

if( VIAME_ENABLE_PYTHON )
  kwiver_add_python_module( ${CMAKE_CURRENT_SOURCE_DIR}/gfit_motion.py core gfit_motion )
endif()
