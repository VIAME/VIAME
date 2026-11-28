###
# Download and install enabled model files
##
if( VIAME_DOWNLOAD_MODELS )

  # Other PyTorch detection, tracking, and training (seed) models
  if( VIAME_ENABLE_PYTORCH )

    # Seed models for model training
    if( VIAME_ENABLE_PYTORCH-NETHARN OR VIAME_ENABLE_PYTORCH-MMDET )
      DownloadAndExtract(
        https://viame.kitware.com/api/v1/item/6ab572e22d17596fb9c5d3d6/download
        d1befaf3b64c185f40a29ed2fca87929
        ${VIAME_DOWNLOAD_DIR}/models-mmdet_primitives-v1.4.tar.gz
        ${CMAKE_CURRENT_SOURCE_DIR} )
    endif()

    if( VIAME_ENABLE_PYTORCH-MDNET )
      DownloadAndExtract(
        https://viame.kitware.com/api/v1/item/6ab572df2d17596fb9c5d3d4/download
        8f6a709478bbd69e4d97fc34ac9b6003
        ${VIAME_DOWNLOAD_DIR}/models-mdnet_tracking_models-v1.0.0.tar.gz
        ${CMAKE_CURRENT_SOURCE_DIR} )
    endif()

    # Default descriptor models, also supplies the efficientnetv2s train seed
    DownloadAndExtract(
      https://viame.kitware.com/api/v1/item/6ab572e42d17596fb9c5d3da/download
      c2a966ee5b48cb123ff6e3739c00b9bf
      ${VIAME_DOWNLOAD_DIR}/models-pytorch_descriptors-v1.3.zip
      ${CMAKE_CURRENT_SOURCE_DIR} )

    # DEIMv2-X COCO weights, the seed of the DEIMv2 training configurations
    if( VIAME_DOWNLOAD_MODELS-DEIMV2 )
      if( VIAME_ENABLE_PYTORCH-DEIMV2 )
        DownloadFile(
          https://huggingface.co/Intellindust/DEIMv2_DINOv3_X_COCO/resolve/b1d81486dce5686b2afcd38a231d086d142c996d/model.safetensors
          ${CMAKE_CURRENT_SOURCE_DIR}/models/deimv2_dinov3_x_coco.safetensors
          5baff04c42e15106ca7d6535d66816b9 )
      else()
        message( FATAL_ERROR
          "VIAME_DOWNLOAD_MODELS-DEIMV2 requires VIAME_ENABLE_PYTORCH-DEIMV2" )
      endif()
    endif()

    # YOLOX-L COCO weights, the stage 1 seed of the YOLOV++ video detector
    if( VIAME_DOWNLOAD_MODELS-YOLOV )
      if( VIAME_ENABLE_PYTORCH-YOLOV )
        DownloadFile(
          https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth
          ${CMAKE_CURRENT_SOURCE_DIR}/models/yolox_l.pth
          4870393c1c6503967ab1858bf16839df )
      else()
        message( FATAL_ERROR
          "VIAME_DOWNLOAD_MODELS-YOLOV requires VIAME_ENABLE_PYTORCH-YOLOV" )
      endif()
    endif()
  endif()

  # EfficientNetV2-M classifier train seed, carried in no model pack
  if( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2M )
    if( VIAME_ENABLE_PYTORCH-NETHARN )
      DownloadFile(
        https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth
        ${CMAKE_CURRENT_SOURCE_DIR}/models/pytorch_efficientnet_v2_m.pth
        17fb8ae09ed0b48dd49a7ec60ec423c4 )
    else()
      message( FATAL_ERROR
        "VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2M requires VIAME_ENABLE_PYTORCH-NETHARN" )
    endif()
  endif()

  # EfficientNetV2-L classifier train seed, carried in no model pack
  if( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2L )
    if( VIAME_ENABLE_PYTORCH-NETHARN )
      DownloadFile(
        https://download.pytorch.org/models/efficientnet_v2_l-59c71312.pth
        ${CMAKE_CURRENT_SOURCE_DIR}/models/pytorch_efficientnet_v2_l.pth
        d59822a1af017c713219c2c715649ee6 )
    else()
      message( FATAL_ERROR
        "VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2L requires VIAME_ENABLE_PYTORCH-NETHARN" )
    endif()
  endif()

endif()

###
# All config files manually-included by default or based on options
##
set( CORE_PIPELINE_FILES
  common_two_cam_input.pipe
  common_three_cam_input.pipe
  common_default_initializer.pipe
  common_default_input.pipe
  common_default_input_16bit.pipe
  common_default_input_with_downsampler.pipe
  common_default_tracker.pipe
  common_empty_tracker.pipe
  common_image_stabilizer.pipe
  common_no_load_input.pipe
  common_no_load_input_with_downsampler.pipe
  common_stabilized_iou_tracker.pipe
  common_stereo_input_with_downsampler.pipe
  common_stereo_input_with_tracks.pipe
  common_train_detector.conf
  convert_model_to_onnx.pipe
  database_apply_svm_models.pipe
  detector_gmm_motion.pipe
  detector_motion_three_frame_diff.pipe
  detector_simple_hough.pipe
  display_annotations.pipe
  filter_debayer.pipe
  filter_debayer_and_depth_map.pipe
  filter_debayer_and_enhance.pipe
  filter_default.pipe
  filter_draw_dets.pipe
  filter_enhance.pipe
  filter_extract_chips.pipe
  filter_normalize_16bit.pipe
  filter_split_and_debayer.pipe
  filter_split_left_side.pipe
  filter_split_right_side.pipe
  filter_stereo_depth_map.pipe
  filter_to_video.pipe
  filter_tracks_only.pipe
  filter_tracks_only_adjust_csv.pipe
  frame_classifier_svm.pipe
  index_existing.pipe
  index_frame.pipe
  index_frame.svm.pipe
  index_frame.svm.gt_only.pipe
  interactive_segmenter_default.conf
  interactive_segmenter_watershed.conf
  interactive_text_query_default.conf
  interactive_stereo_default.conf
  interactive_stereo_template.conf
  stereo_measure_current_annots_default.pipe
  stereo_measure_current_annots_template.pipe
  stereo_detect_and_measure_gmm_motion.pipe
  query_from_track.pipe
  query_retrieval_and_iqr.pipe
  query_video_exemplar.pipe
  sql_init_table.sql
  train_aug_add_color_freq.pipe
  train_aug_add_double_motion.pipe
  train_aug_add_motion.pipe
  train_aug_add_motion_and_color_freq.pipe
  train_aug_add_optical_flow.pipe
  train_aug_add_optical_flow_adaptive.pipe
  train_aug_all_motion.pipe
  train_aug_enhance_and_add_motion.pipe
  train_aug_hue_shifting_only.pipe
  train_aug_intensity_color_freq_motion.pipe
  train_aug_intensity_hue_motion.pipe
  train_aug_motion_only.pipe
  train_aug_equalize_via_percentiles.pipe
  train_aug_equalize_via_percentiles_npy.pipe
  train_aug_split_and_stereo.pipe
  train_aug_split.pipe
  transcode_compress.pipe
  transcode_default.pipe
  transcode_draw_dets.pipe
  transcode_enhance.pipe
  transcode_tracks_only.pipe
  utility_add_head_tail_keypoints_from_dets.pipe
  utility_add_segmentations_watershed.pipe
  utility_empty_frame_lbls_auto.pipe
  utility_empty_frame_lbls_fixed_interval.pipe
  utility_link_detections_default.pipe
  utility_max_points_per_poly.pipe
  utility_remove_dets_in_ignore_regions.pipe
  utility_register_frames.pipe
  utility_register_frames_2-cam.pipe
  utility_register_frames_3-cam.pipe
  utility_text_query_ollama_vlm_no_tracking.pipe
  utility_text_query_ollama_vlm_tracking.pipe
)

# Configs which differ based on CPU vs GPU
if( VIAME_ENABLE_CUDA )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    common_default_descriptor.pipe
    query_augment_image.pipe
  )
else()
  install( FILES common_default_descriptor.cpu.pipe
    DESTINATION configs/pipelines
    RENAME common_default_descriptor.pipe )
  install( FILES query_augment_image.cpu.pipe
    DESTINATION configs/pipelines
    RENAME query_augment_image.pipe )
endif()

# Pytorch specific configs
if( VIAME_ENABLE_PYTORCH )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_default.conf
    train_frame_classifier_default.conf
    train_reclassifier_default.conf
  )
endif()

# Configs used exclusively for VIEW
if( VIAME_ENABLE_VIVIA )
  set( GUI_PIPELINE_FILES
    embedded_single_stream/filter_debayer.pipe
    embedded_single_stream/filter_debayer_and_enhance.pipe
    embedded_single_stream/filter_enhance.pipe
    embedded_single_stream/generate_empty_frame_lbls_0001fr.pipe
    embedded_single_stream/generate_empty_frame_lbls_0010fr.pipe
    embedded_single_stream/generate_empty_frame_lbls_0100fr.pipe
    embedded_single_stream/generate_empty_frame_lbls_1000fr.pipe
    embedded_single_stream/generate_empty_frame_lbls_auto.pipe
    embedded_single_stream/generic_proposal_detector.pipe
    embedded_single_stream/local_deep_detector.pipe
    embedded_single_stream/local_deep_detector_with_def_tracker.pipe
    embedded_single_stream/local_deep_detector_with_stab_tracker.pipe
    embedded_single_stream/local_svm_frame_classifier.pipe
  )

  if( VIAME_ENABLE_PYTORCH )
    set( GUI_PIPELINE_FILES ${GUI_PIPELINE_FILES}
      embedded_single_stream/train_deep_detector_cfrnn.pipe )
  endif()

  install( FILES       ${GUI_PIPELINE_FILES}
           DESTINATION configs/pipelines/embedded_single_stream )
endif()

if( VIAME_ENABLE_SVM )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    query_and_iqr.pipe
    query_and_iqr_adaboost.pipe
    train_frame_classifier_libsvm_svm.conf
  )
endif()

if( VIAME_ENABLE_OPENCV )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    detector_calibration_target.pipe
    stereo_calibrate_cameras_default.pipe
    stereo_calibrate_cameras_fast.pipe
    stereo_compute_rectified_disparity.pipe
    stereo_measure_current_annots_sgbm.pipe
    stereo_detect_calibration_target.pipe
    register_multimodal_unsync_ocv.pipe
    register_using_homographies.pipe
    tracker_calibration_target.pipe
    utility_calibrate_cameras_default_2-cam.pipe
    utility_calibrate_cameras_fast_2-cam.pipe
    utility_calibrate_single_camera.pipe
    utility_calibrate_stitched_stereo_pair.pipe
    utility_warp_annotations_2-cam.pipe
  )
endif()

if( VIAME_ENABLE_PYTORCH-RF-DETR )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    common_train_rf_detr.conf
    train_detector_rf_detr_default.conf
    train_detector_rf_detr_n_384.conf
    train_detector_rf_detr_l_seg_720.conf
    train_detector_rf_detr_l_1024.conf
    train_detector_rf_detr_l_1728.conf
    train_detector_rf_detr_l_1728_video.conf
    train_detector_rf_detr_l_1728_video_control.conf
    train_detector_rf_detr_l_1728_video_long.conf
    train_detector_rf_detr_l_1728_video_context_grad.conf
    train_detector_rf_detr_l_1728_video_1s2s.conf
    train_detector_rf_detr_l_1728_mot_opt.conf
    train_detector_rf_detr_l_seg_1728.conf
    train_detector_rf_detr_l_seg_1728_mot_all.conf
    train_detector_rf_detr_l_seg_1728_mot_opt.conf
    train_detector_rf_detr_l_seg_kp_1728.conf )
endif()

if( VIAME_ENABLE_PYTORCH-SLEAP )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_reclassifier_sleap_head_tail.conf )
endif()

if( VIAME_ENABLE_PYTORCH-DEIMV2 )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_deimv2_x_1024.conf
    train_detector_deimv2_x_1280.conf )
endif()

if( VIAME_ENABLE_PYTORCH-YOLOV )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_yolov_l_1728_video.conf )
endif()

if( VIAME_ENABLE_PYTORCH-LITDET )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_litdet_frcnn.conf
    train_detector_litdet_ssd.conf )
endif()

if( VIAME_ENABLE_PYTORCH-PTSEFORMER )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_ptseformer_r101_1728.conf )
endif()

if( VIAME_ENABLE_PYTORCH-DETECTRON2 )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_detectron2_frcnn.conf
  )
endif()


if( VIAME_ENABLE_PYTORCH-NETHARN )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_netharn_cfrnn.conf
    train_detector_netharn_cfrnn.grid_only.20ep.conf
    train_detector_netharn_cfrnn.grid_only.40ep.conf
    train_detector_netharn_cfrnn.grid_only.conf
    train_detector_netharn_rf_detr_l_1728.conf
    train_detector_netharn_rf_detr_l_seg_kp_1728.conf
    train_frame_classifier_netharn_efficientnet.conf
    train_frame_classifier_netharn_resnet.conf
    train_reclassifier_netharn_efficientnet.conf
    train_reclassifier_netharn_resnet.conf
  )
endif()

if( VIAME_ENABLE_PYTORCH-HUGGINGFACE )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    detector_huggingface_zeroshot.pipe )
endif()

if( VIAME_ENABLE_PYTORCH-MIT-YOLO )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_detector_mit_yolo_v9_c_640.conf
    train_detector_mit_yolo_v9_s_640.conf )
endif()

if( VIAME_ENABLE_PYTORCH )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_tracker_botsort.conf
    train_tracker_deepsort.conf
  )
endif()

if( VIAME_ENABLE_PYTHON )
  set( CORE_PIPELINE_FILES ${CORE_PIPELINE_FILES}
    train_tracker_bytetrack.conf
    train_tracker_default.conf
    train_tracker_ocsort.conf
    train_tracker_tree_link.conf )
endif()

if( VIAME_ENABLE_SEAL OR VIAME_DOWNLOAD_MODELS-ARCTIC-SEAL )
  set( DUAL_EMBEDDED_FILES
    embedded_dual_stream/local_trained_eo_detector.pipe
    embedded_dual_stream/local_trained_ir_detector.pipe )

  if( VIAME_ENABLE_PYTORCH-NETHARN )
    set( DUAL_EMBEDDED_FILES ${DUAL_EMBEDDED_FILES}
      embedded_dual_stream/train_cfrnn_eo.pipe
      embedded_dual_stream/train_cfrnn_ir.pipe )
  endif()

  install( FILES       ${DUAL_EMBEDDED_FILES}
           DESTINATION configs/pipelines/embedded_dual_stream )
endif()

###
# Perform actual installation steps
##
if( VIAME_ENABLE_WEB_EXCLUDES )
  set( VIAME_WEB_FILES_TO_IGNORE
    database_apply_svm_models.pipe
    detector_simple_hough.pipe
    frame_classifier_svm.pipe
  )

  foreach( ITEM ${VIAME_WEB_FILES_TO_IGNORE} )
    list( REMOVE_ITEM CORE_PIPELINE_FILES "${ITEM}" )
  endforeach()
endif()

###
# Perform actual installation steps
##
install( FILES       ${CORE_PIPELINE_FILES}
         DESTINATION configs/pipelines )
install( DIRECTORY   templates
         DESTINATION configs/pipelines )

# The TreeLink link model is in the repository, so it ships without downloads.
install( FILES       models/fish_tree_link_tracker.npz
         DESTINATION configs/pipelines/models )

if( VIAME_DOWNLOAD_MODELS )
  install( DIRECTORY   models
           DESTINATION configs/pipelines )

  if( VIAME_DOWNLOAD_MODELS-ARCTIC-SEAL )
    install( DIRECTORY   transformations
             DESTINATION configs/pipelines )
  endif()
endif()
