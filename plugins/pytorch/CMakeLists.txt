
kwiver_create_python_init( pytorch )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/utilities.py
  pytorch
  utilities )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/kwcoco_train_detector.py
  pytorch
  kwcoco_train_detector )

if( VIAME_ENABLE_PYTORCH-LEARN )
  add_subdirectory( learn )
endif()

add_subdirectory( minima_loftr )

add_subdirectory( srnn )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/srnn_tracker.py
  pytorch
  srnn_tracker )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/srnn_trainer.py
  pytorch
  srnn_trainer )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/deepsort_tracker.py
  pytorch
  deepsort_tracker )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/deepsort_trainer.py
  pytorch
  deepsort_trainer )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/botsort_tracker.py
  pytorch
  botsort_tracker )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/botsort_trainer.py
  pytorch
  botsort_trainer )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/motr_tracker.py
  pytorch
  motr_tracker )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/motr_trainer.py
  pytorch
  motr_trainer )

kwiver_add_python_module(
  ${CMAKE_CURRENT_SOURCE_DIR}/__init__.py
  pytorch
  __init__ )

if( VIAME_ENABLE_ONNX)

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/convert_to_onnx_process.py
    pytorch
    convert_to_onnx_process )

  if( VIAME_ENABLE_DARKNET )
    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/onnx_exporters/darknet_to_onnx.py
      pytorch
      darknet_to_onnx )
  endif()

endif()

if( VIAME_ENABLE_PYTORCH-MMDET )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mmdet_compatibility.py
    pytorch
    mmdet_compatibility )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mmdet_detector.py
    pytorch
    mmdet_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mmdet_trainer.py
    pytorch
    mmdet_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mmdet_launcher.py
    pytorch
    mmdet_launcher )

endif()

if( VIAME_ENABLE_PYTORCH-NETHARN )

  add_subdirectory( netharn )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/netharn_classifier.py
    pytorch
    netharn_classifier )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/netharn_detector.py
    pytorch
    netharn_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/netharn_trainer.py
    pytorch
    netharn_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/netharn_refiner.py
    pytorch
    netharn_refiner )
  
    if( VIAME_ENABLE_ONNX)

      kwiver_add_python_module(
        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_exporters/netharn_mmdet_to_onnx.py
        pytorch
        netharn_mmdet_to_onnx )

      kwiver_add_python_module(
        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_exporters/netharn_clf_to_onnx.py
        pytorch
        netharn_clf_to_onnx )

    endif()

endif()

if( VIAME_ENABLE_PYTORCH-HUGGINGFACE )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/huggingface_zeroshot_detector.py
    pytorch
    huggingface_zeroshot_detector )

endif()

if( VIAME_ENABLE_PYTORCH-MIT-YOLO )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mit_yolo_trainer.py
    pytorch
    mit_yolo_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mit_yolo_detector.py
    pytorch
    mit_yolo_detector )

  if( VIAME_ENABLE_ONNX)

      kwiver_add_python_module(
        ${CMAKE_CURRENT_SOURCE_DIR}/onnx_exporters/yolomit_to_onnx.py
        pytorch
        yolomit_to_onnx )

    endif()

endif()

if( VIAME_ENABLE_PYTORCH-ULTRALYTICS )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/ultralytics_detector.py
    pytorch
    ultralytics_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/ultralytics_trainer.py
    pytorch
    ultralytics_trainer )

endif()

if( VIAME_ENABLE_PYTORCH-MDNET )

  add_subdirectory( mdnet )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/mdnet_tracker.py
    pytorch
    mdnet_tracker )

endif()

if( VIAME_ENABLE_PYTORCH-SIAMMASK )

  add_subdirectory( siammask )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/siammask_tracker.py
    pytorch
    siammask_tracker )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/siammask_trainer.py
    pytorch
    siammask_trainer )

endif()

if( VIAME_ENABLE_PYTORCH-LEARN )

  add_subdirectory( remax )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/maskcut_detector.py
    pytorch
    maskcut_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/cutler_trainer.py
    pytorch
    cutler_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/remax_convnext_detector.py
    pytorch
    remax_convnext_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/remax_convnext_trainer.py
    pytorch
    remax_convnext_trainer )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/remax_dino_detector.py
    pytorch
    remax_dino_detector )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/remax_dino_trainer.py
    pytorch
    remax_dino_trainer )

endif()

if( VIAME_ENABLE_PYTORCH-SAM2 )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam2_refiner.py
      pytorch
      sam2_refiner )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam2_segmenter.py
      pytorch
      sam2_segmenter )

endif()

if( VIAME_ENABLE_PYTORCH-SAM3 )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_utilities.py
      pytorch
      sam3_utilities )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_segmenter.py
      pytorch
      sam3_segmenter )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_text_query.py
      pytorch
      sam3_text_query )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_tracker.py
      pytorch
      sam3_tracker )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_refiner.py
      pytorch
      sam3_refiner )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_trainer.py
      pytorch
      sam3_trainer )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_tracker_training.py
      pytorch
      sam3_tracker_training )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_detector_training.py
      pytorch
      sam3_detector_training )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_training_common.py
      pytorch
      sam3_training_common )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/sam3_detector.py
      pytorch
      sam3_detector )

endif()

if( VIAME_ENABLE_PYTORCH-STEREO )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/foundation_stereo.py
      pytorch
      foundation_stereo )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/fast_foundation_stereo.py
      pytorch
      fast_foundation_stereo )

endif()

if( VIAME_ENABLE_PYTORCH-DINO3 )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/dino_matcher.py
      pytorch
      dino_matcher )

endif()

if( VIAME_ENABLE_PYTORCH-RF-DETR )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/rf_detr_detector.py
      pytorch
      rf_detr_detector )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/rf_detr_refiner.py
      pytorch
      rf_detr_refiner )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/rf_detr_trainer.py
      pytorch
      rf_detr_trainer )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/rf_detr_launcher.py
      pytorch
      rf_detr_launcher )

endif()

if( VIAME_ENABLE_PYTORCH-DEIMV2 )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/deimv2_trainer.py
      pytorch
      deimv2_trainer )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/deimv2_launcher.py
      pytorch
      deimv2_launcher )

endif()

if( VIAME_ENABLE_PYTORCH-YOLOV )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/yolov_common.py
      pytorch
      yolov_common )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/yolov_detector.py
      pytorch
      yolov_detector )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/yolov_trainer.py
      pytorch
      yolov_trainer )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/yolov_launcher.py
      pytorch
      yolov_launcher )

endif()

if( VIAME_ENABLE_PYTORCH-PTSEFORMER )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/ptseformer_common.py
      pytorch
      ptseformer_common )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/ptseformer_detector.py
      pytorch
      ptseformer_detector )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/ptseformer_trainer.py
      pytorch
      ptseformer_trainer )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/ptseformer_launcher.py
      pytorch
      ptseformer_launcher )

endif()

if( VIAME_ENABLE_PYTORCH-LITDET )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/litdet_detector.py
      pytorch
      litdet_detector )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/litdet_trainer.py
      pytorch
      litdet_trainer )

endif()

if( VIAME_ENABLE_PYTORCH-DETECTRON2 )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/detectron2_detector.py
      pytorch
      detectron2_detector )

    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/detectron2_trainer.py
      pytorch
      detectron2_trainer )

endif()

if( VIAME_ENABLE_PYTORCH-VISION )
  add_subdirectory( torchvision )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/torchvision_descriptors.py
    pytorch
    torchvision_descriptors )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/torchvision_augment_process.py
    pytorch
    torchvision_augment_process )

  kwiver_add_python_module(
    ${CMAKE_CURRENT_SOURCE_DIR}/pair_stereo_tracks.py
    pytorch
    pair_stereo_tracks )
endif()

if( VIAME_ENABLE_PYTORCH-SLEAP )
  foreach( MODULE sleap_common sleap_trainer sleap_launcher sleap_refiner )
    kwiver_add_python_module(
      ${CMAKE_CURRENT_SOURCE_DIR}/${MODULE}.py
      pytorch
      ${MODULE} )
  endforeach()
endif()

kwiver_add_python_module( ${CMAKE_CURRENT_SOURCE_DIR}/cuda_preprocess.py pytorch cuda_preprocess )
