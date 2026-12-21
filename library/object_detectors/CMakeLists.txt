# Object detectors
#
# Imported from kwiver in P5-T04: arrows/ocv's three detectors, and the two
# detector processes from sprokit/processes/core. The namespace is still
# kwiver's, and phase 8 is where that changes.
#
# P7-T04 took OpenCV out: the two detectors that stayed C++ run on
# `image_kernels` and `hough_circle` is `hough_circle_detector.py`, so this
# directory links neither OpenCV nor the bridge.
#
# The empty and full-frame detectors came from the `core` plugin in P2-T05,
# and `windowed_detector` is the merge of the two chippers that were in
# the `core` plugin and the `opencv` plugin: one implementation, registered as
# `windowed` with `ocv_windowed` an alias. `windowed_utils` went down to
# `image_kernels`, where the refiner and the trainer can reach it too. The
# pytorch detectors and the shared `base` helpers came from the `pytorch` plugin
# in P2-T05, the detectors as one python subpackage per option.

set( plugin_headers
  detect_heat_map.h
  empty_detector.h
  detect_motion_3frame_differencing.h
  example_detector.h
  full_frame_detector.h
  windowed_detector.h
  )

set( plugin_sources
  detect_heat_map.cxx
  empty_detector.cxx
  detect_motion_3frame_differencing.cxx
  example_detector.cxx
  full_frame_detector.cxx
  windowed_detector.cxx
  )


viame_install_headers(
  SUBDIR     viame/object_detectors
  ${plugin_headers}
  )

viame_install_headers(
  ${CMAKE_CURRENT_BINARY_DIR}/viame_object_detectors_export.h
  NOPATH   SUBDIR     viame/object_detectors
  )

viame_add_library( viame_object_detectors
  ${plugin_headers}
  ${plugin_sources}
  )

target_include_directories( viame_object_detectors PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )

target_link_libraries( viame_object_detectors
  PUBLIC               kwiver::vital
                       kwiver::vital_algo
                       kwiver::vital_config
                       kwiver::vital_exceptions
                       kwiver::vital_logger
                       kwiver::vital_util
                       viame_image_kernels
                       # codecs/, for the debug frames the motion detector
                       # saves when a debug_dir is configured
                       viame_image_io
  )


set_target_properties( viame_object_detectors PROPERTIES
  SOVERSION            ${VIAME_VERSION_MAJOR}
  )

viame_register_statically( viame_object_detectors
  register_algorithms.cxx
  )


###
# darknet's detector
#
# `lite-library-layout.md` puts it in this directory, and it was
# the `darknet` plugin until P7-T08's follow-up moved it here. Its trainer was
# removed when darknet was vendored for inference only.
#
# **Its own library rather than part of `viame_object_detectors`**, which is
# not tidiness. darknet is a large optional dependency, and
# `viame_object_detectors` is what the `core` plugin links for `windowed_utils`
# -- so folding darknet into it put libdarknet on the load path of
# everything that links `viame_core`, and back when darknet still carried
# OpenCV a gtest touching none of it failed to start for want of
# `libopencv_highgui`. An optional dependency belongs behind its own door.
##
if( VIAME_ENABLE_DARKNET )
  viame_install_headers(
    SUBDIR     viame/object_detectors
    darknet_detector.h
    )

  viame_install_headers(
    ${CMAKE_CURRENT_BINARY_DIR}/viame_object_detectors_darknet_export.h
    NOPATH   SUBDIR     viame/object_detectors
    )

  viame_add_library( viame_object_detectors_darknet
    darknet_detector.h
    darknet_detector.cxx
    )

  target_include_directories( viame_object_detectors_darknet PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    )

  target_link_libraries( viame_object_detectors_darknet
    PUBLIC               kwiver::vital
                         kwiver::vital_algo
                         kwiver::vital_config
                         kwiver::vital_logger
                         viame_object_detectors
    PRIVATE              $<BUILD_INTERFACE:viame::darknet>
                         viame_image_kernels
    )

  set_target_properties( viame_object_detectors_darknet PROPERTIES
    SOVERSION            ${VIAME_VERSION_MAJOR}
    )

  viame_register_statically( viame_object_detectors_darknet
    register_darknet.cxx
    )

endif()

###
# Processes
##
set( process_headers
  detect_in_subregions_process.h
  detect_motion_process.h
  image_object_detector_process.h
  )

set( process_sources
  register_processes.cxx
  detect_in_subregions_process.cxx
  detect_motion_process.cxx
  image_object_detector_process.cxx
  )

viame_add_plugin( viame_processes_object_detectors
  KIND        PROCESSES
  SOURCES          ${process_sources}
                   ${process_headers}
  PRIVATE          kwiver::sprokit_pipeline
                   kwiver::vital
                   kwiver::vital_vpm
                   kwiver::vital_logger
                   kwiver::vital_config
                   kwiver::vital_util
                   kwiver::vital_exceptions
                   kwiver::vital_algo
                   # `detect_in_subregions` chips the regions it is given
                   viame_image_kernels
                   viame_object_detectors
  )

###
# Vertex AI
#
# Processes that send detection requests to, and submit training jobs for, a
# Google Vertex AI endpoint, from `vertex-ai` in P2-T08. The REST client they
# share is `utilities`' `viame_vertex_ai`, built only when OpenSSL is found.
##
if( VIAME_ENABLE_VERTEX_AI AND TARGET viame_vertex_ai )
  viame_add_plugin( viame_processes_vertex_ai
    KIND        PROCESSES
    SOURCES          register_processes_vertex_ai.cxx
                     vertex_ai_detector.cxx
                     vertex_ai_detector.h
                     vertex_ai_trainer.cxx
                     vertex_ai_trainer.h
    PRIVATE          viame_vertex_ai
                     kwiver::sprokit_pipeline
                     kwiver::vital
                     kwiver::vital_util
    )

  target_include_directories( viame_processes_vertex_ai PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    )
endif()

###
# Python implementations
##
if( VIAME_ENABLE_PYTHON )
  # Everything in the directory: `hough_circle_detector`, which was C++
  # until P7-T04 -- the Hough gradient transform is not an image_kernels
  # primitive, so it stays cv2's -- and the GMM motion detector
  # (`stereo_algos`, `stereo_processes`) from the `opencv` plugin in P2-T05.
  viame_add_python_package( object_detectors
    EXCLUDE "^(onnx|mmdet|netharn|huggingface|mit_yolo|ultralytics|learn|rf_detr|litdet|detectron2|deimv2)/" )

  # The onnxruntime detector, from the `onnx` plugin in P2-T05. Its own
  # subpackage so that a build without ONNX neither installs it nor
  # declares it -- which is what the `onnx` plugin not being added achieved.
  viame_add_python_package( object_detectors/onnx
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/onnx
    CONDITION VIAME_ENABLE_ONNX )

  # The pytorch detectors, from the `pytorch` plugin in P2-T05: one subpackage
  # per option, each declaring only what it installs.
  foreach( gate IN ITEMS
      "mmdet:MMDET" "netharn:NETHARN" "huggingface:HUGGINGFACE"
      "mit_yolo:MIT-YOLO" "ultralytics:ULTRALYTICS" "rf_detr:RF-DETR"
      "litdet:LITDET" "detectron2:DETECTRON2" "deimv2:DEIMV2" )
    string( REPLACE ":" ";" gate "${gate}" )
    list( GET gate 0 subdir )
    list( GET gate 1 option )
    viame_add_python_package( object_detectors/${subdir}
      DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}
      CONDITION VIAME_ENABLE_PYTORCH VIAME_ENABLE_PYTORCH-${option} )
  endforeach()

  # ---------------------------------------------------------------------------
  # Vendored forks: `viame.rfdetr`, `viame.sam2`
  #
  # Both are forks whose PyPI name resolves to different software -- rfdetr's
  # `resolution` is an int upstream and a `(height, width)` tuple here; sam2's
  # published 1.1.0 is not the 1.0 this builds. So the wheel can neither
  # depend on those names nor ship its own code under them, and carries them
  # inside the `viame` package instead.
  #
  # `vendor_python_fork.py` rewrites the self-imports, the string module
  # paths, and -- for sam2 -- the 181 `_target_:` lines its Hydra configs use
  # to name modules, plus `initialize_config_module`. An alias would have been
  # less work and is wrong: with the real package also installed, the vendored
  # code's own imports resolve against *that* copy through the path finder.
  #
  # Done at build time from the submodule, so the fork stays a clean checkout
  # and an upstream merge never conflicts with the rewrite. A fork VIAME
  # patches gets its patch overlay applied first -- vendoring the raw
  # submodule would silently drop those edits.
  #
  # `install( DIRECTORY )` rather than `viame_add_python_package`, which globs
  # `*.py`: rfdetr's backbone reads six `dinov2_configs/*.json` at runtime and
  # sam2 is built entirely from 13 YAML files.
  # ---------------------------------------------------------------------------
  #
  # `target` may be a path, `foundation_stereo/core`, for a fork that installs
  # more than one top-level package; ALSO names the others its code imports,
  # as `name=viame.dotted.target`, and EXTRA_DIRS vendors a directory from
  # outside `package_subdir` beneath it, as `src=relative`.
  function( viame_vendor_fork name target fork_dir package_subdir )
    set( oneValueArgs PATCHES DIFF LICENCE )
    set( multiValueArgs ALSO EXTRA_DIRS )
    cmake_parse_arguments( VF "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN} )

    # A fork whose submodule was never checked out is an empty directory.
    # Say so and carry on, as `viame_python_forks.cmake` does for the same
    # case, rather than failing a configure that may never run its pipelines;
    # the `baseline:install` manifest is what notices it missing from a build
    # that ships it.
    if( NOT EXISTS "${fork_dir}/${package_subdir}/__init__.py" )
      message( WARNING
        "Not vendoring viame.${target}: ${fork_dir} is not checked out.\n"
        "    git submodule update --init ${fork_dir}" )
      return()
    endif()

    _viame_python_package( vf_package )
    set( built
         "${kwiver_python_output_path}/${python_sitename}/${vf_package}/${target}" )
    string( REPLACE "/" "." dotted "${target}" )
    if( NOT VF_LICENCE )
      set( VF_LICENCE "${fork_dir}/LICENSE" )
    endif()
    foreach( also IN LISTS VF_ALSO )
      list( APPEND patch_extra --also "${also}" )
    endforeach()
    foreach( extra IN LISTS VF_EXTRA_DIRS )
      list( APPEND patch_extra --extra-dir "${fork_dir}/${extra}" )
    endforeach()

    set( patch_arg )
    # git applies a fork's diff; named rather than left to PATH, which a
    # Windows build shell (vcvarsall's, the wheel matrix's) may not carry
    if( NOT GIT_EXECUTABLE )
      find_package( Git QUIET )
    endif()
    if( GIT_EXECUTABLE )
      list( APPEND patch_arg --git "${GIT_EXECUTABLE}" )
    endif()
    if( VF_PATCHES AND EXISTS "${VF_PATCHES}" )
      list( APPEND patch_arg --patches "${VF_PATCHES}" )
    endif()

    # A fork whose changes are carried as a unified diff rather than as whole
    # replacement files. Without this the vendored copy came from the
    # **unpatched** submodule, so `viame.rfdetr` shipped code the fork's own
    # wheel did not have.
    if( VF_DIFF AND EXISTS "${VF_DIFF}" )
      list( APPEND patch_arg --diff "${VF_DIFF}" )
    endif()

    execute_process(
      COMMAND "${PYTHON_EXECUTABLE}"
              "${VIAME_CMAKE_DIR}/viame/vendor_python_fork.py"
              --source  "${fork_dir}/${package_subdir}"
              --name    "${name}"
              --target  "viame.${dotted}"
              --licence "${VF_LICENCE}"
              --output  "${built}"
              ${patch_arg} ${patch_extra}
      RESULT_VARIABLE vf_result
      OUTPUT_VARIABLE vf_output
      ERROR_VARIABLE  vf_error
      )
    if( NOT vf_result EQUAL 0 )
      message( FATAL_ERROR
        "vendor_python_fork.py failed for ${name} (${vf_result}):\n"
        "${vf_output}${vf_error}" )
    endif()
    string( STRIP "${vf_output}" vf_output )
    message( STATUS "${vf_output}" )

    install( DIRECTORY "${built}/"
      DESTINATION "${kwiver_python_install_path}/${vf_package}/${target}"
      COMPONENT   runtime
      PATTERN "__pycache__" EXCLUDE
      )
  endfunction()

  if( VIAME_ENABLE_PYTHON AND VIAME_ENABLE_PYTORCH )
    if( VIAME_ENABLE_PYTORCH-RF-DETR )
      viame_vendor_fork( rfdetr rfdetr
        "${CMAKE_SOURCE_DIR}/packages/pytorch-libs/rf-detr" "src/rfdetr" )
    endif()
    if( VIAME_ENABLE_PYTORCH-SAM2 )
      viame_vendor_fork( sam2 sam2
        "${CMAKE_SOURCE_DIR}/packages/pytorch-libs/sam2" "sam2"
        PATCHES "${CMAKE_SOURCE_DIR}/packages/patches/sam2/sam2" )
    endif()

    # The research forks below have no wheel on any index, or carry a VIAME
    # patch a published wheel lacks, so a `pip install viame` could not reach
    # them otherwise. Their own packages are still built and installed by
    # `viame_python_forks.cmake` for a desktop install; VIAME's code imports
    # these copies on both.
    set( _pl "${CMAKE_SOURCE_DIR}/packages/pytorch-libs" )
    set( _pa "${CMAKE_SOURCE_DIR}/packages/patches" )
    if( VIAME_ENABLE_PYTORCH-DEIMV2 )
      # Upstream ships no packaging; its `engine/` is the package and
      # `configs/` the model configurations beside it.
      viame_vendor_fork( engine deimv2 "${_pl}/deimv2" "engine"
        PATCHES "${_pa}/deimv2/engine"
        EXTRA_DIRS "configs=configs" )
    endif()
    if( VIAME_ENABLE_PYTORCH-DINO3 )
      viame_vendor_fork( dinov3 dinov3 "${_pl}/dino3" "dinov3"
        LICENCE "${_pl}/dino3/LICENSE.md" )
    endif()
    if( VIAME_ENABLE_PYTORCH-LITDET )
      viame_vendor_fork( lightning_hydra_detection lightning_hydra_detection
        "${_pl}/litdet" "src/lightning_hydra_detection" )
    endif()
    if( VIAME_ENABLE_PYTORCH-MIT-YOLO )
      viame_vendor_fork( yolo yolo "${_pl}/mit-yolo" "yolo" )
    endif()
    if( VIAME_ENABLE_PYTORCH-SAM3 )
      viame_vendor_fork( sam3 sam3 "${_pl}/sam3" "sam3"
        PATCHES "${_pa}/sam3/sam3"
        DIFF    "${_pa}/sam3.patch" )
    endif()
    if( VIAME_ENABLE_PYTORCH-SLEAP )
      viame_vendor_fork( sleap_nn sleap_nn "${_pl}/sleap-nn" "sleap_nn"
        DIFF "${_pa}/sleap-nn.patch" )
    endif()
    if( VIAME_ENABLE_PYTORCH-NETHARN OR VIAME_ENABLE_PYTORCH-MMDET )
      viame_vendor_fork( imgaug imgaug "${_pl}/imgaug" "imgaug" )
    endif()
    if( VIAME_ENABLE_PYTORCH-STEREO )
      # Two top-level packages, `core` and `depth_anything`, each importing
      # the other; under one parent so the generic `core` claims no name.
      set( _fs viame.foundation_stereo )
      viame_vendor_fork( core foundation_stereo/core
        "${_pl}/foundation-stereo" "core"
        PATCHES "${_pa}/foundation-stereo/core"
        ALSO "depth_anything=${_fs}.depth_anything" )
      viame_vendor_fork( depth_anything foundation_stereo/depth_anything
        "${_pl}/foundation-stereo" "depth_anything"
        PATCHES "${_pa}/foundation-stereo/depth_anything"
        ALSO "core=${_fs}.core" )
      _viame_python_package( _fs_package )
      set( _fs_init "${CMAKE_CURRENT_BINARY_DIR}/foundation_stereo_init.py" )
      file( WRITE "${_fs_init}"
        "\"\"\"FoundationStereo, vendored from packages/pytorch-libs/"
        "foundation-stereo.\"\"\"\n" )
      install( FILES "${_fs_init}"
        DESTINATION "${kwiver_python_install_path}/${_fs_package}/foundation_stereo"
        RENAME      "__init__.py"
        COMPONENT   runtime )
    endif()
  endif()

  # Each backend's trainer, launcher and onnx exporter sit beside its
  # detector since P2-T07, under the same option; `netharn/netharn` and the
  # `learn` packages are the vendored trees the detectors and trainers share.
  #
  # `learn/` also carries the vendored ReMax tree the remax detectors build
  # on, which lite-library-layout.md sends to a wheel in P9. Its CUDA
  # extension's `setup.py` and `test.py` were never installed and are not now.
  viame_add_python_package( object_detectors/learn
    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/learn
    EXCLUDE "^remax/model/ops/(setup|test)\\.py$"
            # of the vendored learn packages, only these were ever installed
            "^(pydensecrf|panopticapi)/"
    CONDITION VIAME_ENABLE_PYTORCH VIAME_ENABLE_PYTORCH-LEARN )
endif()

target_include_directories( viame_processes_object_detectors PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )
