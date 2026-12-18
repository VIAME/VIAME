###    (V) (°,,,°) (V)     <><     (V) (°,,,°) (V)    <><     (V) (°,,,°) (V)
# Top-level CMakeLists.txt build file for the VIAME super-build and project
##  ) (V)    <><     (V) (°,,,°) (V)     <><     (V) (°,,,°) (V)    <><

cmake_minimum_required( VERSION 3.16.0 )
set( CMAKE_CXX_STANDARD 17 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )

project( VIAME )

###
# Core versioning flags
##

set( VIAME_VERSION_MAJOR 1 )
set( VIAME_VERSION_MINOR 0 )
set( VIAME_VERSION_PATCH 0 )

set( VIAME_VERSION "${VIAME_VERSION_MAJOR}.${VIAME_VERSION_MINOR}.${VIAME_VERSION_PATCH}" )

###
# Add global cmake properties
##
include( CMakeDependentOption )

if( POLICY CMP0053 )
  cmake_policy( SET CMP0053 NEW )
endif()

if( POLICY CMP0074 )
  cmake_policy( SET CMP0074 NEW )
endif()

if( POLICY CMP0144 )
  cmake_policy( SET CMP0144 NEW )
endif()

if( POLICY CMP0135 )
  cmake_policy( SET CMP0135 NEW )
endif()

if( POLICY CMP0146 )
  cmake_policy( SET CMP0146 OLD )
endif()

###
# Add script folders for cmake functions
##
list( INSERT CMAKE_MODULE_PATH 0
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake"
      "${KWIVER_CMAKE_DIR}" )

###
# Helper macros used across all cmakelists files in this project
##
include( common_macros )
include( old_version_checks )

###
# Add other common paths usable throughout all CMakeLists files
##
set( VIAME_SOURCE_DIR               "${CMAKE_SOURCE_DIR}" )
set( VIAME_CMAKE_DIR                "${CMAKE_SOURCE_DIR}/cmake" )
set( VIAME_BINARY_DIR               "${CMAKE_BINARY_DIR}/build" )
set( VIAME_BUILD_PREFIX             "${CMAKE_BINARY_DIR}/build" )
set( VIAME_PACKAGES_DIR             "${VIAME_SOURCE_DIR}/packages" )
set( VIAME_PATCHES_DIR              "${VIAME_PACKAGES_DIR}/patches" )
set( VIAME_DOWNLOAD_DIR             "${VIAME_PACKAGES_DIR}/downloads" )

###
# Add paths which control the output directories of all final install files
#
# When in super-build mode, everything is 'make installed' into these directories
# at build time ('make') instead of at ('make install') time due to the nature
# of cmake super-builds.
##
set( VIAME_BUILD_INSTALL_PREFIX     "${CMAKE_BINARY_DIR}/install"
     CACHE STRING                   "Installation directory to place all final output files" )
mark_as_advanced( VIAME_BUILD_INSTALL_PREFIX )

set( VIAME_INSTALL_PREFIX           "${VIAME_BUILD_INSTALL_PREFIX}"
     CACHE INTERNAL                 "Synonym for VIAME_BUILD_INSTALL_PREFIX" FORCE )
set( CMAKE_INSTALL_PREFIX           "${VIAME_BUILD_INSTALL_PREFIX}"
     CACHE INTERNAL                 "Synonym for VIAME_BUILD_INSTALL_PREFIX" FORCE )

###
# GPU and FFMPEG utilization flags used across projects
##
option( VIAME_ENABLE_CUDA           "Enable CUDA-Dependent Code"    ON )
option( VIAME_ENABLE_CUDNN          "Enable CUDNN-Dependent Code"   ON )
option( VIAME_ENABLE_FFMPEG         "Enable FFMPEG-Dependent Code"  ON )

###
# Add core user interface enable flags
##
option( VIAME_ENABLE_DIVE           "Enable DIVE GUI"               ON )
option( VIAME_ENABLE_VIVIA          "Enable VIVIA GUIs"             OFF )
option( VIAME_ENABLE_SEAL           "Enable SEAL GUI"               OFF )
option( VIAME_ENABLE_KEYPOINT       "Enable Keypoint GUI"           OFF )

mark_as_advanced( VIAME_ENABLE_KEYPOINT )

###
# Add default-enabled algorithmic plugin enable flags
##
option( VIAME_ENABLE_PYTHON         "Enable Python plugins"         ON )
option( VIAME_ENABLE_PYTORCH        "Enable PyTorch plugins"        ON )
option( VIAME_ENABLE_ONNX           "Enable ONNX runtime plugins"   ON )
option( VIAME_ENABLE_OPENCV         "Enable OpenCV plugins"         ON )
option( VIAME_ENABLE_DARKNET        "Enable Darknet (YOLO) plugin"  ON )
option( VIAME_ENABLE_SVM            "Enable SVM plugins"            ON )
option( VIAME_ENABLE_VXL            "Enable VXL plugins"            ON )

###
# Add secondary algorithm plugin enable flags (non-advanced)
##
option( VIAME_ENABLE_TENSORFLOW     "Enable TensorFlow plugins"     OFF )
option( VIAME_ENABLE_TENSORRT       "Enable TensorRT plugins"       OFF )
option( VIAME_ENABLE_MATLAB         "Enable Matlab plugins"         OFF )

###
# Add tertiary plugin enable flags (advanced)
##
option( VIAME_ENABLE_GDAL           "Enable GDAL image source"      OFF )
option( VIAME_ENABLE_SEAGIS         "Enable SEAGIS StereoLib"       OFF )
option( VIAME_ENABLE_COLMAP         "Enable COLMAP regisration"     OFF )

mark_as_advanced( VIAME_ENABLE_GDAL )
mark_as_advanced( VIAME_ENABLE_SEAGIS )
mark_as_advanced( VIAME_ENABLE_COLMAP )

###
# Add core utilities enable flags
##
option( VIAME_ENABLE_DOCS           "Enable Documentation"          OFF )
option( VIAME_ENABLE_POSTGRESQL     "Enable PostgreSQL plugins"     OFF )

if( WIN32 )
  option( VIAME_ENABLE_WIN32GUI     "Enable WIN32 GUI dependency"   ON )

  mark_as_advanced( VIAME_ENABLE_WIN32GUI )
endif()

###
# Flags relating to examples and model downloads
##
option( VIAME_INSTALL_EXAMPLES      "Install existing VIAME examples"     ON )
option( VIAME_DOWNLOAD_MODELS       "Download example detection models"   ON )

####
# This section generates misc VIAME_DOWNLOAD_MODEL-[NAME] advanced flags
##
if( VIAME_DOWNLOAD_MODELS )
  # Parse addon model pack options from CSV file
  # Options are declared here but downloads/installs happen in configs/add-ons
  ParseModelDownloadOptions( ${VIAME_CMAKE_DIR}/download_viame_addons.csv )

  # Auto-detect addon folders not in the CSV and declare options for them
  ModelDownloadOptionsFromFolders( "${CMAKE_SOURCE_DIR}/configs/add-ons" )

  # Standalone seed weights, not backed by an addon folder or model pack
  option( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2M
    "EfficientNetV2-M classifier training seed model" OFF )
  mark_as_advanced( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2M )
  option( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2L
    "EfficientNetV2-L classifier training seed model" OFF )
  mark_as_advanced( VIAME_DOWNLOAD_MODELS-EFFICIENTNETV2L )
else()
  # Force all flags to OFF in the event that the root flag is set
  DisableAllModelDownloads()
endif()

###
# Additional libraries built on pytorch and versioning
##
if( VIAME_ENABLE_PYTORCH )
  set( VIAME_PYTORCH_VERSION 2.12.1 CACHE STRING "PyTorch version to use" )
  # 2.7.1 is the last release with CUDA 11.8 wheels
  set_property( CACHE VIAME_PYTORCH_VERSION PROPERTY STRINGS "1.13.1" "2.7.1" "2.12.1" )
  mark_as_advanced( VIAME_PYTORCH_VERSION )

  set( PYTORCH_INTERNAL_VERSION 2.12.1 CACHE INTERNAL "Internal pytorch version" )
  set( PYTORCH_MIN_GCC          11.3  CACHE INTERNAL "Minimum GCC version for torch" )
  set( PYTORCH_MIN_PYTHON_WHL   3.10  CACHE INTERNAL "Minimum python for torch whl" )
  set( PYTORCH_MIN_PYTHON_BLD   3.10  CACHE INTERNAL "Minimum python for torch build" )
  set( PYTORCH_MIN_CUDA_BLD     11.0  CACHE INTERNAL "Minimum cuda for torch build" )
  set( PYTORCH_MIN_CUDNN_BLD    7.0   CACHE INTERNAL "Minimum cudnn for torch build" )

  option( VIAME_ENABLE_PYTORCH-VISION      "Enable TorchVision algorithms"  ON )
  option( VIAME_ENABLE_PYTORCH-MMDET       "Enable mmdet algorithms"        ON )
  option( VIAME_ENABLE_PYTORCH-NETHARN     "Enable netharn algorithms"      ON )
  option( VIAME_ENABLE_PYTORCH-MIT-YOLO    "Enable mit-yolo PyTorch code"   ON )
  option( VIAME_ENABLE_PYTORCH-HUGGINGFACE "Enable HuggingFace algorithm"   ON )
  option( VIAME_ENABLE_PYTORCH-RF-DETR     "Enable RF-DETR algorithms"      ON )
  option( VIAME_ENABLE_PYTORCH-LEARN       "Enable LEARN plugins"           OFF )
  option( VIAME_ENABLE_PYTORCH-VIDEO       "Enable video algorithms"        OFF )
  option( VIAME_ENABLE_PYTORCH-SIAMMASK    "Enable siammask algorithms"     OFF )
  option( VIAME_ENABLE_PYTORCH-DETECTRON2  "Enable detectron2 algorithms"   OFF )
  option( VIAME_ENABLE_PYTORCH-MDNET       "Enable mdnet algorithms"        OFF )
  option( VIAME_ENABLE_PYTORCH-SAM2        "Enable SAM2 algorithms"         OFF )
  option( VIAME_ENABLE_PYTORCH-SAM3        "Enable SAM3 algorithms"         OFF )
  option( VIAME_ENABLE_PYTORCH-STEREO      "Enable stereo algorithms"       OFF )
  option( VIAME_ENABLE_PYTORCH-ULTRALYTICS "Enable ultralytics algorithms"  OFF )
  option( VIAME_ENABLE_PYTORCH-SLEAP       "Enable SLEAP-NN algorithms"     OFF )
  option( VIAME_ENABLE_PYTORCH-LITDET      "Enable LitDet algorithms"       OFF )
  option( VIAME_ENABLE_PYTORCH-DINO3       "Enable DINOv3 algorithms"       OFF )
  option( VIAME_ENABLE_PYTORCH-LIGHTGLUE   "Enable LightGlue image matching" OFF )

  mark_as_advanced( VIAME_ENABLE_PYTORCH-VISION )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-MMDET )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-NETHARN )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-MIT-YOLO )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-HUGGINGFACE )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-LEARN )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-VIDEO )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-SIAMMASK )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-DETECTRON2 )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-MDNET )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-SAM2 )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-SAM3 )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-STEREO )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-ULTRALYTICS )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-RF-DETR )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-SLEAP )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-LITDET )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-DINO3 )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-LIGHTGLUE )

  # DEIMv2 is on whenever RF-DETR is, unless set by hand
  if( VIAME_ENABLE_PYTORCH-RF-DETR )
    set( _deimv2_enable_default ON )
  else()
    set( _deimv2_enable_default OFF )
  endif()
  option( VIAME_ENABLE_PYTORCH-DEIMV2
    "Enable DEIMv2 detector training" ${_deimv2_enable_default} )
  mark_as_advanced( VIAME_ENABLE_PYTORCH-DEIMV2 )
  if( DEFINED VIAME_DEIMV2_ENABLE_DEFAULT AND
      NOT "${VIAME_DEIMV2_ENABLE_DEFAULT}" STREQUAL "${_deimv2_enable_default}" )
    set( VIAME_ENABLE_PYTORCH-DEIMV2 ${_deimv2_enable_default} CACHE BOOL
      "Enable DEIMv2 detector training" FORCE )
  endif()
  set( VIAME_DEIMV2_ENABLE_DEFAULT ${_deimv2_enable_default} CACHE INTERNAL
    "Last default of VIAME_ENABLE_PYTORCH-DEIMV2" )

  option( VIAME_BUILD_PYTORCH_FROM_SOURCE      "Build PyTorch from source"     OFF )
  option( VIAME_BUILD_TORCHVISION_FROM_SOURCE  "Build TorchVision from source" ON )

  mark_as_advanced( VIAME_BUILD_PYTORCH_FROM_SOURCE )
  mark_as_advanced( VIAME_BUILD_TORCHVISION_FROM_SOURCE )

  if( NOT CMAKE_GENERATOR STREQUAL "Ninja" )
    option( VIAME_BUILD_LIMIT_NINJA    "Limit ninja use on sensitive projects" ON )
    mark_as_advanced( VIAME_BUILD_LIMIT_NINJA )
  endif()

  if( NOT VIAME_ENABLE_PYTORCH )
    set( VIAME_BUILD_PYTORCH_FROM_SOURCE OFF CACHE BOOL "Forced off" FORCE )
  endif()
  if( NOT VIAME_ENABLE_PYTORCH-VISION )
    set( VIAME_BUILD_TORCHVISION_FROM_SOURCE  OFF CACHE BOOL "Forced off" FORCE )
  endif()

  # The torchvision submodule matches PYTORCH_INTERNAL_VERSION. Against any
  # other torch wheel its sources do not compile (2.7.1 lacks the headers
  # torchvision 0.27 includes), so take the matching torchvision wheel. Only
  # for this configure: the cache keeps the choice for when versions agree.
  if( VIAME_BUILD_TORCHVISION_FROM_SOURCE AND NOT VIAME_BUILD_PYTORCH_FROM_SOURCE AND
      NOT VIAME_PYTORCH_VERSION VERSION_EQUAL PYTORCH_INTERNAL_VERSION )
    message( STATUS "TorchVision sources are for PyTorch ${PYTORCH_INTERNAL_VERSION}, "
      "not ${VIAME_PYTORCH_VERSION}; installing the matching TorchVision wheel" )
    set( VIAME_BUILD_TORCHVISION_FROM_SOURCE OFF )
  endif()
endif()

###
# Additional tensor-rt options
##
if( VIAME_ENABLE_TENSORRT )
  option( VIAME_TENSORRT_RUNTIME_ONLY "Install only the TensorRT runtime" ON )

  mark_as_advanced( VIAME_TENSORRT_RUNTIME_ONLY )
endif()

###
# Additional libraries built on tensorflow and versioning
##
if( VIAME_ENABLE_TENSORFLOW )
  set( VIAME_TENSORFLOW_VERSION 2.6.0 CACHE STRING "Tensorflow version to use" )
  set_property( CACHE VIAME_TENSORFLOW_VERSION PROPERTY STRINGS "1.14.0" "2.6.0" )
  mark_as_advanced( VIAME_TENSORFLOW_VERSION )

  option( VIAME_ENABLE_TENSORFLOW-MODELS "Enable TensorFlow models repo"   ON )
endif()

###
# Additional libraries built for ffmpeg
##
if( VIAME_ENABLE_FFMPEG )
  option( VIAME_ENABLE_FFMPEG-X264 "Enable libx264 codec in FFmpeg" ON )
  option( VIAME_ENABLE_FFMPEG-X265 "Enable libx265 codec in FFmpeg" ON )
  option( VIAME_ENABLE_FFMPEG-FFNV "Enable ffnv codec in FFmpeg"    OFF )

  mark_as_advanced( VIAME_ENABLE_FFMPEG-X264 )
  mark_as_advanced( VIAME_ENABLE_FFMPEG-X265 )
  mark_as_advanced( VIAME_ENABLE_FFMPEG-FFNV )
endif()

###
# Core build settings advanced flags
##

# Alternative build directories for specific components
set( VIAME_BUILD_FLETCH_DIR "${VIAME_BUILD_PREFIX}/src/fletch-build"
     CACHE STRING "VIAME superbuild FLETCH build location" )
mark_as_advanced( VIAME_BUILD_FLETCH_DIR )

set( VIAME_BUILD_KWIVER_DIR "${VIAME_BUILD_PREFIX}/src/kwiver-build"
     CACHE STRING "VIAME superbuild KWIVER build location" )
mark_as_advanced( VIAME_BUILD_KWIVER_DIR )

set( VIAME_BUILD_PLUGINS_DIR "${VIAME_BUILD_PREFIX}/src/viame-build"
     CACHE STRING "VIAME superbuild plugins build location" )
mark_as_advanced( VIAME_BUILD_PLUGINS_DIR )

# If VIAME_BUILD_FORCE_REBUILD is False, we will rely on CMake's default system
# for testing when projects need to be rebuilt, this can make builds be (slightly)
# faster. When True, we rely on each individual projects checking for if certain
# parts of it should be rebuilt, and cmake stamps are ignored.
option( VIAME_BUILD_FORCE_REBUILD "Enable force-building of all subpackages" OFF )
mark_as_advanced( VIAME_BUILD_FORCE_REBUILD )

# Control the number of parallel build threads for subprojects like PyTorch.
# Set this to limit the number of concurrent compilation jobs (e.g., 4 or 8).
set( VIAME_BUILD_MAX_THREADS "" CACHE STRING "Parallel threads for subprojects (empty = auto)" )
mark_as_advanced( VIAME_BUILD_MAX_THREADS )

# Disable pip cache to save disk space during builds (useful for CI environments)
option( VIAME_BUILD_NO_CACHE_DIR "Disable pip cache to save disk space" OFF )
mark_as_advanced( VIAME_BUILD_NO_CACHE_DIR )

###
# Other advanced hidden flags used for disabling core features
#
# These are meant for use by advanced users when you only want to use VIAME
# to build one of the above packages by itself, not VIAME core.
##
option( VIAME_ENABLE_KWIVER         "Enable KWIVER pipelining"      ON )
option( VIAME_ENABLE_VIAME_PLUGINS  "Enable VIAME plugins"          ON )

mark_as_advanced( VIAME_ENABLE_KWIVER )
mark_as_advanced( VIAME_ENABLE_VIAME_PLUGINS )

# A continuation build allows building of new plugins using an existing
# VIAME build in another folder or build tree, for the purpose of making
# chained windows MSI installers
option( VIAME_BUILD_PACKAGING_CONT  "Enable continuation build"     OFF )
mark_as_advanced( VIAME_BUILD_PACKAGING_CONT )

if( VIAME_BUILD_PACKAGING_CONT )
  set( VIAME_PRIOR_BUILD "" CACHE PATH "Location of prior VIAME build" )
  mark_as_advanced( VIAME_PRIOR_BUILD )
endif()

###
# Add macro-level package build options
##
option( VIAME_BUILD_DEPENDENCIES "Build all required dependencies in a super-build" ON )
mark_as_advanced( VIAME_BUILD_DEPENDENCIES )

option( VIAME_FIXUP_BUNDLE       "Run fixup bundle on top of generated binaries"    OFF )
mark_as_advanced( VIAME_FIXUP_BUNDLE )

option( VIAME_CREATE_INSTALLER   "Build a msi prototype installer using wix"        OFF )
mark_as_advanced( VIAME_CREATE_INSTALLER )

option( VIAME_VERSION_RELEASE    "Install release scripts instead of development"   OFF )
mark_as_advanced( VIAME_VERSION_RELEASE )

if( VIAME_CREATE_INSTALLER )
  set( VIAME_FIXUP_BUNDLE ON CACHE BOOL "Flag forced due to create_package enable"  FORCE )
endif()

if( VIAME_FIXUP_BUNDLE )
  set( VIAME_VERSION_RELEASE ON CACHE BOOL "Flag forced due to fixup_bundle enable" FORCE )
endif()

###
# Add extra options
##
option( VIAME_BUILD_CORE_IMAGE_LIBS "Build core image libraries such as libpng"     ON )
mark_as_advanced( VIAME_BUILD_CORE_IMAGE_LIBS )

option( VIAME_ENABLE_TESTS "Build VIAME tests"                                      OFF )
mark_as_advanced( VIAME_ENABLE_TESTS )

option( VIAME_BUILD_CHECKS   "Enable version checks on gcc and python"              ON )
mark_as_advanced( VIAME_BUILD_CHECKS )

###
# Add logic and error checking relating to enable flags
##
if( VIAME_ENABLE_DARKNET )
  set( VIAME_ENABLE_OPENCV  ON CACHE BOOL "OpenCV required for other projects"  FORCE )
endif()

if( VIAME_ENABLE_VIVIA )
  set( VIAME_ENABLE_VXL     ON CACHE BOOL "VXL required for other projects"     FORCE )
endif()

if( VIAME_ENABLE_PYTORCH OR VIAME_ENABLE_TENSORFLOW OR VIAME_ENABLE_SEAL )
  set( VIAME_ENABLE_PYTHON  ON CACHE BOOL "Python required for other projects"  FORCE )
endif()

if( VIAME_ENABLE_PYTORCH-LEARN )
  set( VIAME_ENABLE_PYTORCH-DETECTRON2  ON CACHE BOOL "Detectron2 required for project" FORCE )
  set( VIAME_ENABLE_PYTORCH-VIDEO      ON CACHE BOOL "Torch Video required for project" FORCE )
endif()

if( VIAME_ENABLE_PYTORCH-VIDEO )
  set( VIAME_ENABLE_FFMPEG  ON CACHE BOOL "FFMpeg required for project" FORCE )
endif()

if( VIAME_ENABLE_MATLAB )
  find_package( Matlab REQUIRED COMPONENTS ENG_LIBRARY MX_LIBRARY )
endif()

if( VIAME_ENABLE_DOCS )
  find_package( Doxygen REQUIRED )
endif()

if( VIAME_ENABLE_VIAME_PLUGINS AND NOT VIAME_ENABLE_KWIVER )
  message( FATAL_ERROR "Building core VIAME plugins require KWIVER" )
endif()

if( VIAME_ENABLE_PYTORCH-LEARN AND NOT VIAME_ENABLE_CUDA )
  message( FATAL_ERROR "CUDA required for LEARN project currently" )
endif()

if( VIAME_ENABLE_KEYPOINT AND NOT VIAME_ENABLE_PYTHON )
  message( FATAL_ERROR "KEYPOINTGUI requires Python" )
endif()

if( WIN32 AND VIAME_BUILD_DEPENDENCIES AND VIAME_ENABLE_KWIVER AND VIAME_BUILD_CHECKS )
  string( LENGTH "${VIAME_BUILD_KWIVER_DIR}" KWIVER_BUILD_DIR_LENGTH )
  string( LENGTH "${VIAME_BUILD_PLUGINS_DIR}" PLUGINS_BUILD_DIR_LENGTH )

  if( KWIVER_BUILD_DIR_LENGTH GREATER 12 OR PLUGINS_BUILD_DIR_LENGTH GREATER 12 )
    message( FATAL_ERROR "VIAME_BUILD_KWIVER_DIR and VIAME_BUILD_PLUGINS_DIR \
      must be set to a short path (e.g. C:\\tmp\\kv1 and C:\\tmp\\vm1) on \
      Windows due to a current issue with nesting KWIVER exceeding the 260 \
      character default filepath size. Alternatively disable VIAME_BUILD_CHECKS \
      to ignore this message if you either increased the windows default path \
      length, or think your build path is short enough." )
  endif()
endif()

# Check for compilers with only partial C++17 support
if( CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
    CMAKE_CXX_COMPILER_VERSION VERSION_LESS "9.0" )
  link_libraries( stdc++fs )
endif()

# Check CUDA related paths
if( VIAME_ENABLE_CUDA )
  find_package( CUDA QUIET REQUIRED )

  # Resolve symlinks in CUDA_NVCC_EXECUTABLE to avoid CMake 3.31+ detection issues
  # When nvcc is invoked via a symlink (e.g., /usr/bin/nvcc -> /usr/local/cuda/bin/nvcc),
  # it reports incorrect paths that break CMake's CUDA toolkit detection
  if( CUDA_NVCC_EXECUTABLE AND IS_SYMLINK "${CUDA_NVCC_EXECUTABLE}" )
    get_filename_component( CUDA_NVCC_EXECUTABLE "${CUDA_NVCC_EXECUTABLE}" REALPATH )
    set( CUDA_NVCC_EXECUTABLE "${CUDA_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA nvcc executable" FORCE )
  endif()

  if( CUDA_VERSION_MAJOR GREATER_EQUAL 10 AND NOT CUDA_cublas_device_LIBRARY )
    set( CUDA_cublas_device_LIBRARY CACHE INTERNAL "${CUDA_cublas_LIBRARY}" )
  endif()

  if( NOT CUDA_VERSION_PATCH )
    if( CUDA_NVCC_EXECUTABLE AND
        CUDA_NVCC_EXECUTABLE STREQUAL CMAKE_CUDA_COMPILER AND
        CMAKE_CUDA_COMPILER_VERSION MATCHES [=[([0-9]+)\.([0-9]+)\.([0-9]+)]=] )
      set( CUDA_VERSION_PATCH "${CMAKE_MATCH_3}" )
    elseif( CUDA_NVCC_EXECUTABLE )
      execute_process( COMMAND ${CUDA_NVCC_EXECUTABLE} "--version" OUTPUT_VARIABLE NOUT )
      if( NOUT MATCHES [=[ V([0-9]+)\.([0-9]+)\.([0-9]+)]=] )
        set( CUDA_VERSION_PATCH "${CMAKE_MATCH_3}" )
      endif()
    endif()
  endif()

  if( CUDA_VERSION_MAJOR VERSION_LESS "10" )
    message( FATAL_ERROR "VIAME does not support CUDA versions under v10.0" )
  endif()

  if( CUDA_VERSION VERSION_EQUAL "10.1" AND CUDA_VERSION_PATCH EQUAL "168" )
    message( FATAL_ERROR "CUDA 10.1.168 has bugs, upgrade to 10.1.264 or above" )
  endif()

  # Toolset for CUDA sub-builds using a Visual Studio generator. They need the
  # toolkit's build customizations (cuda=), or enable_language( CUDA ) fails
  # with "No CUDA toolset found", and must keep any toolset fields given to
  # the superbuild (e.g. version=14.50) since their -D override replaces -T
  if( WIN32 AND CMAKE_GENERATOR MATCHES "^Visual Studio" )
    if( CMAKE_GENERATOR_TOOLSET MATCHES "cuda=" )
      set( VIAME_CUDA_GENERATOR_TOOLSET "${CMAKE_GENERATOR_TOOLSET}" )
    elseif( CMAKE_GENERATOR_TOOLSET )
      set( VIAME_CUDA_GENERATOR_TOOLSET
        "${CMAKE_GENERATOR_TOOLSET},cuda=${CUDA_TOOLKIT_ROOT_DIR}" )
    else()
      set( VIAME_CUDA_GENERATOR_TOOLSET "cuda=${CUDA_TOOLKIT_ROOT_DIR}" )
    endif()
  endif()

  option( VIAME_FORCE_CUDA_CSTD98 "Build all cuda code with C++ standard 98" FALSE )
  mark_as_advanced( VIAME_FORCE_CUDA_CSTD98 )

  # CUDA 13.0 removed support for Maxwell, Pascal, and Volta archs
  if( CUDA_VERSION VERSION_LESS "13.0" )
    set( DEF_CUDA_ARCHS "6.0 6.1 7.0 7.5" )
  else()
    set( DEF_CUDA_ARCHS "7.5" )
  endif()

  if( CUDA_VERSION VERSION_LESS "12.0" )
    set( DEF_CUDA_ARCHS "3.5 ${DEF_CUDA_ARCHS}" )
  endif()
  if( CUDA_VERSION VERSION_GREATER "10.5" )
    set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 8.0" )
    if( CUDA_VERSION VERSION_LESS "11.1" )
      set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 8.0+PTX" )
    endif()
  endif()
  if( CUDA_VERSION VERSION_GREATER "11.0" )
    set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 8.6" )
    if( CUDA_VERSION VERSION_LESS "12.1" )
      set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 8.6+PTX" )
    endif()
  endif()
  if( CUDA_VERSION VERSION_GREATER "11.7" )
    set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 8.9 9.0" )
  endif()
  if( CUDA_VERSION VERSION_GREATER "12.7" )
    set( DEF_CUDA_ARCHS "${DEF_CUDA_ARCHS} 10.0 12.0" )
  endif()

  set( CUDA_ARCHITECTURES "${DEF_CUDA_ARCHS}" CACHE STRING "CUDA Architectures" )
  mark_as_advanced( CUDA_ARCHITECTURES )

  # CUDA 12.x does not officially support VS versions after 2022, pass flag
  # to nvcc to allow compilation with newer host compilers (e.g. VS 2025)
  if( WIN32 )
    set( CMAKE_CUDA_FLAGS "--allow-unsupported-compiler ${CMAKE_CUDA_FLAGS}"
      CACHE STRING "CUDA compilation flags" FORCE )
  endif()

  if( WIN32 )
    set( VIAME_EXECUTABLES_PATH
      ${VIAME_BUILD_INSTALL_PREFIX}/bin;${CUDA_TOOLKIT_ROOT_DIR}/bin;$ENV{PATH}
      CACHE INTERNAL "All compiled and system-related runnable executables" )
  else()
    set( VIAME_EXECUTABLES_PATH
      ${VIAME_BUILD_INSTALL_PREFIX}/bin:${CUDA_TOOLKIT_ROOT_DIR}/bin:$ENV{PATH}
      CACHE INTERNAL "All compiled and system-related runnable executables" )
  endif()

  if( VIAME_BUILD_CHECKS AND CMAKE_COMPILER_IS_GNUCC AND
      CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14.0 )
    message( FATAL_ERROR "GCC 14.0+ support is experimental and may not work. "
      "To disable this warning, set VIAME_BUILD_CHECKS to FALSE." )
  endif()

  if( CMAKE_COMPILER_IS_GNUCC AND
      CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 12.0 AND
      CUDA_VERSION VERSION_LESS "11.6" )
    message( FATAL_ERROR "If using GCC 12.0 or greater, enable CUDA 11.7 or "
      "greater, alongside pytorch 1.12 or greater unless you know enough to "
      "hack around this requirement and disable this error." )
  endif()
else()
  set( VIAME_FORCE_CUDA_CSTD98 CACHE INTERNAL FALSE )
  set( CUDA_ARCHITECTURES "" CACHE INTERNAL "CUDA Architectures" )

  if( WIN32 )
    set( VIAME_EXECUTABLES_PATH
      ${VIAME_BUILD_INSTALL_PREFIX}/bin;$ENV{PATH}
      CACHE INTERNAL "All compiled and system-related runnable executables" )
  else()
    set( VIAME_EXECUTABLES_PATH
      ${VIAME_BUILD_INSTALL_PREFIX}/bin:$ENV{PATH}
      CACHE INTERNAL "All compiled and system-related runnable executables" )
  endif()
endif()

if( VIAME_ENABLE_CUDNN AND NOT VIAME_ENABLE_CUDA )
  message( FATAL_ERROR "Cannot enable CUDNN without CUDA, disable VIAME_ENABLE_CUDNN" )
endif()

if( VIAME_ENABLE_CUDNN )
  set( CUDNN_ROOT_DIR "" CACHE PATH "CUDNN root folder, leave as blank to auto-detect." )

  if( WIN32 )
    set( DEFAULT_SYS_CUDNN_DIR "C:/Program Files/NVIDIA/CUDNN/v9.10" )
  else()
    set( DEFAULT_SYS_CUDNN_DIR /usr )
  endif()

  # The active CUDA toolkit (CUDA_TOOLKIT_ROOT_DIR) may not be the one shipping
  # cudnn (e.g. /usr/local/cuda -> cuda-12.9 with no cudnn, while cudnn lives in
  # cuda-12.6). Glob the sibling versioned CUDA install dirs so cudnn is still
  # auto-detected in that case.
  set( CUDNN_VERSIONED_HINTS )
  if( NOT WIN32 )
    get_filename_component( CUDA_PARENT_DIR "${CUDA_TOOLKIT_ROOT_DIR}" DIRECTORY )
    file( GLOB CUDNN_VERSIONED_HINTS
      "${CUDA_PARENT_DIR}/cuda-*/targets/x86_64-linux"
      "${CUDA_PARENT_DIR}/cuda-*/targets/aarch64-linux" )
  endif()

  # NAMES_PER_DIR: the hints are in order of preference, so a directory must
  # win over a name. Without it CMake tries each name in every directory
  # first, and a CUDNN_ROOT_DIR holding only `libcudnn.so.9` -- the
  # nvidia-cudnn-cu13 pip package has no unversioned link -- lost to any
  # sibling toolkit's `libcudnn.so` the glob above found, so a CUDA 13 build
  # linked a CUDA 12.4 cuDNN while saying it used the one named.
  find_library( CUDNN_LIBRARY REQUIRED
    NAMES cudnn cudnn64 libcudnn.so libcudnn.so.9 libcudnn.so.8
    NAMES_PER_DIR
    HINTS ${CUDNN_ROOT_DIR}
          ${CUDNN_ROOT_DIR}/..
          ${CUDNN_ROOT_DIR}/lib/x64
          ${CUDA_TOOLKIT_ROOT_DIR}
          ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64
          ${CUDA_TOOLKIT_ROOT_DIR}/targets/x86_64-linux
          ${CUDA_TOOLKIT_ROOT_DIR}/targets/aarch64-linux
          ${CUDNN_VERSIONED_HINTS}
          ${DEFAULT_SYS_CUDNN_DIR}
          ${DEFAULT_SYS_CUDNN_DIR}/lib/x86_64-linux-gnu
    PATH_SUFFIXES lib lib64 )

  get_filename_component( CUDNN_LIBRARY "${CUDNN_LIBRARY}" REALPATH )

  if( NOT CUDNN_LIBRARY )
    message( FATAL_ERROR "Unable to locate CUDNN library" )
  endif()

  # Different subprojects use each variable
  set( CUDNN_LIBRARIES "${CUDNN_LIBRARY}" CACHE INTERNAL "" FORCE )

  # Check version of CUDNN
  get_filename_component( CUDNN_ROOT_DIR_TMP "${CUDNN_LIBRARY}" DIRECTORY )
  get_filename_component( CUDNN_ROOT_DIR_TMP "${CUDNN_ROOT_DIR_TMP}" DIRECTORY )

  set( CUDNN_ROOT_DIR "${CUDNN_ROOT_DIR_TMP}" CACHE INTERNAL "CUDNN root folder" FORCE )
  set( CUDNN_INCLUDE_FILE "${CUDNN_ROOT_DIR}/include/cudnn.h" CACHE INTERNAL "" FORCE )

  if( CUDNN_ROOT_DIR STREQUAL "/" )
    set( CUDNN_INCLUDE_FILE "/include/cudnn.h" CACHE INTERNAL "" FORCE )
  endif()

  if( NOT EXISTS ${CUDNN_INCLUDE_FILE} )
    get_filename_component( CUDNN_ROOT_DIR_TMP "${CUDNN_ROOT_DIR_TMP}" DIRECTORY )

    set( CUDNN_ROOT_DIR "${CUDNN_ROOT_DIR_TMP}" CACHE INTERNAL "CUDNN root folder" FORCE )
    set( CUDNN_INCLUDE_FILE "${CUDNN_ROOT_DIR}/include/cudnn.h" CACHE INTERNAL "" FORCE )
  endif()

  if( NOT EXISTS ${CUDNN_INCLUDE_FILE} )
    set( CUDNN_INCLUDE_FILE "${CUDNN_ROOT_DIR}/include/x86_64-linux-gnu/cudnn.h" CACHE INTERNAL "" FORCE )
  endif()

  if( NOT EXISTS ${CUDNN_INCLUDE_FILE} )
    message( FATAL_ERROR "Unable to locate cudnn.h include header" )
  endif()

  get_filename_component( CUDNN_INCLUDE_DIR "${CUDNN_INCLUDE_FILE}" DIRECTORY )

  if( EXISTS "${CUDNN_INCLUDE_DIR}/cudnn_version.h" )
    set( CUDNN_VERSION_FILE "${CUDNN_INCLUDE_DIR}/cudnn_version.h" )
  else()
    set( CUDNN_VERSION_FILE "${CUDNN_INCLUDE_FILE}" )
  endif()

  if( EXISTS "${CUDNN_VERSION_FILE}" )
    file( READ "${CUDNN_VERSION_FILE}" TMP_CUDNN_VERSION_FILE_CONTENTS )

    string( REGEX MATCH "define CUDNN_MAJOR * +([0-9]+)"
            CUDNN_VERSION_MAJOR "${TMP_CUDNN_VERSION_FILE_CONTENTS}" )
    string( REGEX REPLACE "define CUDNN_MAJOR * +([0-9]+)" "\\1"
            CUDNN_VERSION_MAJOR "${CUDNN_VERSION_MAJOR}" )
  endif()
endif()

if( VIAME_ENABLE_PYTHON )
  if( NOT WIN32 )
    option( VIAME_PYTHON_SYMLINK "Symlink python files instead of copying." OFF )
    mark_as_advanced( VIAME_PYTHON_SYMLINK )
  endif()
  set( KWIVER_SYMLINK_PYTHON ${VIAME_PYTHON_SYMLINK} ) # Required for KWIVER scripts

  # Should we build a version of python within VIAME itself
  option( VIAME_BUILD_PYTHON_FROM_SOURCE "Build the actual CPython interpreter" OFF )
  mark_as_advanced( VIAME_BUILD_PYTHON_FROM_SOURCE )

  if( VIAME_BUILD_PYTHON_FROM_SOURCE )
    set( VIAME_PYTHON_VERSION 3.12.12
         CACHE STRING "Select the version of Python to build." )
    set_property( CACHE VIAME_PYTHON_VERSION
                  PROPERTY STRINGS "3.10.4" "3.12.12" "3.14.2" "3.14.2t" )
    mark_as_advanced( VIAME_PYTHON_VERSION )

    include( setup_internal_python )
  else()
    find_package( Python COMPONENTS Interpreter Development REQUIRED )
  endif()

  if( VIAME_ENABLE_PYTORCH-SLEAP )
    if( Python_VERSION VERSION_LESS "3.10" OR NOT Python_VERSION VERSION_LESS "3.14" )
      message( FATAL_ERROR "SLEAP-NN v0.3.3 requires Python 3.10 through 3.13" )
    endif()
    if( NOT VIAME_ENABLE_PYTORCH-VISION OR NOT VIAME_ENABLE_OPENCV )
      message( FATAL_ERROR "SLEAP-NN requires VIAME_ENABLE_PYTORCH-VISION and VIAME_ENABLE_OPENCV" )
    endif()
  endif()

  # Backwards compatibility for sub-projects which use "PYTHON_" cmake
  # variables and the old find_package( PythonInterp ) commands instead
  # of the newer find Python. Copies all Python_* to PYTHON_* vars.
  CopyVarsToAllCaps( "Python" )

  if( VIAME_ENABLE_PYTHON-NETHARN AND NOT VIAME_ENABLE_PYTHON-MMDET )
    message( FATAL_ERROR "Netharn currently also requires mmdet enabled" )
  endif()

  set( VIAME_PYTHON_STRING "python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}"
    CACHE INTERNAL "Version ID used in python install paths" )

  set( PYBASE ${VIAME_BUILD_INSTALL_PREFIX}/lib/${VIAME_PYTHON_STRING} )
  set( VIAME_PYTHON_INSTALL ${PYBASE} CACHE INTERNAL "VIAME Python install path" )
  set( VIAME_PYTHON_PACKAGES ${PYBASE}/site-packages CACHE INTERNAL "Internal site-packages" )
  set( VIAME_PYTHON_USERBASE "${VIAME_INSTALL_PREFIX}" )

  # Add PYTHON_PATH variables internal to the VIAME build tree, e.g. things installed
  # just for VIAME not in an external Python environment or install
  set( PYTHON_PATH_DESC "Pythonpath for all files installed as a part of VIAME" )
  if( WIN32 )
    string( REPLACE "/" "\\" VIAME_PYTHON_USERBASE "${VIAME_PYTHON_USERBASE}" )
    set( VIAME_PYTHON_PATH
      ${PYBASE};${PYBASE}/site-packages;${PYBASE}/dist-packages
      CACHE INTERNAL ${PYTHON_PATH_DESC} )
    if( NOT VIAME_BUILD_PYTHON_FROM_SOURCE )
      # If using system python on windows, add all possible path locations for
      # python packages in the system install just so they can be used in addition
      # to the ones within the VIAME install tree
      if( EXISTS "${PYTHON_STDLIB}" AND EXISTS "${PYTHON_SITELIB}" )
        set( VIAME_PYTHON_PATH
          ${VIAME_PYTHON_PATH};${PYTHON_STDLIB};${PYTHON_SITELIB}
          CACHE INTERNAL ${PYTHON_PATH_DESC} )
       endif()
      if( EXISTS "${PYTHON_RUNTIME_LIBRARY_DIRS}/DLLs" )
        set( VIAME_PYTHON_PATH
          ${VIAME_PYTHON_PATH};${PYTHON_RUNTIME_LIBRARY_DIRS}/DLLs
          CACHE INTERNAL ${PYTHON_PATH_DESC} )
      endif()
    endif()
  else()
    set( VIAME_PYTHON_PATH
      ${PYBASE}:${PYBASE}/site-packages:${PYBASE}/dist-packages
      CACHE INTERNAL ${PYTHON_PATH_DESC} )
  endif()

  # Configure PYTHON_DEP_ENV_VARS, this is used to set the environment used for
  # either building or installing python dependencies
  set( PYTHON_DEP_ENV_VARS )

  if( WIN32 )
    set( ADJ_INCLUDE_PATH "${VIAME_INSTALL_PREFIX}/include;$ENV{INCLUDE}" )
    set( ADJ_LIBRARY_PATH "${VIAME_INSTALL_PREFIX}/lib;${VIAME_INSTALL_PREFIX}/bin;$ENV{LIB}" )

    if( VIAME_BUILD_PYTHON_FROM_SOURCE )
      set( ENV{PYTHONPATH} "${VIAME_PYTHON_PATH};$ENV{PYTHONPATH}" )
      list( APPEND PYTHON_DEP_ENV_VARS "PYTHONHOME=${VIAME_PYTHON_USERBASE}" )
    else()
      if( EXISTS "${PYTHON_INCLUDE_DIRS}" )
        set( ADJ_INCLUDE_PATH "${ADJ_INCLUDE_PATH};${PYTHON_INCLUDE_DIRS}" )
      endif()
      if( EXISTS "${PYTHON_LIBRARY_DIRS}" )
        set( ADJ_LIBRARY_PATH "${ADJ_LIBRARY_PATH};${PYTHON_LIBRARY_DIRS}" )
      endif()
    endif()

    # Use <PS> as path separator instead of ---- to avoid conflict with LIST_SEPARATOR
    # <PS> will be converted back to ; (Windows) or : (Unix) by build scripts
    string( REPLACE ";" "<PS>" VIAME_PYTHON_PATH "${VIAME_PYTHON_PATH}" )
    string( REPLACE ";" "<PS>" VIAME_EXECUTABLES_PATH "${VIAME_EXECUTABLES_PATH}" )
    string( REPLACE ";" "<PS>" ADJ_INCLUDE_PATH "${ADJ_INCLUDE_PATH}" )
    string( REPLACE ";" "<PS>" ADJ_LIBRARY_PATH "${ADJ_LIBRARY_PATH}" )

    list( APPEND PYTHON_DEP_ENV_VARS "INCLUDE=${ADJ_INCLUDE_PATH}" )
    list( APPEND PYTHON_DEP_ENV_VARS "LIB=${ADJ_LIBRARY_PATH}" )
    list( APPEND PYTHON_DEP_ENV_VARS "PYTHONIOENCODING=UTF-8" )
  else()
    set( ADJ_LD_LIB_PATH "${VIAME_INSTALL_PREFIX}/lib:$ENV{LD_LIBRARY_PATH}" )

    list( APPEND PYTHON_DEP_ENV_VARS "PATH=${VIAME_EXECUTABLES_PATH}" )
    list( APPEND PYTHON_DEP_ENV_VARS "CPPFLAGS=-I${VIAME_INSTALL_PREFIX}/include" )
    list( APPEND PYTHON_DEP_ENV_VARS "LDFLAGS=-L${VIAME_INSTALL_PREFIX}/lib" )
    list( APPEND PYTHON_DEP_ENV_VARS "CC=${CMAKE_C_COMPILER}" )
    list( APPEND PYTHON_DEP_ENV_VARS "CXX=${CMAKE_CXX_COMPILER}" )
    list( APPEND PYTHON_DEP_ENV_VARS "LD_LIBRARY_PATH=${ADJ_LD_LIB_PATH}" )
  endif()

  list( APPEND PYTHON_DEP_ENV_VARS "PYTHONPATH=${VIAME_PYTHON_PATH}" )
  list( APPEND PYTHON_DEP_ENV_VARS "PYTHONUSERBASE=${VIAME_PYTHON_USERBASE}" )
  list( APPEND PYTHON_DEP_ENV_VARS "PKG_CONFIG_PATH=${VIAME_INSTALL_PREFIX}/lib/pkgconfig" )

  # CMake 4.0+ removed compatibility with cmake_minimum_required( VERSION < 3.5 ).
  # PyTorch (and other python deps) bundle ancient third-party projects (NNPACK,
  # psimd, FP16, protobuf, etc.) that still declare such low minimums and would
  # otherwise abort configuration. This env var is honored by every (including
  # nested) cmake invocation and raises the policy floor to 3.5 for them.
  list( APPEND PYTHON_DEP_ENV_VARS "CMAKE_POLICY_VERSION_MINIMUM=3.5" )

  # PEP 668: distributions from Ubuntu 24.04 / Debian 12 onwards drop an
  # EXTERNALLY-MANAGED marker beside their system interpreter, which makes pip
  # refuse every install that is not into a venv, --target or --prefix. All of
  # the superbuild's python dependencies go in through "pip install --user"
  # with PYTHONUSERBASE pointed at VIAME's own install tree, so they are
  # refused outright and the build dies as soon as the first python dep runs.
  # Nothing lands in the distro's site-packages, so opt out of the marker.
  # Only set when the marker is actually present: the flag arrived in pip
  # 23.0.1, well after the older interpreters (22.04, Rocky) VIAME also builds
  # against, and an internally built python is never externally managed.
  if( NOT VIAME_BUILD_PYTHON_FROM_SOURCE )
    execute_process(
      COMMAND ${Python_EXECUTABLE} -c
        "import os, sysconfig; print( os.path.exists( os.path.join( sysconfig.get_path( 'stdlib' ), 'EXTERNALLY-MANAGED' ) ) )"
      OUTPUT_VARIABLE VIAME_PYTHON_EXTERNALLY_MANAGED
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET )

    if( VIAME_PYTHON_EXTERNALLY_MANAGED STREQUAL "True" )
      message( STATUS "System python is PEP 668 externally managed, enabling "
        "PIP_BREAK_SYSTEM_PACKAGES for VIAME python dependency installs" )
      list( APPEND PYTHON_DEP_ENV_VARS "PIP_BREAK_SYSTEM_PACKAGES=1" )
    endif()
  endif()

  if( VIAME_BUILD_MAX_THREADS )
    list( APPEND PYTHON_DEP_ENV_VARS "MAX_JOBS=${VIAME_BUILD_MAX_THREADS}" )
  endif()
endif()

if( WIN32 AND VIAME_ENABLE_PYTHON AND CMAKE_CONFIGURATION_TYPES EQUAL "Debug" )
  message( FATAL_ERROR "Cannot build in Debug on Windows with Python enabled, \
    build in RelWithDebInfo or Release until fixed." )
endif()

# VXL enabled triggers yasm to be built, requiring at least some python
if( VIAME_ENABLE_VXL AND NOT VIAME_BUILD_PYTHON_FROM_SOURCE )
  if( NOT Python_FOUND AND NOT VIAME_BUILD_PYTHON_FROM_SOURCE )
    message( FATAL_ERROR "If VXL is enabled, there must be some python install \
      located on the system to build, even if VIAME_ENABLE_PYTHON is turned off \
      for all other packages. A python binary could not be found. Please install \
      at least python." )
  endif()
endif()

if( VIAME_ENABLE_PYTORCH )
  if( VIAME_BUILD_PYTORCH_FROM_SOURCE )
    if( NOT VIAME_PYTORCH_VERSION VERSION_EQUAL "${PYTORCH_INTERNAL_VERSION}" )
      message( FATAL_ERROR "Only PyTorch ${PYTORCH_INTERNAL_VERSION} support with "
        "VIAME_BUILD_PYTORCH_FROM_SOURCE flag set. Either change VIAME_PYTORCH_VERSION "
        "to ${PYTORCH_INTERNAL_VERSION} or disable the flag VIAME_BUILD_PYTORCH_FROM_SOURCE." )
    elseif( CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
            CMAKE_CXX_COMPILER_VERSION VERSION_LESS "${PYTORCH_MIN_GCC}" )
      message( FATAL_ERROR "VIAME_BUILD_PYTORCH_FROM_SOURCE  requires at least GCC "
        "${PYTORCH_MIN_GCC} to compile." )
    elseif( Python_VERSION VERSION_LESS "${PYTORCH_MIN_PYTHON_BLD}" )
      message( FATAL_ERROR "Building PyTorch, with VIAME_BUILD_PYTORCH_FROM_SOURCE set to ON, "
        " requires at least python ${PYTORCH_MIN_PYTHON_BLD}." )
    endif()
  elseif( VIAME_PYTORCH_VERSION VERSION_EQUAL "${PYTORCH_INTERNAL_VERSION}" )
    if( Python_VERSION VERSION_LESS "${PYTORCH_MIN_PYTHON_WHL}" )
      message( FATAL_ERROR "PyTorch installations from pip, with internal building "
        "turned off and PyTorch ${VIAME_PYTORCH_VERSION}, requires at least python "
        "${PYTORCH_MIN_PYTHON_WHL}." )
    endif()
  endif()
  if( VIAME_ENABLE_CUDA )
    # PyTorch publishes each release for a few CUDA versions only, and a wheel
    # runs on any newer toolkit of the same major version. Use the newest
    # index at or below the local CUDA: e.g. CUDA 13.5 takes cu132, as there
    # is no cu135 index. Indexes per release (download.pytorch.org), oldest first.
    set( VIAME_TORCH_CUDA_INDEX "" CACHE INTERNAL "PyTorch wheel index for this CUDA" )

    if( NOT VIAME_BUILD_PYTORCH_FROM_SOURCE )
      if( VIAME_PYTORCH_VERSION VERSION_EQUAL "2.12.1" )
        set( _torch_cuda_indexes 12.6 12.9 13.0 13.2 )
      elseif( VIAME_PYTORCH_VERSION VERSION_EQUAL "2.7.1" )
        set( _torch_cuda_indexes 11.8 12.6 12.8 )
      elseif( VIAME_PYTORCH_VERSION VERSION_EQUAL "1.13.1" )
        set( _torch_cuda_indexes 11.6 11.7 )
      else()
        set( _torch_cuda_indexes "${CUDA_VERSION_MAJOR}.${CUDA_VERSION_MINOR}" )
      endif()

      set( _torch_cuda_index "" )
      foreach( _index IN LISTS _torch_cuda_indexes )
        string( REPLACE "." ";" _index_parts "${_index}" )
        list( GET _index_parts 0 _index_major )
        if( _index_major EQUAL CUDA_VERSION_MAJOR AND
            NOT _index VERSION_GREATER "${CUDA_VERSION_MAJOR}.${CUDA_VERSION_MINOR}" )
          string( REPLACE "." "" _torch_cuda_index "cu${_index}" )
        endif()
      endforeach()

      if( NOT _torch_cuda_index )
        string( REPLACE ";" ", " _torch_cuda_indexes "${_torch_cuda_indexes}" )
        message( FATAL_ERROR "PyTorch ${VIAME_PYTORCH_VERSION} wheels need CUDA "
          "${_torch_cuda_indexes} or a newer release of the same major version, not "
          "${CUDA_VERSION_MAJOR}.${CUDA_VERSION_MINOR}. Either modify "
          "VIAME_PYTORCH_VERSION, modify CUDA version, or enable internal pytorch build." )
      endif()

      set( VIAME_TORCH_CUDA_INDEX "${_torch_cuda_index}" CACHE INTERNAL
        "PyTorch wheel index for this CUDA" )
      message( STATUS "Using PyTorch ${VIAME_PYTORCH_VERSION} ${_torch_cuda_index} "
        "wheels with CUDA ${CUDA_VERSION_MAJOR}.${CUDA_VERSION_MINOR}" )
    endif()

    if( CUDA_VERSION VERSION_LESS "${PYTORCH_MIN_CUDA_BLD}" AND
            ( VIAME_BUILD_PYTORCH_FROM_SOURCE OR VIAME_BUILD_TORCHVISION_FROM_SOURCE ) )
      message( FATAL_ERROR "A CUDA version >= ${PYTORCH_MIN_CUDA_BLD} is required for "
        "an internal build of PyTorch. Either disable VIAME_BUILD_PYTORCH_FROM_SOURCE or "
        "upgrade CUDA." )
    elseif( VIAME_BUILD_PYTORCH_FROM_SOURCE AND
            VIAME_ENABLE_CUDNN AND
            CUDNN_VERSION_MAJOR VERSION_LESS "${PYTORCH_MIN_CUDNN_BLD}" )
      message( FATAL_ERROR "CUDNN ${PYTORCH_MIN_CUDNN_BLD} or higher required for "
        "internal pytorch build with VIAME_BUILD_PYTORCH_FROM_SOURCE set to ON" )
    elseif( VIAME_BUILD_CHECKS AND Python_VERSION VERSION_LESS "3.6.2" )
      message( FATAL_ERROR "Only python distributions  >= 3.6.2 are currently "
        "supported with pytorch enabled. Disable VIAME_BUILD_CHECKS to "
        "attempt to use your current version. If you think you have Python3.6+ "
        "installed, make sure you also have the python header package installed, "
        "e.g. python3-dev or python3-devel." )
    endif()
  endif()
endif()

if( VIAME_ENABLE_OPENCV )
  set( VIAME_OPENCV_VERSION 4.9.0 CACHE STRING "Version of OpenCV to use" )
  set_property( CACHE VIAME_OPENCV_VERSION PROPERTY STRINGS "4.2.0" "4.9.0" )
  mark_as_advanced( VIAME_OPENCV_VERSION )

  # OpenCV 3 is deprecated: kwiver uses the enum types OpenCV 4 introduced, so
  # a 3.x build would only fail later, deep in kwiver's arrows
  if( VIAME_OPENCV_VERSION VERSION_LESS "4.0" )
    message( FATAL_ERROR "OpenCV ${VIAME_OPENCV_VERSION} is no longer supported; "
      "set VIAME_OPENCV_VERSION to 4.9.0 (or 4.2.0)" )
  endif()

  if( CMAKE_COMPILER_IS_GNUCC AND
      CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 12.0 AND
      VIAME_OPENCV_VERSION VERSION_LESS "4.6" )
    message( FATAL_ERROR "GCC compiler version 12 is very new. For compatibility "
      "reasons, VIAME_OPENCV_VERSION should be set to 4.6.0 or greater."  )
  endif()
endif()

if( VIAME_ENABLE_TENSORRT AND NOT ( VIAME_ENABLE_CUDA AND VIAME_ENABLE_PYTHON ) )
  message( FATAL_ERROR "VIAME_ENABLE_TENSORRT requires VIAME_ENABLE_CUDA and VIAME_ENABLE_PYTHON" )
endif()

if( VIAME_ENABLE_DIVE AND NOT VIAME_ENABLE_FFMPEG-X264 )
  message( FATAL_ERROR "VIAME_ENABLE_DIVE requires VIAME_ENABLE_FFMPEG-X264 flag" )
endif()

if( VIAME_ENABLE_SEAGIS )
  option( VIAME_BUILD_SEAGIS_TEST_LIB "Use mock lib for testing only" OFF )

  set( SEAGIS_ROOT_DIR ""
       CACHE PATH "Path to SEAGIS StereoLibLX library" )

  mark_as_advanced( SEAGIS_ROOT_DIR )

  set( SEAGIS_INCLUDE_DIR "${SEAGIS_ROOT_DIR}"
       CACHE INTERNAL "Path to SEAGIS include directory" )

  if( VIAME_BUILD_SEAGIS_TEST_LIB )
    set( SEAGIS_LIBRARY "" CACHE INTERNAL "Not used in mock mode" )
  else()
    set( SEAGIS_LIBRARY "${SEAGIS_ROOT_DIR}/StereoLibLX_patched.lib"
         CACHE INTERNAL "Path to SEAGIS library file" )
  endif()

  if( NOT EXISTS "${SEAGIS_INCLUDE_DIR}/LX_StereoInterface.h" )
    message( FATAL_ERROR "SEAGIS include directory does not contain LX_StereoInterface.h. "
      "Please set SEAGIS_ROOT_DIR to the correct location." )
  endif()
  if( NOT VIAME_BUILD_SEAGIS_TEST_LIB AND NOT EXISTS "${SEAGIS_LIBRARY}" )
    message( FATAL_ERROR "SEAGIS library not found at ${SEAGIS_LIBRARY}. "
      "Please set SEAGIS_LIBRARY to the correct path." )
  endif()
endif()

# Set default windows configuration mode to be 'Release'
set( VIAME_FIRST_CONFIGURATION TRUE CACHE BOOL "Has this project been configured." )
mark_as_advanced( VIAME_FIRST_CONFIGURATION )

if( MSVC AND VIAME_FIRST_CONFIGURATION )
  set( CMAKE_CONFIGURATION_TYPES "Release" CACHE STRING "This specifies what \
    build types (configurations) will be available for selection within \
	  Visual Studio. Options are: Release, RelWithDebInfo, Debug etc. in a \
	  semi-colon seperated list." FORCE )

  set( VIAME_FIRST_CONFIGURATION FALSE CACHE BOOL "Project has been configured." FORCE )
endif()

if( MSVC AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "18.00" )
  message( FATAL_ERROR "You must use at least MSVC version 13 or greater" )
endif()

# KWIVER's pluggable macros expand to nothing under the traditional MSVC
# preprocessor. Scoped to the plugin pass so fletch does not inherit the flag.
if( MSVC AND NOT VIAME_BUILD_DEPENDENCIES )
  set( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Zc:preprocessor" )
endif()
# if we have a 32 bit build, turn off Eigen alignment for more information see:
# http://eigen.tuxfamily.org/dox/group__TopicUnalignedArrayAssert.html
if( CMAKE_SIZEOF_VOID_P EQUAL 4 )
  set(CMAKE_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} -DEIGEN_DONT_VECTORIZE -DEIGEN_DISABLE_UNALIGNED_ARRAY_ASSERT")
endif()

###
# Main build loop for when we are building both VIAME and all dependencies
##
if( VIAME_BUILD_DEPENDENCIES )

  # Early error checking in case user did not run submodule init
  file( GLOB fletch_files ${VIAME_PACKAGES_DIR}/fletch/* )
  list( LENGTH fletch_files fletch_length )

  if( ${fletch_length} LESS 3 )
    message( FATAL_ERROR "Fletch directory empty, did you not run the following in \
     your source tree: \n git submodule update --init --recursive" )
  endif()

  # Include for CMake external project add command
  include( ExternalProject )

  # Specifies internal arguments passed to all projects (CXX flag passdowns, etc)
  include( common_args )

  # Core dependencies for other projects
  include( add_project_fletch )

  if( VIAME_ENABLE_PYTHON )
    include( add_project_python_deps )
  endif()

  # Add optional projects depended on by other projects
  if( VIAME_ENABLE_DARKNET )
    include( add_project_darknet )
  endif()

  # Add (usually required) kwiver requirement
  if( VIAME_ENABLE_KWIVER )
    include( add_project_kwiver )
  endif()

  # Add other optional libraries
  if( VIAME_ENABLE_VIVIA )
    include( add_project_vivia )
  endif()

  if( VIAME_ENABLE_SEAL )
    include( add_project_seal_tk )
  endif()

  if( VIAME_ENABLE_DIVE )
    include( add_project_dive )
  endif()

  # The TensorRT python runtime comes from pip (add_project_python_deps). The
  # legacy TensorRT-OSS build against NVIDIA's binaries only runs when a
  # TENSORRT_LIB_DIR is supplied.
  if( VIAME_ENABLE_TENSORRT AND TENSORRT_LIB_DIR )
    include( add_project_tensorrt )
  endif()

  if ( VIAME_ENABLE_ONNX)
    include( add_project_onnx )
  endif()

  if( VIAME_ENABLE_PYTORCH )
    include( add_project_pytorch )
  endif()

  if( VIAME_ENABLE_TENSORFLOW )
    include( add_project_tensorflow )
  endif()

  if( VIAME_ENABLE_KEYPOINT )
    include( add_project_keypointgui )
  endif()

  # VIAME plugins, adds this project causing the below else() block to run
  if( VIAME_ENABLE_VIAME_PLUGINS )
    include( add_project_viame )
  endif()

  # Fixup installer package
  if( VIAME_FIXUP_BUNDLE )
    include( build_package )
  endif()

  # Register tests at super-build level
  # Note: The actual CTestTestfile.cmake is created by the setup_ctest step
  # in add_project_viame.cmake after viame-build completes
  if( VIAME_ENABLE_TESTS )
    enable_testing()
    include( CTest )
  endif()
else()

  include_directories( "${CMAKE_CURRENT_BINARY_DIR}" )

  ###
  # Look for and use Fletch to find dependencies
  ##
  if( IS_DIRECTORY ${fletch_DIR} )
    find_package( fletch NO_MODULE )
    list( APPEND CMAKE_PREFIX_PATH  "${fletch_DIR}" )
  endif()

  ###
  # Require OpenCV if enabled
  ##
  if( VIAME_ENABLE_OPENCV )
    find_package( OpenCV REQUIRED )
  endif()

  ###
  # KWIVER configuration variables
  ##
  if( VIAME_ENABLE_KWIVER )
    find_package( kwiver REQUIRED )

    include_directories( ${KWIVER_INCLUDE_DIRS} )
    link_directories( ${KWIVER_LIBRARY_DIR} )
    list( INSERT CMAKE_MODULE_PATH 0 "${KWIVER_CMAKE_DIR}" )
    include_directories( "${KWIVER_INCLUDE_DIRS}" )

    # Setup python directories before call to import kwiver utils
    #
    # This will trigger use of our desired python output paths on latest
    if( VIAME_ENABLE_PYTHON )
      set( KWIVER_BINARY_DIR "${VIAME_BINARY_DIR}" )

      set( kwiver_python_subdir "${VIAME_PYTHON_STRING}" )
      set( kwiver_python_output_path "${VIAME_BUILD_PREFIX}/${kwiver_python_subdir}" )
      set( kwiver_python_install_path "${VIAME_BUILD_INSTALL_PREFIX}/lib/${kwiver_python_subdir}" )

      set( viame_python_install_path "${kwiver_python_install_path}" )
    endif()

    include( kwiver-cmake-future )
    include( kwiver-utils )

    ###
    # System specific compiler flags
    ##
    include( viame-flags )

    ##
    # check compiler support
    include( kwiver-configcheck )

    # set the name for our package exports and plugin directories
    set( kwiver_export_name                           viame_exports )

    set( kwiver_plugin_subdir                         viame )
    set( kwiver_plugin_process_subdir                 ${kwiver_plugin_subdir}/processes )
    set( kwiver_plugin_process_instrumentation_subdir ${kwiver_plugin_subdir}/modules )
    set( kwiver_plugin_algorithm_subdir               ${kwiver_plugin_subdir}/modules )
    set( kwiver_plugin_scheduler_subdir               ${kwiver_plugin_subdir}/processes )
    set( kwiver_plugin_module_subdir                  ${kwiver_plugin_subdir}/modules )
    set( kwiver_plugin_plugin_explorer_subdir         ${kwiver_plugin_subdir}/modules/plugin_explorer )
    set( kwiver_plugin_logger_subdir                  ${kwiver_plugin_subdir}/modules )

    ##
    # Build system hacks which should eventually be fixed better
    include( windows-ksys-hack )
    include( linux-remove-duplicate-cvs )
  endif()

  ###
  # Add VIAME subdirs
  ##
  if( VIAME_ENABLE_KWIVER )
    add_subdirectory( plugins )
  endif()

  add_subdirectory( examples )
  add_subdirectory( configs )
  add_subdirectory( tools )

  if( VIAME_ENABLE_TESTS )
    enable_testing()
    include( CTest )
    add_subdirectory( tests )
  endif()

  ###
  # Configure setup scripts
  ##
  include( set_setup_script_vars )

  if( WIN32 )
    set( VIAME_SETUP_SCRIPT "${VIAME_BINARY_DIR}/setup_viame.bat" )

    if( VIAME_FIXUP_BUNDLE OR VIAME_VERSION_RELEASE )
      configure_file(
        ${VIAME_CMAKE_DIR}/setup_viame.rel.bat.in
        ${VIAME_SETUP_SCRIPT}
        @ONLY
      )
    else()
      configure_file(
        ${VIAME_CMAKE_DIR}/setup_viame.dev.bat.in
        ${VIAME_SETUP_SCRIPT}
        @ONLY
      )
    endif()

    install( PROGRAMS      ${VIAME_SETUP_SCRIPT}
             DESTINATION   ${CMAKE_INSTALL_PREFIX} )

    if( VIAME_ENABLE_SEAL )
      install( PROGRAMS     "${VIAME_CMAKE_DIR}/launch_seal_interface.bat"
               DESTINATION   ${CMAKE_INSTALL_PREFIX} )
    endif()
    if( VIAME_ENABLE_DIVE )
      install( PROGRAMS     "${VIAME_CMAKE_DIR}/launch_dive_interface.bat"
               DESTINATION   ${CMAKE_INSTALL_PREFIX} )
    endif()
  else()
    set( VIAME_SETUP_SCRIPT_FILE    "${VIAME_BINARY_DIR}/setup_viame.sh" )

    if( VIAME_FIXUP_BUNDLE OR VIAME_VERSION_RELEASE )
      configure_file(
        ${VIAME_CMAKE_DIR}/setup_viame.rel.sh.in
        ${VIAME_SETUP_SCRIPT_FILE}
        @ONLY
      )
    else()
      configure_file(
        ${VIAME_CMAKE_DIR}/setup_viame.dev.sh.in
        ${VIAME_SETUP_SCRIPT_FILE}
        @ONLY
      )
    endif()

    install( PROGRAMS      ${VIAME_SETUP_SCRIPT_FILE}
             DESTINATION   ${CMAKE_INSTALL_PREFIX} )
    install( PROGRAMS      ${VIAME_CMAKE_DIR}/download_viame_addons.sh
             DESTINATION   ${CMAKE_INSTALL_PREFIX}/bin )
    install( PROGRAMS      ${VIAME_CMAKE_DIR}/filter_non_web_pipelines.sh
             DESTINATION   ${CMAKE_INSTALL_PREFIX}/bin )
    install( PROGRAMS      ${VIAME_CMAKE_DIR}/limit_train_time_for_viame_web.sh
             DESTINATION   ${CMAKE_INSTALL_PREFIX}/bin )

    if( VIAME_ENABLE_SEAL )
      install( PROGRAMS      "${VIAME_CMAKE_DIR}/launch_seal_interface.sh"
               DESTINATION   ${CMAKE_INSTALL_PREFIX} )
    endif()
    if( VIAME_ENABLE_DIVE )
      install( PROGRAMS      "${VIAME_CMAKE_DIR}/launch_dive_interface.sh"
               DESTINATION   ${CMAKE_INSTALL_PREFIX} )
    endif()
  endif()

  # The add-on catalog DIVE and tools/add_ons.py fall back to when the
  # latest one on GitHub is unreachable, on Windows as well as Linux.
  install( FILES         ${VIAME_CMAKE_DIR}/download_viame_addons.csv
           DESTINATION   ${CMAKE_INSTALL_PREFIX}/bin )

  ###
  # Install system libs if packaging enabled
  ##
  if( VIAME_FIXUP_BUNDLE )
    set( VIAME_RELEASE_NOTES_FILE "RELEASE_NOTES.md" )

    install( PROGRAMS      ${VIAME_RELEASE_NOTES_FILE}
             DESTINATION   ${CMAKE_INSTALL_PREFIX} )

    set( CMAKE_INSTALL_UCRT_LIBRARIES TRUE )
    include( InstallRequiredSystemLibraries )
    if( CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS )
      install( PROGRAMS ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION bin COMPONENT System )
    endif()

    if( VIAME_ENABLE_CUDNN )
      install( FILES ${CUDNN_LIBRARY} DESTINATION lib )
    endif()

    configure_file(
      ${VIAME_CMAKE_DIR}/viame-install-fixup.cmake.in
      ${CMAKE_BINARY_DIR}/viame-install-fixup.cmake
      @ONLY
      )
    install( SCRIPT ${CMAKE_BINARY_DIR}/viame-install-fixup.cmake )
  endif()
endif()

###
# Wheel packaging
#
# Last, because it packs the install prefix and therefore wants every
# `install()` rule above it to have been declared. The target is not in
# `all`: see cmake/wheel/wheel.cmake.
##
include( ${VIAME_CMAKE_DIR}/wheel/wheel.cmake )
