# PyTorch External Project
#
# Required symbols are:
#   VIAME_BUILD_PREFIX - where packages are built
#   VIAME_INSTALL_PREFIX - directory install target
#   VIAME_PACKAGES_DIR - location of git submodule packages
#   VIAME_ARGS_COMMON -
##

CreateDirectory( ${VIAME_BUILD_PREFIX}/src/pytorch-build )

set( PYTORCH_LIBS_TO_BUILD )

if( VIAME_BUILD_PYTORCH_FROM_SOURCE )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} pytorch )

  # PyTorch is deliberately not a superbuild submodule: a recursive checkout
  # runs several GB, and only builds that compile it need one at all - the rest
  # install a wheel. Clone it from the build step that needs it instead.
  #
  # Left as a plain variable, not a cache entry, so that bumping the internal
  # version re-pins the checkout instead of leaving it on whatever tag was
  # cached first. Override on the command line to build another ref.
  if( NOT VIAME_PYTORCH_GIT_TAG )
    set( VIAME_PYTORCH_GIT_TAG "v${PYTORCH_INTERNAL_VERSION}" )
  endif()

  OnDemandGitPackage( PYTORCH_SOURCE
    URL https://github.com/pytorch/pytorch.git
    DIR ${VIAME_PACKAGES_DIR}/pytorch
    REF ${VIAME_PYTORCH_GIT_TAG}
    RECURSIVE SHALLOW )
endif()

# libuv, which is what `torch.distributed` on Windows is missing.
#
# torch's configure prints "Libuv is not installed in current conda env. Set
# USE_DISTRIBUTED to OFF" and does exactly that -- the v0.23.6 binaries have
# USE_DISTRIBUTED=1 and USE_GLOO=ON in their CMakeCache, two distributed
# objects, no c10d symbols in torch_python.dll and
# `torch.distributed.is_available()` False. So two GPUs fall back to one,
# which the RF-DETR trainer reports and works around.
#
# The probe looks only in `$ENV{CONDA_PREFIX}/Library/lib`, and there is no
# conda in this build. It is also skipped outright when `libuv_ROOT` is
# already set, which is the opening used here. Nothing else supplies one:
# torch forces USE_TENSORPIPE off on Windows, and the bundled libuv comes
# with tensorpipe.
#
# Shared, not static, because gloo wants both halves on MSVC -- a
# `find_library` for uv/libuv under `lib/` and a `find_file` for `uv.dll`
# under `bin/`, both REQUIRED. It then installs the DLL beside torch itself,
# so the wheel carries it. Windows only: Linux resolves distributed without
# any of this.
if( WIN32 AND VIAME_BUILD_PYTORCH_FROM_SOURCE )
  OnDemandGitPackage( LIBUV_SOURCE
    URL https://github.com/libuv/libuv.git
    DIR ${VIAME_PACKAGES_DIR}/libuv
    REF v1.51.0
    SHALLOW )

  ExternalProject_Add( libuv
    PREFIX ${VIAME_BUILD_PREFIX}
    DOWNLOAD_COMMAND ${LIBUV_SOURCE_FETCH_COMMAND}
    SOURCE_DIR ${VIAME_PACKAGES_DIR}/libuv
    BINARY_DIR ${VIAME_BUILD_PREFIX}/src/libuv-build
    USES_TERMINAL_BUILD 1
    CMAKE_GENERATOR ${gen}
    CMAKE_ARGS
      -DCMAKE_INSTALL_PREFIX:PATH=${VIAME_BUILD_INSTALL_PREFIX}
      -DCMAKE_BUILD_TYPE:STRING=Release
      -DBUILD_TESTING:BOOL=OFF
      -DLIBUV_BUILD_TESTS:BOOL=OFF
      -DLIBUV_BUILD_BENCH:BOOL=OFF
    )

  ExternalProject_Add_StepDependencies( libuv download
    ${LIBUV_SOURCE_REF_FILE} )

  set( VIAME_LIBUV_ROOT ${VIAME_BUILD_INSTALL_PREFIX} )
endif()

if( VIAME_BUILD_TORCHVISION_FROM_SOURCE )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} torchvision )
endif()

if( VIAME_PYTHON_DEPS_REQ_TORCH )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} pytorch-libs-deps )
endif()

if( VIAME_ENABLE_PYTORCH-VIDEO )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} pyav torchvideo )
endif()

if( VIAME_ENABLE_PYTORCH-MMDET OR VIAME_ENABLE_PYTORCH-NETHARN )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} imgaug )
endif()

if( VIAME_ENABLE_PYTORCH-MMDET )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} mmcv mmdetection )
endif()

if( VIAME_ENABLE_ONNX AND VIAME_ENABLE_DARKNET)
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} darknet-to-pytorch-onnx )
endif()

if( VIAME_ENABLE_PYTORCH-MIT-YOLO )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} mit-yolo )
endif()

if( VIAME_ENABLE_ONNX AND VIAME_ENABLE_PYTORCH-MMDET )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} mmdeploy )
endif()

if( VIAME_ENABLE_PYTORCH-MDNET )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} roi-align )
endif()

if( VIAME_ENABLE_PYTORCH-DETECTRON2 )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} detectron2 )
endif()

if( VIAME_ENABLE_PYTORCH-SAM2 )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} sam2 )
endif()

if( VIAME_ENABLE_PYTORCH-SAM3 )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} sam3 )
endif()

if( VIAME_ENABLE_PYTORCH-STEREO )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} foundation-stereo )
endif()

if( VIAME_ENABLE_PYTORCH-RF-DETR )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} rf-detr )
endif()

if( VIAME_ENABLE_PYTORCH-SLEAP )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} sleap-nn )
endif()

if( VIAME_ENABLE_PYTORCH-LITDET )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} litdet )
endif()

if( VIAME_ENABLE_PYTORCH-DINO3 )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} dino3 )
endif()

if( VIAME_ENABLE_PYTORCH-DEIMV2 )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} deimv2 )
endif()

if( VIAME_ENABLE_PYTORCH-YOLOV )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} yolov )
endif()

if( VIAME_ENABLE_PYTORCH-PTSEFORMER )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} ptseformer )
endif()

if( VIAME_ENABLE_TENSORRT AND TENSORRT_LIB_DIR )
  set( PYTORCH_LIBS_TO_BUILD ${PYTORCH_LIBS_TO_BUILD} torch2rt )
endif()

set( VIAME_PROJECT_LIST ${VIAME_PROJECT_LIST} ${PYTORCH_LIBS_TO_BUILD} )
set( PYTORCH_ENV_VARS ${PYTHON_DEP_ENV_VARS} )

if( VIAME_ENABLE_CUDNN )
  if( WIN32 )
    string( REPLACE ";" "----" CUDNN_ADJ_LIB_LIST "${CUDNN_LIBRARIES}" )
    list( APPEND PYTORCH_ENV_VARS "CUDNN_LIBRARY=${CUDNN_ADJ_LIB_LIST}" )
  else()
    list( APPEND PYTORCH_ENV_VARS "CUDNN_LIBRARY=${CUDNN_LIBRARIES}" )
  endif()
  if( CUDNN_ROOT_DIR )
    list( APPEND PYTORCH_ENV_VARS "CUDNN_INCLUDE_DIR=${CUDNN_ROOT_DIR}/include" )
  endif()
endif()

if( VIAME_BUILD_LIMIT_NINJA )
  list( APPEND PYTORCH_ENV_VARS "USE_NINJA=OFF" )
endif()

if( VIAME_ENABLE_PYTORCH-NETHARN )
  list( APPEND PYTORCH_ENV_VARS "BEZIER_NO_EXTENSION=1" )
endif()

# Honor the configured thread cap for PyTorch's own (nested) build. Without
# this PyTorch ignores the outer make -j and spawns one job per core, which
# for its larger CUDA and oneDNN translation units can exhaust RAM (Linux
# OOM-killer takes out cicc/cc1plus) or MSVC heap space (C1060) on Windows.
# When no explicit cap is configured, derive one from physical RAM: the
# flash attention backward kernels alone push each cicc to roughly 5 GB, so
# one job per core on a many-core build server (e.g. -j64) reliably ends in
#   nvcc error : '"$CICC_PATH/cicc"' died due to signal 9 (Kill signal)
if( VIAME_BUILD_MAX_THREADS )
  list( APPEND PYTORCH_ENV_VARS "MAX_JOBS=${VIAME_BUILD_MAX_THREADS}" )
else()
  cmake_host_system_information( RESULT PYTORCH_HOST_CORES
    QUERY NUMBER_OF_LOGICAL_CORES )
  cmake_host_system_information( RESULT PYTORCH_HOST_RAM_MB
    QUERY TOTAL_PHYSICAL_MEMORY )
  math( EXPR PYTORCH_MAX_JOBS "${PYTORCH_HOST_RAM_MB} / 5120" )
  if( PYTORCH_MAX_JOBS LESS 2 )
    set( PYTORCH_MAX_JOBS 2 )
  elseif( PYTORCH_MAX_JOBS GREATER PYTORCH_HOST_CORES )
    set( PYTORCH_MAX_JOBS ${PYTORCH_HOST_CORES} )
  endif()
  message( STATUS "Capping PyTorch build MAX_JOBS at ${PYTORCH_MAX_JOBS} "
    "(${PYTORCH_HOST_RAM_MB} MB RAM, ${PYTORCH_HOST_CORES} cores)" )
  list( APPEND PYTORCH_ENV_VARS "MAX_JOBS=${PYTORCH_MAX_JOBS}" )
endif()

if( VIAME_ENABLE_CUDA )
  list( APPEND PYTORCH_ENV_VARS "USE_CUDA=1" )
  list( APPEND PYTORCH_ENV_VARS "FORCE_CUDA=1" )
  list( APPEND PYTORCH_ENV_VARS "CUDA_VISIBLE_DEVICES=0" )
  list( APPEND PYTORCH_ENV_VARS "CUDA_HOME=${CUDA_TOOLKIT_ROOT_DIR}" )
  list( APPEND PYTORCH_ENV_VARS "CUDACXX=${CUDA_NVCC_EXECUTABLE}" )
  list( APPEND PYTORCH_ENV_VARS "TORCH_CUDA_ARCH_LIST=${CUDA_ARCHITECTURES}" )
  list( APPEND PYTORCH_ENV_VARS "TORCH_NVCC_FLAGS=-Xfatbin -compress-all" )
  list( APPEND PYTORCH_ENV_VARS "NVCC_FLAGS=-allow-unsupported-compiler" )
  list( APPEND PYTORCH_ENV_VARS "CUDAFLAGS=-allow-unsupported-compiler" )
  list( APPEND PYTORCH_ENV_VARS "CMAKE_CUDA_FLAGS=--allow-unsupported-compiler" )
  list( APPEND PYTORCH_ENV_VARS "MMCV_CUDA_ARGS=-allow-unsupported-compiler" )
  list( APPEND PYTORCH_ENV_VARS "NO_CAFFE2_OPS=1" )

  # Disable the MSLK (formerly FBGEMM-GenAI) blockscaled FP4/FP8 CUTLASS GEMM
  # kernels. PyTorch turns these on by default whenever TORCH_CUDA_ARCH_LIST
  # contains 10.0 and nvcc is >= 12.8, and each f4f4bf16 / mx8mx8bf16 SM100a
  # translation unit costs cicc well over 10 GB of RAM. At make -j$(nproc) on a
  # normal build server that reliably OOM-kills nvcc mid-build:
  #   nvcc error : '"$CICC_PATH/cicc"' died due to signal 9 (Kill signal)
  # Nothing in VIAME uses MXFP4 blockscaled GEMM, so build them out rather than
  # throttling the entire PyTorch build to work around a handful of kernels.
  list( APPEND PYTORCH_ENV_VARS "USE_MSLK=0" )
else()
  list( APPEND PYTORCH_ENV_VARS "USE_CUDA=0" )
endif()

if( VIAME_ENABLE_PYTORCH-MMDET )
  list( APPEND PYTORCH_ENV_VARS "MMCV_WITH_OPS=1" )
endif()

if( VIAME_BUILD_TORCHVISION_FROM_SOURCE AND NOT WIN32 )
  list( APPEND PYTORCH_ENV_VARS "TORCHVISION_USE_PNG=0" )
endif()

if( WIN32 AND VIAME_BUILD_PYTORCH_FROM_SOURCE )
  # One OpenMP runtime, not two. MSVC's `/openmp` is OpenMP 2.0 and links
  # VCOMP140; oneDNN needs 3.0+ and so takes `/openmp:llvm`, which links
  # libomp140.x86_64. A torch_cpu.dll built with both on different
  # translation units imports both, and both load into the same process --
  # verified on the v0.23.5 binaries. Two runtimes means two thread pools and
  # two views of omp_get_thread_num, so a parallel region slices its work
  # against inconsistent state and writes garbage.
  #
  # It is silent and it is size-dependent, which is what made it expensive to
  # find: everything below ATen's GRAIN_SIZE of 32768 elements runs serially
  # and is correct, and everything above it is wrong. A 104x104x3 tensor is
  # fine, 105x105x3 is not. `torch.set_num_threads(1)` makes it go away.
  #
  # What it cost: `transforms.v2.ToDtype(float32, scale=True)` and
  # `transforms.Normalize` both return garbage for real images, so RF-DETR
  # trained on blank pictures -- 25 epochs to mAP 0.002 where the index build
  # reaches 0.24 on the same data. sam2 carries a hand-written Normalize
  # replacement for the same reason.
  #
  # USE_OPENMP=0 is not single-threaded: ATen's parallel backend becomes
  # `native`, which parallelises through its own thread pool. Linux is
  # unaffected -- GCC has only libgomp, so there is nothing to conflict --
  # and is left alone. Unifying on `/openmp:llvm` instead would keep the
  # OpenMP backend, but every target has to pick the override up and a miss
  # reproduces this silently; `libomp.lib` ships in MSVC's lib/x64 if that is
  # tried later.
  list( APPEND PYTORCH_ENV_VARS "USE_OPENMP=0" )

  # Setting this at all is what matters: torch skips its conda-only libuv
  # probe when `libuv_ROOT` is defined, and gloo then resolves uv.lib and
  # uv.dll under it. See the libuv project above for why there is nothing to
  # find otherwise.
  if( VIAME_LIBUV_ROOT )
    list( APPEND PYTORCH_ENV_VARS "libuv_ROOT=${VIAME_LIBUV_ROOT}" )
  endif()
endif()

if( WIN32 AND VIAME_ENABLE_PYTORCH-LEARN )
  # Must be "local" (setuptools' vendored distutils), not "1". setuptools only
  # honors "local"/"stdlib"; any other value makes distutils-precedence.pth skip
  # installing the _distutils_hack shim. On Python <= 3.11 that was harmless --
  # imports fell through to the stdlib distutils. Python 3.12 removed stdlib
  # distutils, so the unshimmed import dies with "No module named 'distutils'"
  # inside setuptools.monkey, and every PEP 517 build against this interpreter
  # fails with "BackendUnavailable: Cannot import 'setuptools.build_meta'".
  list( APPEND PYTORCH_ENV_VARS "SETUPTOOLS_USE_DISTUTILS=local" )
endif()

if( WIN32 AND VIAME_BUILD_PYTORCH_FROM_SOURCE )
  list( APPEND PYTORCH_ENV_VARS "DISTUTILS_USE_SDK=1" )
  list( APPEND PYTORCH_ENV_VARS "CMAKE_PREFIX_PATH=${VIAME_INSTALL_PREFIX}" )
  # Distributed requested, NCCL off (NCCL is Linux-only).
  #
  # NOTE: this is necessary but NOT sufficient on Windows, and setting it alone
  # changes nothing. PyTorch's own CMakeLists searches for libuv using
  # NO_DEFAULT_PATH against conda-style prefixes ($ENV{CONDA_PREFIX}\Library,
  # $ENV{PREFIX}\Library) and, not finding it, does:
  #
  #     set(USE_DISTRIBUTED OFF)
  #     set(USE_GLOO OFF)
  #
  # This build is not conda-based, so a clean build carrying USE_DISTRIBUTED=1
  # still produced a torch reporting USE_GLOO=OFF / USE_MPI=OFF / USE_NCCL=OFF,
  # with no torch._C._distributed_c10d and torch.distributed.is_available()
  # False (verified 2026-09-13). Enabling multi-GPU on Windows therefore also
  # needs libuv built and discoverable by that search -- the flag is kept so the
  # intent is recorded and so the only remaining blocker is the dependency.
  #
  # Until then torch.distributed stays a stub exposing nothing but
  # is_available(), and every trainer falls back to a single GPU via
  # ddp_available() in plugins/pytorch/utilities.py.
  list( APPEND PYTORCH_ENV_VARS "USE_DISTRIBUTED=1" )
  list( APPEND PYTORCH_ENV_VARS "USE_NCCL=0" )
  list( APPEND PYTORCH_ENV_VARS "CC=${CMAKE_C_COMPILER}" )
  list( APPEND PYTORCH_ENV_VARS "CXX=${CMAKE_CXX_COMPILER}" )

  # Force Ninja generator for PyTorch's internal CMake build.
  # The Visual Studio generator produces DLLs whose DllMain initialization fails
  # at runtime with WinError 1114 (see https://github.com/pytorch/pytorch/issues/146166).
  # Ninja uses the host MSVC compiler directly via CC/CXX, producing compatible binaries.
  list( APPEND PYTORCH_ENV_VARS "CMAKE_GENERATOR=Ninja" )

  # Add Ninja to the build PATH - prefer the copy bundled with Visual Studio
  get_filename_component( MSVS_ROOT "${CMAKE_CXX_COMPILER}" DIRECTORY )
  get_filename_component( MSVS_ROOT "${MSVS_ROOT}/../../../../../../.." ABSOLUTE )
  set( NINJA_DIR "${MSVS_ROOT}/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja" )
  if( NOT EXISTS "${NINJA_DIR}/ninja.exe" )
    # Fallback: look for ninja on the system PATH
    find_program( NINJA_EXECUTABLE ninja )
    if( NINJA_EXECUTABLE )
      get_filename_component( NINJA_DIR "${NINJA_EXECUTABLE}" DIRECTORY )
    endif()
  endif()

  # Save PYTHONPATH with pytorch source prepended for the pytorch build only.
  # PyTorch needs its source dir on PYTHONPATH so its 'tools' and 'torchgen'
  # packages are found during build. Downstream libs (torchvision, mmcv, etc.)
  # must NOT have it because importing torch from the source tree fails on
  # Windows due to DLL dependency resolution issues (WinError 126).
  set( PYTORCH_SOURCE_PYTHONPATH
    "PYTHONPATH=${VIAME_PACKAGES_DIR}/pytorch<PS>${VIAME_PYTHON_PATH}" )
endif()

# On Windows, add torch lib directory to PATH so DLLs can be found when importing torch
# This is required because Python 3.8+ changed DLL search behavior on Windows
if( WIN32 )
  set( TORCH_DLL_PATH "${VIAME_PYTHON_PACKAGES}/torch/lib<PS>${VIAME_INSTALL_PREFIX}/bin" )
  if( VIAME_ENABLE_CUDA AND CUDA_TOOLKIT_ROOT_DIR )
    set( TORCH_DLL_PATH "${TORCH_DLL_PATH}<PS>${CUDA_TOOLKIT_ROOT_DIR}/bin" )
    # CUPTI DLLs are in extras/CUPTI/lib64, not in the main bin directory
    if( EXISTS "${CUDA_TOOLKIT_ROOT_DIR}/extras/CUPTI/lib64" )
      set( TORCH_DLL_PATH "${TORCH_DLL_PATH}<PS>${CUDA_TOOLKIT_ROOT_DIR}/extras/CUPTI/lib64" )
    endif()
  endif()

  # For torchvision and other PyTorch extensions on Windows, we need to provide
  # MSVC and Windows SDK include/lib paths since newer VS versions (2026+) may not
  # have them automatically available when Python's setuptools runs the compiler.
  if( CMAKE_CXX_COMPILER_ID MATCHES MSVC )
    # Get MSVC include directory from compiler path
    # Compiler is at: .../VC/Tools/MSVC/version/bin/Hostx64/x64/cl.exe
    # Includes are at: .../VC/Tools/MSVC/version/include
    get_filename_component( MSVC_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY )
    get_filename_component( MSVC_INCLUDE_DIR "${MSVC_BIN_DIR}/../../../include" ABSOLUTE )
    get_filename_component( MSVC_LIB_DIR "${MSVC_BIN_DIR}/../../../lib/x64" ABSOLUTE )

    # Add MSVC bin directory to PATH so cl.exe is discoverable by pytorch's CMake
    set( TORCH_DLL_PATH "${TORCH_DLL_PATH}<PS>${MSVC_BIN_DIR}" )

    # Find Windows SDK path
    set( WIN_SDK_ROOT "C:/Program Files (x86)/Windows Kits/10" )
    if( EXISTS "${WIN_SDK_ROOT}/Include" )
      file( GLOB SDK_VERSIONS "${WIN_SDK_ROOT}/Include/10.*" )
      if( SDK_VERSIONS )
        list( SORT SDK_VERSIONS )
        list( GET SDK_VERSIONS -1 SDK_VERSION_PATH )
        get_filename_component( SDK_VERSION "${SDK_VERSION_PATH}" NAME )

        set( SDK_UCRT_INCLUDE "${WIN_SDK_ROOT}/Include/${SDK_VERSION}/ucrt" )
        set( SDK_SHARED_INCLUDE "${WIN_SDK_ROOT}/Include/${SDK_VERSION}/shared" )
        set( SDK_UM_INCLUDE "${WIN_SDK_ROOT}/Include/${SDK_VERSION}/um" )
        set( SDK_UCRT_LIB "${WIN_SDK_ROOT}/Lib/${SDK_VERSION}/ucrt/x64" )
        set( SDK_UM_LIB "${WIN_SDK_ROOT}/Lib/${SDK_VERSION}/um/x64" )

        # Add Windows SDK bin directory to PATH for rc.exe (Resource Compiler)
        # The linker needs rc.exe which is in the SDK bin directory
        set( SDK_BIN_X64 "${WIN_SDK_ROOT}/bin/${SDK_VERSION}/x64" )
        if( EXISTS "${SDK_BIN_X64}/rc.exe" )
          set( TORCH_DLL_PATH "${TORCH_DLL_PATH}<PS>${SDK_BIN_X64}" )
          message( STATUS "VIAME: Added Windows SDK bin to PATH: ${SDK_BIN_X64}" )
        endif()

        # Merge MSVC/SDK paths with existing INCLUDE/LIB from PYTHON_DEP_ENV_VARS
        # Remove existing entries first, then add combined versions so both
        # MSVC/SDK paths and VIAME install/system paths are preserved
        set( MSVC_INCLUDE_PATHS "${MSVC_INCLUDE_DIR}<PS>${SDK_UCRT_INCLUDE}<PS>${SDK_SHARED_INCLUDE}<PS>${SDK_UM_INCLUDE}" )
        set( MSVC_LIB_PATHS "${MSVC_LIB_DIR}<PS>${SDK_UCRT_LIB}<PS>${SDK_UM_LIB}" )

        list( FILTER PYTORCH_ENV_VARS EXCLUDE REGEX "^INCLUDE=" )
        list( FILTER PYTORCH_ENV_VARS EXCLUDE REGEX "^LIB=" )
        list( APPEND PYTORCH_ENV_VARS "INCLUDE=${MSVC_INCLUDE_PATHS}<PS>${ADJ_INCLUDE_PATH}" )
        list( APPEND PYTORCH_ENV_VARS "LIB=${MSVC_LIB_PATHS}<PS>${ADJ_LIBRARY_PATH}" )

        message( STATUS "VIAME: Set INCLUDE/LIB for MSVC ${CMAKE_CXX_COMPILER_VERSION} and Windows SDK ${SDK_VERSION}" )
      endif()
    endif()
  endif()

  # Add Ninja build tool to PATH if found
  if( EXISTS "${NINJA_DIR}/ninja.exe" )
    set( TORCH_DLL_PATH "${TORCH_DLL_PATH}<PS>${NINJA_DIR}" )
    message( STATUS "VIAME: Added Ninja to PyTorch PATH: ${NINJA_DIR}" )
  endif()

  # Prepend our paths to existing PATH (use <PS> as placeholder for path separator)
  # $ENV{PATH} captures the PATH at configure time, which should include essential system paths
  # Must escape semicolons in $ENV{PATH} by converting them to <PS> placeholders,
  # otherwise they get treated as CMake list separators and break the command
  string( REPLACE ";" "<PS>" ESCAPED_ENV_PATH "$ENV{PATH}" )
  list( APPEND PYTORCH_ENV_VARS "PATH=${TORCH_DLL_PATH}<PS>${ESCAPED_ENV_PATH}" )
endif()

foreach( LIB ${PYTORCH_LIBS_TO_BUILD} )
  if( "${LIB}" STREQUAL "pytorch" )
    set( LIBRARY_LOCATION ${VIAME_PACKAGES_DIR}/pytorch )
  elseif( "${LIB}" STREQUAL "pytorch-libs-deps" )
    set( LIBRARY_LOCATION ${VIAME_CMAKE_DIR} )
  elseif( "${LIB}" STREQUAL "roi-align" )
    set( LIBRARY_LOCATION ${VIAME_SOURCE_DIR}/plugins/pytorch/mdnet )
  elseif( "${LIB}" STREQUAL "pyav" )
    set( LIBRARY_LOCATION ${VIAME_PACKAGES_DIR}/python-utils/pyav )
  else()
    set( LIBRARY_LOCATION ${VIAME_PACKAGES_DIR}/pytorch-libs/${LIB} )
  endif()

  set( LIBRARY_PIP_BUILD_DIR ${VIAME_BUILD_PREFIX}/src/pytorch-build/${LIB}-build )
  CreateDirectory( ${LIBRARY_PIP_BUILD_DIR} )
  set( USE_BUILD_SCRIPT_FOR_INSTALL FALSE )

  if( "${LIB}" STREQUAL "pytorch-libs-deps" )
    # pytorch-libs-deps is a pip install of torch-dependent packages, not a source build
    set( LIBRARY_PIP_BUILD_CMD "" )
    string( REPLACE ";" " " TORCH_DEPS_STR "${VIAME_PYTHON_DEPS_REQ_TORCH}" )
    set( PIP_CMD "pip install --user" )
    if( VIAME_BUILD_NO_CACHE_DIR )
      set( PIP_CMD "${PIP_CMD} --no-cache-dir" )
    endif()
    set( PIP_CMD "${PIP_CMD} ${TORCH_DEPS_STR}" )
    set( PIP_CMD "${PIP_CMD} --no-deps" )
    string( REPLACE " " ";" PIP_CMD "${PIP_CMD}" )
    set( LIBRARY_PIP_INSTALL_CMD ${Python_EXECUTABLE} -m ${PIP_CMD} )
  elseif( "${LIB}" STREQUAL "sleap-nn" )
    if( VIAME_PYTHON_SYMLINK )
      set( LIBRARY_PIP_BUILD_CMD "" )
      set( LIBRARY_PIP_INSTALL_CMD ${Python_EXECUTABLE} -m pip install
        --no-build-isolation --no-deps --user -e . )
    else()
      set( LIBRARY_PIP_BUILD_CMD ${Python_EXECUTABLE} -m pip wheel
        --no-build-isolation --no-deps --no-cache-dir
        --wheel-dir ${LIBRARY_PIP_BUILD_DIR} ${LIBRARY_LOCATION} )
      set( LIBRARY_PIP_INSTALL_CMD "" )
      set( USE_BUILD_SCRIPT_FOR_INSTALL TRUE )
    endif()
  elseif( VIAME_PYTHON_SYMLINK )
    if( "${LIB}" STREQUAL "mit-yolo" OR "${LIB}" STREQUAL "rf-detr" OR
        "${LIB}" STREQUAL "litdet" OR "${LIB}" STREQUAL "sam3" OR
        "${LIB}" STREQUAL "dino3" OR "${LIB}" STREQUAL "ptseformer" )
      set( LIBRARY_PIP_BUILD_CMD "" )
      if( VIAME_BUILD_NO_CACHE_DIR )
        set( LIBRARY_PIP_INSTALL_CMD
          ${Python_EXECUTABLE} -m pip install --no-build-isolation --no-cache-dir --user -e . )
      else()
        set( LIBRARY_PIP_INSTALL_CMD
          ${Python_EXECUTABLE} -m pip install --no-build-isolation --user -e . )
      endif()
    else()
      set( LIBRARY_PIP_BUILD_CMD
        ${Python_EXECUTABLE} setup.py build --build-base=${LIBRARY_PIP_BUILD_DIR} )
      if( VIAME_BUILD_NO_CACHE_DIR )
        set( LIBRARY_PIP_INSTALL_CMD
          ${Python_EXECUTABLE} -m pip install --no-cache-dir --user -e . )
      else()
        set( LIBRARY_PIP_INSTALL_CMD
          ${Python_EXECUTABLE} -m pip install --user -e . )
      endif()
    endif()
  else()
    if( "${LIB}" STREQUAL "mit-yolo" OR "${LIB}" STREQUAL "rf-detr" OR
        "${LIB}" STREQUAL "litdet" OR "${LIB}" STREQUAL "sam3" OR
        "${LIB}" STREQUAL "dino3" OR "${LIB}" STREQUAL "ptseformer" )
      # Use pip wheel for pyproject.toml-based packages
      # This avoids creating build directories in source tree
      # Must use --no-cache-dir to ensure wheel is written to --wheel-dir (not just cached)
      set( LIBRARY_PIP_BUILD_CMD
        ${Python_EXECUTABLE} -m pip wheel
          --no-build-isolation
          --no-deps
          --no-cache-dir
          --wheel-dir ${LIBRARY_PIP_BUILD_DIR}
          ${LIBRARY_LOCATION}
      )
    elseif( "${LIB}" STREQUAL "pytorch" OR "${LIB}" STREQUAL "mmcv" OR
            "${LIB}" STREQUAL "torchvision" )
      # Use pip wheel instead of setup.py bdist_wheel to avoid Windows cleanup
      # errors ("no such file or directory" when removing bdist temp directory)
      # Must use --no-cache-dir to ensure wheel is written to --wheel-dir (not just cached)
      #
      # --verbose because without it these three builds are invisible. pip
      # prints "Building wheel for torch (pyproject.toml): still running..."
      # and swallows everything else, so build_log.txt contains none of
      # torch's compile output and, more to the point, none of its CMake
      # configure summary -- the report naming USE_DISTRIBUTED, the parallel
      # backend, the BLAS choice and which OpenMP it found.
      #
      # Two bugs were undiagnosable because of that. The v0.23.5 binaries
      # shipped a torch_cpu.dll linking two OpenMP runtimes, which silently
      # corrupted every threaded CPU result above 32768 elements and trained
      # RF-DETR on blank images. And this build configured USE_DISTRIBUTED=1
      # with USE_GLOO=ON -- both are in torch's CMakeCache -- yet produced
      # two distributed objects, no c10d symbols in torch_python.dll, and
      # `torch.distributed.is_available()` False, so two GPUs still fall back
      # to one. Why is still open, and the next verbose log is what answers
      # it.
      #
      # The cost is log size; a miscompiled release costs more.
      set( LIBRARY_PIP_BUILD_CMD
        ${Python_EXECUTABLE} -m pip wheel
          --no-build-isolation
          --no-deps
          --no-cache-dir
          --verbose
          --wheel-dir ${LIBRARY_PIP_BUILD_DIR}
          ${LIBRARY_LOCATION}
      )
    else()
      set( LIBRARY_PIP_BUILD_CMD
        ${Python_EXECUTABLE} setup.py
          build --build-base=${LIBRARY_PIP_BUILD_DIR}
          build_ext
            --include-dirs=${VIAME_INSTALL_PREFIX}/include
            --library-dirs=${VIAME_INSTALL_PREFIX}/lib
          bdist_wheel -d ${LIBRARY_PIP_BUILD_DIR} )
    endif()
    # Wheel install is handled by the build script (custom_build_python_dep.cmake)
    # so it can pass FORCE_REINSTALL based on whether a rebuild occurred
    set( LIBRARY_PIP_INSTALL_CMD "" )
    set( USE_BUILD_SCRIPT_FOR_INSTALL TRUE )
  endif()

  # Convert install command and env vars to ----separated strings for the wrapper script
  if( USE_BUILD_SCRIPT_FOR_INSTALL )
    # Wheel install is handled by build script, use no-op for install step
    set( LIBRARY_PYTHON_INSTALL ${CMAKE_COMMAND} -E echo "Install handled by build step" )
  else()
    set( PYTORCH_INSTALL_ENV_VARS ${PYTORCH_ENV_VARS} "PYTORCH_BUILD_DIR=${LIBRARY_PIP_BUILD_DIR}" )
    string( REPLACE ";" "----" PYTORCH_INSTALL_CMD_STR "${LIBRARY_PIP_INSTALL_CMD}" )
    string( REPLACE ";" "----" PYTORCH_INSTALL_ENV_STR "${PYTORCH_INSTALL_ENV_VARS}" )

    set( LIBRARY_PYTHON_INSTALL
      ${CMAKE_COMMAND}
        -DCOMMAND_TO_RUN:STRING=${PYTORCH_INSTALL_CMD_STR}
        -DENV_VARS:STRING=${PYTORCH_INSTALL_ENV_STR}
        -DWORKING_DIR:PATH=${LIBRARY_LOCATION}
        -P ${VIAME_CMAKE_DIR}/run_python_command.cmake )
  endif()

  set( LIBRARY_PATCH_COMMAND "" )
  set( LIBRARY_DOWNLOAD_ARGS )
  set( PROJECT_DEPS fletch python-deps )

  # Every other package here comes down with the submodules; pytorch is cloned
  # on demand, so it needs a download step of its own
  if( "${LIB}" STREQUAL "pytorch" )
    set( LIBRARY_DOWNLOAD_ARGS DOWNLOAD_COMMAND ${PYTORCH_SOURCE_FETCH_COMMAND} )
    # libuv has to be installed before torch configures, or torch's probe
    # fails and it silently drops distributed. See the libuv project above.
    if( TARGET libuv )
      set( PROJECT_DEPS ${PROJECT_DEPS} libuv )
    endif()
  endif()

  if( NOT "${LIB}" STREQUAL "pytorch" )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch )
    if( VIAME_ENABLE_PYTORCH-VISION AND
        NOT "${LIB}" STREQUAL "torchvision" )
      set( PROJECT_DEPS ${PROJECT_DEPS} torchvision )
    endif()
  endif()

  if( "${LIB}" STREQUAL "pytorch" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/pytorch
      ${VIAME_PACKAGES_DIR}/pytorch )
  elseif( "${LIB}" STREQUAL "torch2rt" )
    set( PROJECT_DEPS fletch python-deps tensorrt )
  elseif( "${LIB}" STREQUAL "detectron2" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/detectron2
      ${VIAME_PACKAGES_DIR}/pytorch-libs/detectron2 )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "pyav" )
    # On Windows, FFmpeg puts .lib files in bin/ instead of lib/
    # Need to include both directories in library search path
    # Use separate --library-dirs flags to avoid semicolon escaping issues
    # with the ---- list separator mechanism used by ExternalProject_Add
    if( WIN32 )
      set( LIBRARY_PIP_BUILD_CMD
        ${Python_EXECUTABLE} setup.py
          build --build-base=${LIBRARY_PIP_BUILD_DIR}
          build_ext
            --include-dirs=${VIAME_INSTALL_PREFIX}/include
            --library-dirs=${VIAME_INSTALL_PREFIX}/lib
            --library-dirs=${VIAME_INSTALL_PREFIX}/bin
          bdist_wheel -d ${LIBRARY_PIP_BUILD_DIR} )
    endif()
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/pyav
      ${VIAME_PACKAGES_DIR}/python-utils/pyav )
  elseif( "${LIB}" STREQUAL "torchvideo" )
    set( PROJECT_DEPS ${PROJECT_DEPS} pyav )
  elseif( "${LIB}" STREQUAL "torchvision" )
  elseif( "${LIB}" STREQUAL "mmcv" )
  elseif( "${LIB}" STREQUAL "sam2" )
    if( WIN32 )
      set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${VIAME_PATCHES_DIR}/sam2
        ${VIAME_PACKAGES_DIR}/pytorch-libs/sam2 )
    endif()
  elseif( "${LIB}" STREQUAL "mmdetection" )
    set( PROJECT_DEPS ${PROJECT_DEPS} mmcv )
  elseif( "${LIB}" STREQUAL "mmdeploy" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/mmdeploy
      ${VIAME_PACKAGES_DIR}/pytorch-libs/mmdeploy )
    set( PROJECT_DEPS ${PROJECT_DEPS} mmdetection onnxruntimelibs )
  elseif( "${LIB}" STREQUAL "sam3" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/sam3
      ${VIAME_PACKAGES_DIR}/pytorch-libs/sam3 )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "foundation-stereo" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/foundation-stereo
      ${VIAME_PACKAGES_DIR}/pytorch-libs/foundation-stereo )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "dino3" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/dino3
      ${VIAME_PACKAGES_DIR}/pytorch-libs/dino3 )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "deimv2" )
    # Upstream ships no packaging; the patch's setup.py installs its "engine"
    # package as "deimv2", with the model configurations as deimv2.configs
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/deimv2
      ${VIAME_PACKAGES_DIR}/pytorch-libs/deimv2 )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "yolov" )
    # Pure-python setup.py: upstream's compiles a C++ COCO-eval op and pins
    # onnx-era requirements, neither of which the plugins use
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/yolov
      ${VIAME_PACKAGES_DIR}/pytorch-libs/yolov )
    set( PROJECT_DEPS ${PROJECT_DEPS} pytorch-libs-deps )
  elseif( "${LIB}" STREQUAL "ptseformer" )
    # Upstream ships no packaging; the patch adds a setup.py and nothing else
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/ptseformer
      ${VIAME_PACKAGES_DIR}/pytorch-libs/ptseformer )
  elseif( "${LIB}" STREQUAL "sleap-nn" )
    # Drops the unused 3.11 floor pip would enforce on the built wheel
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/sleap-nn
      ${VIAME_PACKAGES_DIR}/pytorch-libs/sleap-nn )
  elseif( "${LIB}" STREQUAL "darknet-to-pytorch-onnx" )
    set( LIBRARY_PATCH_COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${VIAME_PATCHES_DIR}/darknet-to-pytorch-onnx
      ${VIAME_PACKAGES_DIR}/pytorch-libs/darknet-to-pytorch-onnx )
  endif()

  # Use conditional build that checks source hash
  # This prevents unnecessary recompilation when source hasn't changed
  set( LIB_HASH_FILE ${VIAME_BUILD_PREFIX}/src/${LIB}-source-hash.txt )

  # Convert lists to ----separated strings for passing through ExternalProject_Add
  set( PYTORCH_ENV_VARS_WITH_BUILD_DIR ${PYTORCH_ENV_VARS} "PYTORCH_BUILD_DIR=${LIBRARY_PIP_BUILD_DIR}" )

  # Only the pytorch build itself needs its source dir on PYTHONPATH (for torchgen/tools).
  # Downstream libs must import torch from the installed site-packages.
  if( WIN32 AND VIAME_BUILD_PYTORCH_FROM_SOURCE AND "${LIB}" STREQUAL "pytorch" )
    list( FILTER PYTORCH_ENV_VARS_WITH_BUILD_DIR EXCLUDE REGEX "^PYTHONPATH=" )
    list( APPEND PYTORCH_ENV_VARS_WITH_BUILD_DIR "${PYTORCH_SOURCE_PYTHONPATH}" )
    # With the Ninja generator, INCLUDE/LIB are kept so that cl.exe can find
    # the host MSVC headers and libraries. The VS generator previously caused
    # DllMain failures (WinError 1114) due to how it handled mixed toolsets.
  endif()

  # Set SAM2_BUILD_CUDA based on whether CUDA is enabled
  if( "${LIB}" STREQUAL "sam2" )
    if( VIAME_ENABLE_CUDA )
      list( APPEND PYTORCH_ENV_VARS_WITH_BUILD_DIR "SAM2_BUILD_CUDA=1" )
      # On Windows, set CL environment variable to fix 'std' ambiguous symbol error
      # in PyTorch headers (compiled_autograd.h, tree_views.h) when compiling CUDA extensions
      # See: https://github.com/pytorch/pytorch/issues/166123
      if( WIN32 )
        list( APPEND PYTORCH_ENV_VARS_WITH_BUILD_DIR "CL=/permissive-" )
      endif()
    else()
      list( APPEND PYTORCH_ENV_VARS_WITH_BUILD_DIR "SAM2_BUILD_CUDA=0" )
    endif()
  endif()

  string( REPLACE ";" "----" PYTORCH_ENV_VARS_STR "${PYTORCH_ENV_VARS_WITH_BUILD_DIR}" )
  string( REPLACE ";" "----" LIBRARY_PIP_BUILD_CMD_STR "${LIBRARY_PIP_BUILD_CMD}" )

  set( CONDITIONAL_BUILD_CMD
    ${CMAKE_COMMAND}
      -DLIB_NAME=${LIB}
      -DLIB_SOURCE_DIR=${LIBRARY_LOCATION}
      -DHASH_FILE=${LIB_HASH_FILE}
      -DABI_TAG=torch${VIAME_PYTORCH_VERSION}
      -DWHEEL_DIR=${LIBRARY_PIP_BUILD_DIR}
      -DPYTHON_BUILD_CMD=${LIBRARY_PIP_BUILD_CMD_STR}
      -DENV_VARS:STRING=${PYTORCH_ENV_VARS_STR}
      -DWORKING_DIR:PATH=${LIBRARY_LOCATION} )

  # For wheel builds, have the build script also handle pip install
  if( USE_BUILD_SCRIPT_FOR_INSTALL )
    list( APPEND CONDITIONAL_BUILD_CMD
      -DPython_EXECUTABLE=${Python_EXECUTABLE}
      -DPIP_INSTALL_SCRIPT=${VIAME_CMAKE_DIR}/pip_install_with_lock.cmake
      -DNO_CACHE_DIR=${VIAME_BUILD_NO_CACHE_DIR} )
    if( "${LIB}" STREQUAL "sleap-nn" )
      list( APPEND CONDITIONAL_BUILD_CMD -DNO_DEPS=TRUE )
    endif()
  endif()

  # mmdeploy has additional C++ build steps
  set( LIBRARY_CONFIGURE_CMD "" )
  if( "${LIB}" STREQUAL "mmdeploy" )
    set( ONNXRUNTIME_DIR ${VIAME_PYTHON_PACKAGES}/onnxruntime/onnxruntimelibs )
    set( LIBRARY_CPP_BUILD_DIR ${LIBRARY_PIP_BUILD_DIR} )
    file( MAKE_DIRECTORY ${LIBRARY_CPP_BUILD_DIR} )

    set( LIBRARY_CPP_CONFIG
      ${CMAKE_COMMAND}
      -DMMDEPLOY_TARGET_BACKENDS=ort
      -DONNXRUNTIME_DIR=${ONNXRUNTIME_DIR}
      -S "${LIBRARY_LOCATION}"
      -B "${LIBRARY_CPP_BUILD_DIR}" )

    set( LIBRARY_CPP_BUILD ${CMAKE_COMMAND} --build "${LIBRARY_CPP_BUILD_DIR}" )
    set( LIBRARY_CPP_INSTALL ${CMAKE_COMMAND} --install "${LIBRARY_CPP_BUILD_DIR}" )
    if( (CMAKE_CONFIGURATION_TYPES STREQUAL "Release") OR (CMAKE_BUILD_TYPE STREQUAL "Release") )
      list( APPEND LIBRARY_CPP_BUILD --config Release )
      list( APPEND LIBRARY_CPP_INSTALL --config Release )
    endif()
    if( VIAME_BUILD_MAX_THREADS )
      list( APPEND LIBRARY_CPP_BUILD -j ${VIAME_BUILD_MAX_THREADS} )
    endif()

    # Convert C++ build/install commands to ----separated strings (like PYTHON_BUILD_CMD)
    string( REPLACE ";" "----" LIBRARY_CPP_BUILD_STR "${LIBRARY_CPP_BUILD}" )
    string( REPLACE ";" "----" LIBRARY_CPP_INSTALL_STR "${LIBRARY_CPP_INSTALL}" )

    list( APPEND CONDITIONAL_BUILD_CMD
      -DCPP_BUILD_CMD=${LIBRARY_CPP_BUILD_STR}
      -DCPP_INSTALL_CMD=${LIBRARY_CPP_INSTALL_STR} )

    set( LIBRARY_CONFIGURE_CMD ${LIBRARY_CPP_CONFIG} )
  endif()

  list( APPEND CONDITIONAL_BUILD_CMD -P ${VIAME_CMAKE_DIR}/custom_build_python_dep.cmake )

  ExternalProject_Add( ${LIB}
    DEPENDS ${PROJECT_DEPS}
    PREFIX ${VIAME_BUILD_PREFIX}
    SOURCE_DIR ${LIBRARY_LOCATION}
    BUILD_IN_SOURCE 1
    ${LIBRARY_DOWNLOAD_ARGS}
    PATCH_COMMAND ${LIBRARY_PATCH_COMMAND}
    CONFIGURE_COMMAND "${LIBRARY_CONFIGURE_CMD}"
    BUILD_COMMAND ${CONDITIONAL_BUILD_CMD}
    INSTALL_COMMAND ${LIBRARY_PYTHON_INSTALL}
    LIST_SEPARATOR "----" )

  if( "${LIB}" STREQUAL "pytorch" )
    # Re-run the fetch, and every step downstream of it, when the pin moves
    ExternalProject_Add_StepDependencies( ${LIB} download
      ${PYTORCH_SOURCE_REF_FILE} )

    # Has to come after the checkout exists, so it cannot live in the build
    # server scripts that run before configure
    ExternalProject_Add_Step( ${LIB} patch_nccl_symmem
      COMMAND ${CMAKE_COMMAND}
        -DPYTORCH_SOURCE_DIR=${LIBRARY_LOCATION}
        -P ${VIAME_CMAKE_DIR}/custom_patch_pytorch_nccl.cmake
      COMMENT "Disabling PyTorch NCCL symmetric-memory support"
      DEPENDEES patch
      DEPENDERS configure )
  endif()

  # CUDA 13's nvcc (cudafe++) mishandles a static_cast in the installed torch
  # ATen/core/List_inl.h header, breaking downstream CUDA extension builds such
  # as mmcv. Patch the header in place after install (idempotent).
  if( "${LIB}" STREQUAL "pytorch" AND VIAME_ENABLE_CUDA AND
      NOT CUDA_VERSION VERSION_LESS "13.0" )
    ExternalProject_Add_Step(${LIB}
      patch_list_inl_cuda13
      COMMAND ${CMAKE_COMMAND}
        -DTORCH_INCLUDE_DIR=${VIAME_PYTHON_PACKAGES}/torch/include
        -P ${VIAME_CMAKE_DIR}/custom_install_pytorch.cmake
      DEPENDEES install
      COMMENT "Patching torch List_inl.h for CUDA 13 nvcc compatibility" )
  endif()

  # On Windows, enable git long paths for PyTorch submodules to handle
  # composable_kernel files that exceed the 260-char MAX_PATH limit
  if( WIN32 AND "${LIB}" STREQUAL "pytorch" )
    ExternalProject_Add_Step(${LIB}
      git_longpaths
      COMMAND git config core.longpaths true
      WORKING_DIRECTORY ${LIBRARY_LOCATION}
      DEPENDEES patch
      DEPENDERS build
      COMMENT "Enabling git long paths for PyTorch submodules on Windows" )
  endif()

  # On Windows, copy runtime DLLs that torch depends on but doesn't bundle in the wheel.
  # libomp140.x86_64.dll (LLVM OpenMP runtime) is needed by torch_cpu.dll.
  # cupti64 (CUDA Profiling Tools) is in extras/CUPTI/lib64, not the main CUDA bin.
  if( WIN32 AND "${LIB}" STREQUAL "pytorch" )
    set( TORCH_LIB_DIR "${VIAME_PYTHON_PACKAGES}/torch/lib" )

    # Find and copy libomp140.x86_64.dll from the VS 2019 redistributable
    # (PyTorch uses VS 2019 internally with -openmp:experimental which links to LLVM OpenMP)
    set( VS2019_BASE "C:/Program Files (x86)/Microsoft Visual Studio/2019/Professional" )
    file( GLOB VS2019_REDIST_DIRS "${VS2019_BASE}/VC/Redist/MSVC/*/debug_nonredist/x64/Microsoft.VC142.OpenMP.LLVM" )
    if( VS2019_REDIST_DIRS )
      list( GET VS2019_REDIST_DIRS -1 VS2019_OMP_DIR )
      ExternalProject_Add_Step(${LIB}
        copy_libomp
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${VS2019_OMP_DIR}/libomp140.x86_64.dll" "${TORCH_LIB_DIR}/libomp140.x86_64.dll"
        DEPENDEES install
        COMMENT "Copying libomp140.x86_64.dll to torch/lib" )
    endif()

    # Copy CUPTI DLL to torch/lib for reliable loading
    if( VIAME_ENABLE_CUDA AND CUDA_TOOLKIT_ROOT_DIR )
      file( GLOB CUPTI_DLLS "${CUDA_TOOLKIT_ROOT_DIR}/extras/CUPTI/lib64/cupti64*.dll" )
      if( CUPTI_DLLS )
        list( GET CUPTI_DLLS 0 CUPTI_DLL )
        get_filename_component( CUPTI_DLL_NAME "${CUPTI_DLL}" NAME )
        ExternalProject_Add_Step(${LIB}
          copy_cupti
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CUPTI_DLL}" "${TORCH_LIB_DIR}/${CUPTI_DLL_NAME}"
          DEPENDEES install
          COMMENT "Copying ${CUPTI_DLL_NAME} to torch/lib" )
      endif()
    endif()
  endif()

  if( "${LIB}" STREQUAL "mmdeploy" )
    set( MMDEPLOY_INSTALL_DIR ${VIAME_PYTHON_INSTALL}/site-packages/mmdeploy )
    ExternalProject_Add_Step(${LIB}
      postinstall
      COMMAND ${CMAKE_COMMAND} -E copy_directory ${LIBRARY_LOCATION}/configs ${MMDEPLOY_INSTALL_DIR}/configs
      DEPENDEES install )
  endif()
endforeach()

set( VIAME_ARGS_pytorch
  -Dpytorch_DIR:PATH=${VIAME_BUILD_PREFIX}/src/pytorch-build
  )
