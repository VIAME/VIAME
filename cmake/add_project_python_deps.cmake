# ------------------------------------------------------------------------------------------------
# Python Dependency External Project
#
# Required symbols are:
#   VIAME_BUILD_PREFIX - where packages are built
#   VIAME_INSTALL_PREFIX - directory install target
#   VIAME_PACKAGES_DIR - location of git submodule packages
#   VIAME_ARGS_COMMON -
##

# ------------------------------ ADD ANY BASIC PYTHON DEPS HERE ----------------------------------
# Basic dependencies are installed jointly in one local pip installation call

# Core requirements used for building certain libraries
set( VIAME_PYTHON_BASIC_DEPS "ordered_set" "build" "cython" )

# Setuptools and wheel version constraints
if( WIN32 AND VIAME_ENABLE_PYTORCH-NETHARN AND VIAME_ENABLE_GDAL )
  # Legacy constraint for GDAL compatibility - use older wheel that works with old setuptools
  list( APPEND VIAME_PYTHON_BASIC_DEPS "setuptools==57.5.0" "wheel<0.45.0" )
else()
  # Require >=75.3.0 so setuptools has builtin bdist_wheel (added in 70.1.0);
  # without a lower bound, old pip may consider the system setuptools (e.g. 59.x)
  # as already satisfying the constraint and skip the upgrade.
  # Cap at <76 because 76.0 removed pkg_resources.get_distribution/DistributionNotFound
  # which breaks builds of imgaug, mmcv, and other third-party packages.
  list( APPEND VIAME_PYTHON_BASIC_DEPS "setuptools>=75.3.0,<76" "wheel>=0.45.0" )
endif()

# Numpy versioning
if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "numpy>=2.1.0,<=2.2.6" )
else()
  list( APPEND VIAME_PYTHON_BASIC_DEPS "numpy>=1.26.0,<=2.0.2" )
endif()

# Testing infrastructure
if( VIAME_ENABLE_TESTS )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "pytest" )
endif()

# For KWIVER v2.0
if( VIAME_ENABLE_KWIVER )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "pygccxml" "castxml" )
endif()

# For scoring and plotting
list( APPEND VIAME_PYTHON_BASIC_DEPS "kiwisolver" )
if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "matplotlib>=3.9.0,<=3.10.0" )
else()
  list( APPEND VIAME_PYTHON_BASIC_DEPS "matplotlib>=3.7.0,<=3.8.5" )
endif()

# Protobuf for siammask (if enabled)
if( VIAME_ENABLE_PYTORCH-SIAMMASK )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "protobuf" "yacs" "colorama" "tensorboardX" "einops" )
endif()

# For fusion classifier
list( APPEND VIAME_PYTHON_BASIC_DEPS "map_boxes" "ensemble_boxes" )

# Public Google Drive add-on downloads (also used by DIVE desktop).
if( Python_VERSION VERSION_GREATER_EQUAL "3.10" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "gdown>=6.1.0,<7" )
endif()

if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "llvmlite>=0.44.0" "numba>=0.61.0" )
else()
  list( APPEND VIAME_PYTHON_BASIC_DEPS "llvmlite>=0.43.0" "numba>=0.60.0" )
endif()

# For pytorch building
if( VIAME_BUILD_PYTORCH_FROM_SOURCE )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "typing-extensions" "bs4" )
endif()

# For mmdetection
if( VIAME_ENABLE_PYTORCH-MMDET )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "yapf" )
endif()

# For measurement scripts
if( VIAME_ENABLE_OPENCV OR VIAME_ENABLE_PYTORCH-SAM3 )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "tqdm" "scipy" )
endif()

if( VIAME_ENABLE_PYTORCH-SAM3 )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "decord" )
endif()

# For PostgreSQL database support (used by native ITQ indexer, etc.)
# TensorRT from NVIDIA's pip wheels, matched to the CUDA major. The full
# package carries the builder (~3.7 GB installed) so plugins can compile engines
# from ONNX on first use; VIAME_TENSORRT_RUNTIME_ONLY installs the lean runtime
# (~110 MB) that only runs engines shipped prebuilt (hardware/version
# compatible), e.g. in model add-ons.
if( VIAME_ENABLE_TENSORRT )
  if( VIAME_TENSORRT_RUNTIME_ONLY )
    list( APPEND VIAME_PYTHON_BASIC_DEPS
      "tensorrt_lean_cu${CUDA_VERSION_MAJOR}_libs==10.16.1.11"
      "tensorrt_lean_cu${CUDA_VERSION_MAJOR}_bindings==10.16.1.11" )
  else()
    list( APPEND VIAME_PYTHON_BASIC_DEPS "tensorrt-cu${CUDA_VERSION_MAJOR}==10.16.1.11" )
  endif()
endif()

if( VIAME_ENABLE_POSTGRESQL )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "psycopg2-binary" )
endif()

# For COLMAP structure-from-motion / 3D reconstruction (the 3d tool).
# pycolmap provides SfM + (CUDA) MVS. On CUDA builds we swap the CPU-only
# pycolmap wheel for pycolmap-cuda12, which ships GPU-accelerated feature
# extraction / matching / MVS. That wheel is installed individually (see the
# advanced deps below) with --no-deps so it uses the system CUDA 12.x runtime
# VIAME already builds against, rather than pulling its own packaged
# cuda-toolkit[cudart,curand] wheels.
#
# open3d is deliberately NOT shipped: it is only used for the final
# point-cloud / Poisson-mesh output of the 3d tool, and its Linux wheel
# is ~427 MB compressed (1.1 GB installed, bundling both CPU and CUDA builds
# of the library). The tool prints a clear pip-install hint when it is
# missing; "pip install open3d-cpu" (Linux) or "open3d" (other platforms)
# enables mesh output on demand.
if( VIAME_ENABLE_COLMAP )
  # pycolmap-cuda12 (below) publishes Linux-only wheels, so every other
  # platform gets the CPU wheel even on CUDA builds.
  if( NOT ( VIAME_ENABLE_CUDA AND UNIX ) )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "pycolmap" )
  endif()
endif()

# For LEARN models
if( VIAME_ENABLE_PYTORCH-LEARN )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "fsspec" "filelock" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "submitit" "scikit-learn" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "scipy" "termcolor" "addict" "yapf" )
endif()

if( VIAME_ENABLE_KEYPOINT )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "msgpack" )
endif()

if( VIAME_ENABLE_PYTORCH )
  # einops is required by the vendored MINIMA-LoFTR matcher, which
  # plugins/pytorch/CMakeLists.txt builds unconditionally under this option.
  # It is also listed under VIAME_ENABLE_PYTORCH-SIAMMASK above; pip dedupes.
  list( APPEND VIAME_PYTHON_BASIC_DEPS "wandb<=0.25.0" "einops" )
  if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "scikit-image>=0.24.0" )
  else()
    list( APPEND VIAME_PYTHON_BASIC_DEPS "scikit-image>=0.22.0,<=0.24.0" )
  endif()
endif()

if( VIAME_ENABLE_PYTORCH-MMDET OR VIAME_ENABLE_PYTORCH-NETHARN )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "scikit-build" )
endif()

if( VIAME_ENABLE_PYTORCH-NETHARN )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "scriptconfig" "kwconf" "parse" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "kwarray" "kwimage" "kwplot" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "astunparse" "pygtrie" "pyflakes" )
endif()

if( VIAME_ENABLE_OPENCV OR VIAME_ENABLE_PYTORCH-NETHARN OR
    VIAME_ENABLE_PYTORCH-MIT-YOLO OR VIAME_ENABLE_PYTORCH-ULTRALYTICS )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "ubelt" "ndsampler" "pygments" "kwutil" )

  if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "networkx>=3.4" "pandas>=2.2.0" )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "imageio>=2.36.0" )
  else()
    list( APPEND VIAME_PYTHON_BASIC_DEPS "networkx>=3.2,<=3.4" "pandas>=2.1.0,<=2.2.3" )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "imageio>=2.34.0" )
  endif()

  # Tracker trainers score candidate parameters with it (tracker_param_search),
  # and skip the search without it. It also uses pandas and scipy.
  list( APPEND VIAME_PYTHON_BASIC_DEPS "motmetrics==1.4.0" "xmltodict" )

  if( VIAME_ENABLE_PYTORCH-ULTRALYTICS )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "seaborn>=0.13.2" "py-cpuinfo" )
  endif()
endif()

if( VIAME_ENABLE_PYTORCH-MIT-YOLO )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "ruamel.yaml" )
endif()

if( VIAME_ENABLE_PYTORCH-DEIMV2 )
  # Imported at module level by the deimv2 package; onnx writes the exported model
  list( APPEND VIAME_PYTHON_BASIC_DEPS "faster-coco-eval" "tensorboard" "scipy" "pyyaml" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "safetensors" "onnx" )
endif()

if( VIAME_ENABLE_PYTORCH AND VIAME_BUILD_PYTORCH_FROM_SOURCE )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "pyyaml" )
endif()

if( VIAME_ENABLE_PYTORCH AND NOT VIAME_BUILD_PYTORCH_FROM_SOURCE )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "torch==${VIAME_PYTORCH_VERSION}" )
endif()

# RF-DETR 1.13 no longer imports transformers: its windowed DINOv2 backbone is self-contained,
# and every model size VIAME offers uses it. Only the HuggingFace plugin needs the pin now.
if( VIAME_ENABLE_PYTORCH-HUGGINGFACE )
  list( APPEND VIAME_PYTHON_BASIC_DEPS
    "transformers>=5.16.0,<5.18.0" "tokenizers>=0.23.1,<0.24.0" )
endif()

# RF-DETR reads DINOv2 weights off the Hub with these two when a base-size model is built
# without RF-DETR weights (how the detector rebuilds one before loading a checkpoint).
if( VIAME_ENABLE_PYTORCH-LEARN OR
    VIAME_ENABLE_PYTORCH-DETECTRON2 OR
    VIAME_ENABLE_PYTORCH-SAM3 OR
    VIAME_ENABLE_PYTORCH-STEREO OR
    VIAME_ENABLE_PYTORCH-RF-DETR )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "huggingface_hub" "safetensors" )
endif()

if( VIAME_ENABLE_ONNX )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "onnx<=1.18")  #keep old compatibility for TensorRT<10 https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#requirements
  list( APPEND VIAME_PYTHON_BASIC_DEPS "onnxscript" )  #https://github.com/pytorch/pytorch/issues/166352
  # onnxruntime 1.23.2 ships wheels for cp310 through cp313 only, so resolving
  # it under 3.14 fails outright with "No matching distribution found" -- the
  # requires_python metadata says >=3.10 and gives no hint, the ABI tags are
  # what run out. 1.24.1 is the first release carrying cp314 (and cp314t)
  # wheels, and it drops cp310, which VIAME still offers as a python choice.
  # So pin per interpreter rather than moving every build onto a new runtime.
  # Both onnxruntime and onnxruntime-gpu publish the same set of tags.
  if( Python_VERSION VERSION_GREATER_EQUAL "3.14" )
    set( VIAME_ONNXRUNTIME_PIN "==1.24.1" )
  else()
    set( VIAME_ONNXRUNTIME_PIN "==1.23.2" )
  endif()

  # Each onnxruntime-gpu wheel is built for one CUDA major and its CUDA
  # provider fails to load under any other, leaving inference on the CPU.
  # On PyPI, releases up to 1.26 are CUDA 12 builds and 1.27 on are CUDA 13
  # (1.27.0's [cuda] extra names a package that does not exist, so 1.28.0),
  # and every CUDA 13 release needs python 3.11 or later. CUDA 11 builds are
  # only on ORT's own feed. Where no GPU build fits, install the CPU package
  # rather than one whose GPU provider cannot load.
  set( VIAME_ONNXRUNTIME_PACKAGE "onnxruntime" )

  if( VIAME_ENABLE_CUDA )
    if( CUDA_VERSION_MAJOR EQUAL 12 )
      set( VIAME_ONNXRUNTIME_PACKAGE "onnxruntime-gpu" )
    elseif( CUDA_VERSION_MAJOR EQUAL 13 AND
            Python_VERSION VERSION_GREATER_EQUAL "3.11" )
      set( VIAME_ONNXRUNTIME_PACKAGE "onnxruntime-gpu" )
      set( VIAME_ONNXRUNTIME_PIN "==1.28.0" )
    elseif( CUDA_VERSION_MAJOR EQUAL 13 )
      message( WARNING "onnxruntime has no CUDA 13 build for python "
        "${Python_VERSION} (CUDA 13 builds need 3.11 or later); installing "
        "the CPU onnxruntime" )
    else()
      message( WARNING "onnxruntime-gpu on PyPI is built for CUDA 12 or 13, "
        "not ${CUDA_VERSION}; installing the CPU onnxruntime" )
    endif()
  endif()

  list( APPEND VIAME_PYTHON_BASIC_DEPS
    "${VIAME_ONNXRUNTIME_PACKAGE}${VIAME_ONNXRUNTIME_PIN}" )
endif()

if( VIAME_ENABLE_PYTORCH AND
    ( VIAME_ENABLE_PYTORCH-MMDET OR VIAME_ENABLE_PYTORCH-DETECTRON2 ) )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "pycocotools" )
endif()

if( VIAME_ENABLE_PYTORCH-RF-DETR )
  # rfdetr itself is installed with --no-deps, so its core requirements are named here.
  list( APPEND VIAME_PYTHON_BASIC_DEPS "tensorboard>=2.13.0" "pydantic>=2.0,<3"
    "pillow>=11.0" "requests" )
endif()

# For Vertex AI custom container support
if( VIAME_ENABLE_VERTEX_AI )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "flask>=2.3" "gunicorn>=21.2" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "google-cloud-storage>=2.10" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "google-cloud-aiplatform>=1.38" )
endif()

if( VIAME_ENABLE_TENSORFLOW )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "humanfriendly" )
  set( TF_ARGS "" )

  if( VIAME_TENSORFLOW_VERSION VERSION_LESS "2.0" )
    if( VIAME_ENABLE_CUDA )
      set( TF_ARGS "-gpu" )
    endif()
  else()
    if( NOT VIAME_ENABLE_CUDA )
      set( TF_ARGS "-cpu" )
    endif()
  endif()

  set( TF_ARGS "${TF_ARGS}==${VIAME_TENSORFLOW_VERSION}" )
  list( APPEND VIAME_PYTHON_BASIC_DEPS "tensorflow${TF_ARGS}" )
endif()

list( REMOVE_DUPLICATES VIAME_PYTHON_BASIC_DEPS )

# ------------------------------ TORCH-DEPENDENT PIP PACKAGES -------------------------------------
# These packages require torch to be installed first (installed in add_project_pytorch.cmake)

set( VIAME_PYTHON_DEPS_REQ_TORCH "" )

if( VIAME_ENABLE_PYTORCH-NETHARN )
  # torch_liberator and liberator are vendored under
  # plugins/pytorch/netharn (installed as viame.pytorch.netharn.*), so neither
  # is pip installed. Their third-party imports are already declared above:
  # astunparse, pygtrie and pyflakes in VIAME_PYTHON_BASIC_DEPS, alongside
  # ubelt, kwarray and rich.
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH
    "networkx-algo-common-subtree>=0.2.0" "colormath" )
endif()

if( VIAME_ENABLE_PYTORCH-ULTRALYTICS )
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH "ultralytics<=8.4.17" )
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH "ultralytics_thop==2.0.18" )
endif()

# kwcoco is a basic dependency, not a torch one: the COCO readers and writers
# in plugins/core use it and are built without torch. It is no longer used for
# scoring -- viame score computes every metric in C++. Formerly:
# its eval command, and adding it to the torch-only list left it uninstalled in
# any build with PyTorch disabled
if( VIAME_ENABLE_OPENCV OR VIAME_ENABLE_PYTORCH-NETHARN OR
    VIAME_ENABLE_PYTORCH-MIT-YOLO OR VIAME_ENABLE_PYTORCH-ULTRALYTICS )
  if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
    list( APPEND VIAME_PYTHON_BASIC_DEPS "kwcoco>=0.8.5" )
  else()
    list( APPEND VIAME_PYTHON_BASIC_DEPS "kwcoco>=0.8.0" )
  endif()
endif()

if( VIAME_ENABLE_PYTORCH-LEARN OR
    VIAME_ENABLE_PYTORCH-DETECTRON2 OR
    VIAME_ENABLE_PYTORCH-SAM3 OR
    VIAME_ENABLE_PYTORCH-STEREO )
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH "timm" )
endif()

if( VIAME_ENABLE_PYTORCH-RF-DETR )
  # albumentations builds RF-DETR's resize to the configured training resolution, not just its
  # augmentations; without it the transform pipeline silently yields zero transforms and the model
  # trains on natively-sized chips that inference never reproduces.
  #
  # This list is pip-installed with --no-deps (see add_project_pytorch.cmake), so transitive
  # dependencies must be named here. albumentations pins albucore exactly, and albucore in turn
  # needs simsimd/stringzilla; pip cannot enforce that pin under --no-deps, so both versions are
  # pinned together and must be bumped together. opencv-python-headless is deliberately omitted:
  # cv2 comes from the fletch OpenCV build, which registers itself under that distribution name
  # (see custom_install_fletch.cmake).
  #
  # RF-DETR 1.13 evaluates with vernier by default (which needs pyarrow) and keeps hotcoco,
  # ultrafast-pycocotools and faster-coco-eval as selectable backends; it decodes training JPEGs
  # with simplejpeg and matches with torch-hungarian, which falls back to SciPy off its fast path.
  # supervision is capped below 0.33: 0.33 needs pyDeprecate>=0.14 (deprecated(message_template=))
  # while RF-DETR 1.13 pins pyDeprecate<0.10, and under --no-deps pip installs both regardless,
  # so supervision fails on import. Raise the cap together with RF-DETR's pyDeprecate range.
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH "supervision>=0.29.0,<0.33" "av>=14.2" "defusedxml>=0.7.1"
    "pyDeprecate>=0.9,<0.10" "faster-coco-eval>=1.7.2" "hotcoco>=1.2.1,<1.3"
    "ultrafast-pycocotools>=0.1.13,<0.2" "vernier>=0.6.0,<0.7" "pyarrow>=15"
    "simplejpeg>=1.9,<2" "torch-hungarian>=0.1.0,<0.2.0" "albumentations==2.0.8" "albucore==0.0.24"
    "simsimd>=5.9.2" "stringzilla>=3.10.4" "pytorch_lightning>=2.6,<3,!=2.6.2,!=2.6.3"
    "lightning-utilities>=0.10.0" "torchmetrics>=1.8.2,<1.9.0" "pycocotools" "scipy" "fsspec"
    "pyyaml" "packaging" "typing-extensions" "tqdm" )
endif()

# LitDet's wheel is built with --no-deps (see add_project_pytorch.cmake), so its runtime
# dependencies are named here. hydra-colorlog is required by LitDet's default Hydra config, which
# selects the colorlog job logging; training cannot start without it. The Lightning range matches
# RF-DETR's so both trainers can share one install.
if( VIAME_ENABLE_PYTORCH-LITDET )
  list( APPEND VIAME_PYTHON_BASIC_DEPS
    "hydra-core>=1.3" "hydra-colorlog>=1.2" "omegaconf" "rich" "matplotlib" )
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH
    "lightning>=2.6,<3,!=2.6.2,!=2.6.3"
    "pytorch_lightning>=2.6,<3,!=2.6.2,!=2.6.3"
    "lightning-utilities>=0.10.0" "torchmetrics>=1.2" "pycocotools" "fsspec" "pyyaml"
    "packaging" "typing-extensions" "tqdm" )
endif()

# SLEAP-NN's training/inference runtime. Notebook applications are not needed by
# the wrappers. OpenCV is supplied by fletch; do not install a competing wheel.
if( VIAME_ENABLE_PYTORCH-SLEAP )
  list( APPEND VIAME_PYTHON_BASIC_DEPS
    "setuptools-scm" "sleap-io>=0.9.2,<0.10.0" "skia-python>=87.0,<=138.0"
    "jsonpickle" "scipy" "attrs" "omegaconf" "wandb<=0.25.0" "matplotlib"
    "seaborn" "rich" "textual>=0.40.0" "loguru" "psutil" "scikit-image"
    "hydra-core" "pyzmq" "rich-click>=1.9.5" "pykalman>=0.11.0" )
  list( APPEND VIAME_PYTHON_DEPS_REQ_TORCH
    "lightning>=2.6,<3,!=2.6.2,!=2.6.3"
    "pytorch_lightning>=2.6,<3,!=2.6.2,!=2.6.3"
    "lightning-utilities>=0.10.0" "torchmetrics>=1.2" "fsspec" "pyyaml"
    "packaging" "typing-extensions" "tqdm" )
endif()

# ------------------------------ ADD ANY ADV PYTHON DEPS HERE ------------------------------------
# Advanced python dependencies are installed individually due to special reqs

list( APPEND VIAME_PYTHON_ADV_DEPS python-deps )
set( VIAME_PYTHON_ADV_DEP_CMDS "custom-install" )

# CUDA-enabled COLMAP python bindings (GPU SfM / SIFT / MVS). Installed
# individually with --no-deps so it links the system CUDA 12.x runtime
# (libcudart.so.12 / libcurand.so.10) that VIAME already builds against, instead
# of pulling packaged cuda-toolkit[cudart,curand] wheels. numpy is provided by
# the basic deps above (this project depends on python-deps).
if( VIAME_ENABLE_COLMAP AND VIAME_ENABLE_CUDA AND UNIX )
  list( APPEND VIAME_PYTHON_ADV_DEPS pycolmap-cuda12 )
  list( APPEND VIAME_PYTHON_ADV_DEP_CMDS "pycolmap-cuda12 --no-deps" )
endif()

if( VIAME_ENABLE_KEYPOINT )
  list( APPEND VIAME_PYTHON_ADV_DEPS wxPython )

  # wxPython 4.2.2+ required for Python 3.12/3.13 support
  if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
    set( WX_VERSION "4.2.2" )
  else()
    set( WX_VERSION "4.2.1" )
  endif()

  list( APPEND VIAME_PYTHON_ADV_DEP_CMDS "wxPython>=${WX_VERSION}" )
endif()

if( VIAME_ENABLE_PYTORCH )
  if( VIAME_ENABLE_CUDA )
    # Chosen in CMakeLists.txt, the newest index the local CUDA can run.
    # From-source torch builds leave it empty; their torchvision wheel, if
    # any, comes from the index named for the local CUDA.
    if( VIAME_TORCH_CUDA_INDEX )
      set( TORCH_CUDA_VER_STR "${VIAME_TORCH_CUDA_INDEX}" )
    else()
      set( TORCH_CUDA_VER_STR "cu${CUDA_VERSION_MAJOR}${CUDA_VERSION_MINOR}" )
    endif()
  else()
    set( TORCH_CUDA_VER_STR "cpu" )
  endif()
  set( PYTORCH_ARCHIVE "https://download.pytorch.org/whl/${TORCH_CUDA_VER_STR}" )
endif()

if( VIAME_ENABLE_PYTORCH AND
    ( NOT VIAME_BUILD_PYTORCH_FROM_SOURCE OR
      ( VIAME_ENABLE_PYTORCH-VISION AND NOT VIAME_BUILD_TORCHVISION_FROM_SOURCE ) ) )

  set( TORCH_URL_CMD "--extra-index-url ${PYTORCH_ARCHIVE}" )

  if( NOT VIAME_BUILD_PYTORCH_FROM_SOURCE )
    set( PYTORCH_CMD "torch==${VIAME_PYTORCH_VERSION}" )

    list( APPEND VIAME_PYTHON_ADV_DEPS pytorch )
    list( APPEND VIAME_PYTHON_ADV_DEP_CMDS "${PYTORCH_CMD} ${TORCH_URL_CMD}" )
  endif()

  if( VIAME_ENABLE_PYTORCH-VISION AND NOT VIAME_BUILD_TORCHVISION_FROM_SOURCE )
    if( VIAME_PYTORCH_VERSION VERSION_EQUAL "2.12.1" )
      set( TORCHVISION_CMD "torchvision==0.27.1" )
    elseif( VIAME_PYTORCH_VERSION VERSION_EQUAL "2.7.1" )
      set( TORCHVISION_CMD "torchvision==0.22.1" )
    elseif( VIAME_PYTORCH_VERSION VERSION_EQUAL "1.13.1" )
      set( TORCHVISION_CMD "torchvision==0.13.0" )
    else()
      message( FATAL_ERROR "Unknown PyTorch version, unable to select the "
        "corresponding TorchVision wheel to use" )
    endif()

    list( APPEND VIAME_PYTHON_ADV_DEPS torchvision )
    list( APPEND VIAME_PYTHON_ADV_DEP_CMDS "${TORCHVISION_CMD} ${TORCH_URL_CMD}" )
  endif()
endif()

# ALIKED keypoints and the LightGlue matcher, an optional source of matches for
# survey registration (plugins/opencv/registration_learned.py). LightGlue is
# Apache-2.0, its ALIKED code BSD-3-Clause and kornia Apache-2.0. LightGlue has
# no PyPI release, so it is pinned to a commit. Installed with --no-deps: its
# own requirements name opencv-python, which would replace the OpenCV this
# build provides. The two sets of weights are fetched by torch.hub on first use.
if( VIAME_ENABLE_PYTORCH AND VIAME_ENABLE_PYTORCH-LIGHTGLUE )
  list( APPEND VIAME_PYTHON_ADV_DEPS lightglue )
  list( APPEND VIAME_PYTHON_ADV_DEP_CMDS
    "git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73 kornia==0.8.2 kornia_rs==0.2.0 --no-deps" )
endif()


# ------------------------------------- INSTALL ROUTINES -----------------------------------------

set( VIAME_PYTHON_DEPS_DEPS fletch )

list( LENGTH VIAME_PYTHON_ADV_DEPS DEP_COUNT )
math( EXPR DEP_COUNT "${DEP_COUNT} - 1" )

foreach( ID RANGE ${DEP_COUNT} )

  list( GET VIAME_PYTHON_ADV_DEPS ${ID} DEP )

  set( VIAME_PROJECT_LIST ${VIAME_PROJECT_LIST} ${DEP} )

  if( "${DEP}" STREQUAL "python-deps" )
    set( PYTHON_LIB_DEPS ${VIAME_PYTHON_DEPS_DEPS} )
    set( CMD ${VIAME_PYTHON_BASIC_DEPS} )
    # Add PyTorch extra index URL for basic deps that include torch
    if( VIAME_ENABLE_PYTORCH AND NOT VIAME_BUILD_PYTORCH_FROM_SOURCE )
      set( PYTHON_DEP_EXTRA_INDEX "--extra-index-url" "${PYTORCH_ARCHIVE}" )
    else()
      set( PYTHON_DEP_EXTRA_INDEX "" )
    endif()
  else()
    set( PYTHON_LIB_DEPS ${VIAME_PYTHON_DEPS_DEPS} python-deps )
    list( GET VIAME_PYTHON_ADV_DEP_CMDS ${ID} CMD )
    set( PYTHON_DEP_EXTRA_INDEX "" )
  endif()

  set( PYTHON_DEP_PIP_CMD pip install --user ${PYTHON_DEP_EXTRA_INDEX} ${CMD} )
  if( VIAME_BUILD_NO_CACHE_DIR )
    set( PYTHON_DEP_PIP_CMD pip install --user --no-cache-dir
         ${PYTHON_DEP_EXTRA_INDEX} ${CMD} )
  endif()
  string( REPLACE " " ";" PYTHON_DEP_PIP_CMD "${PYTHON_DEP_PIP_CMD}" )

  # Build the full command list and convert to ----separated string
  set( PYTHON_DEP_FULL_CMD ${Python_EXECUTABLE} -m ${PYTHON_DEP_PIP_CMD} )
  string( REPLACE ";" "----" PYTHON_DEP_CMD_STR "${PYTHON_DEP_FULL_CMD}" )
  string( REPLACE ";" "----" PYTHON_DEP_ENV_STR "${PYTHON_DEP_ENV_VARS}" )

  # Cleared each iteration so a target without a hash gate cannot inherit the
  # previous target's hash file below.
  set( _HASH_FILE "" )

  # Use custom pip check script to avoid re-running pip on every build
  if( "${DEP}" STREQUAL "python-deps" )
    # Hash the dependency list to detect changes
    string( REPLACE ";" "," _HASH_INPUT "${VIAME_PYTHON_BASIC_DEPS}" )
    set( _HASH_FILE "${VIAME_BUILD_PREFIX}/src/python-deps-hash.txt" )

    set( PYTHON_DEP_BUILD
      ${CMAKE_COMMAND}
        -DHASH_INPUT:STRING=${_HASH_INPUT}
        -DHASH_FILE:PATH=${_HASH_FILE}
        -DPIP_INSTALL_CMD:STRING=${PYTHON_DEP_CMD_STR}
        -DENV_VARS:STRING=${PYTHON_DEP_ENV_STR}
        -P ${VIAME_CMAKE_DIR}/custom_pip_check_install.cmake
      )
  elseif( "${DEP}" STREQUAL "pytorch" OR "${DEP}" STREQUAL "torchvision" )
    # Hash the package version to detect changes (includes extra-index-url in CMD)
    set( _HASH_FILE "${VIAME_BUILD_PREFIX}/src/${DEP}-hash.txt" )

    set( PYTHON_DEP_BUILD
      ${CMAKE_COMMAND}
        -DPKG_NAME:STRING=${DEP}
        -DHASH_INPUT:STRING=${CMD}
        -DHASH_FILE:PATH=${_HASH_FILE}
        -DPIP_INSTALL_CMD:STRING=${PYTHON_DEP_CMD_STR}
        -DENV_VARS:STRING=${PYTHON_DEP_ENV_STR}
        -P ${VIAME_CMAKE_DIR}/custom_pip_check_install.cmake
      )
  else()
    set( PYTHON_DEP_BUILD
      ${CMAKE_COMMAND}
        -DCOMMAND_TO_RUN:STRING=${PYTHON_DEP_CMD_STR}
        -DENV_VARS:STRING=${PYTHON_DEP_ENV_STR}
        -P ${VIAME_CMAKE_DIR}/run_python_command.cmake
      )
  endif()

  if( "${DEP}" STREQUAL "pytorch" )
    set( PYTHON_DEP_INSTALL ${CMAKE_COMMAND}
      -DVIAME_PYTHON_BASE:PATH=${VIAME_PYTHON_INSTALL}
      -DVIAME_PATCH_DIR:PATH=${VIAME_SOURCE_DIR}/packages/patches
      -DVIAME_PYTORCH_VERSION:STRING=${VIAME_PYTORCH_VERSION}
      -P ${VIAME_SOURCE_DIR}/cmake/custom_install_pytorch.cmake )
  elseif( "${DEP}" STREQUAL "python-deps" AND WIN32 )
    # Apply the transformers distributed-guard patch after the basic deps
    # (which include transformers) are pip-installed. Only needed on Windows,
    # whose torch build lacks distributed support (no torch._C._distributed_c10d);
    # Linux torch ships distributed, so the guards are unnecessary there. The
    # script no-ops when transformers is absent or already patched.
    set( PYTHON_DEP_INSTALL ${CMAKE_COMMAND}
      -DVIAME_PYTHON_BASE:PATH=${VIAME_PYTHON_INSTALL}
      -P ${VIAME_SOURCE_DIR}/cmake/custom_install_transformers.cmake )
  else()
    set( PYTHON_DEP_INSTALL "" )
  endif()

  ExternalProject_Add( ${DEP}
    DEPENDS ${PYTHON_LIB_DEPS}
    PREFIX ${VIAME_BUILD_PREFIX}
    SOURCE_DIR ${VIAME_CMAKE_DIR}
    USES_TERMINAL_BUILD 1
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ${PYTHON_DEP_BUILD}
    INSTALL_COMMAND "${PYTHON_DEP_INSTALL}"
    INSTALL_DIR ${VIAME_INSTALL_PREFIX}
    LIST_SEPARATOR "----"
    )

  # `make clean` removes the ExternalProject stamps, so the build step runs
  # again -- but custom_pip_check_install.cmake then finds an unchanged hash
  # and skips the install, which makes `make clean <dep>` a no-op. Tie the hash
  # file to the target so clean removes it too and the next build reinstalls.
  if( _HASH_FILE )
    set_property( TARGET ${DEP} APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${_HASH_FILE}" )
  endif()
endforeach()

