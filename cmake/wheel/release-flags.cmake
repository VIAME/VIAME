# What the published wheels can run, on every platform.
#
# Included by each platform's initial cache (release-linux.cmake,
# release-windows.cmake), which add the toolchain and CUDA settings. The aim
# is the desktop installers' capabilities without their user interfaces:
# every pipeline under configs/pipelines and configs/add-ons should find the
# processes and algorithms it names in a wheel built from this, so that an
# add-on pack fetched at runtime (`viame add-ons`) runs on what pip installed.
#
# Each option below is on because some pipeline names something only that
# option installs; the comment says which. The list was derived by staging
# configs/pipelines with each add-on laid over it, as an install does, and
# running `viame pipe-check` on every .pipe and .conf, then tracing each
# process and algorithm implementation back to the CMake condition that
# installs it.
#
# What it costs. In a wheel build VIAME_INSTALL_PYTHON_DEPS is off, so none of
# the third-party forks behind these options is built; a PyTorch option adds
# VIAME's own wrapper subpackage, and the pure-python forks with no usable
# wheel on any index (DEIMv2, DINOv3, LitDet, MIT-YOLO, SAM3, SLEAP-NN,
# FoundationStereo, imgaug) are vendored into `viame` beside it -- 4.4 MB of
# the compressed wheel between them. The C++ that is compiled for them is
# Darknet, SVM and the CUDA image kernels. What each family imports beyond
# the base requirements is an extra (cmake/wheel/extras.txt): `viame[sam3]`,
# `viame[all]`. mmcv and detectron2, which compile CUDA ops against the torch
# they run with, are neither vendored nor declared, so the MMDetection,
# Detectron2 and learn pipelines register here but need those installed.

# ---------------------------------------------------------------------------
# Native
# ---------------------------------------------------------------------------
set( VIAME_ENABLE_PYTHON              ON  CACHE BOOL "" )
# Darknet YOLO: arctic-seal, habcam and darknet add-ons -- 28 detector
# pipelines and 16 trainers.
set( VIAME_ENABLE_DARKNET             ON  CACHE BOOL "" )
# libsvm: the svm_refiner, the SVM trainer and the IQR process_query
# processes -- every query_*, index_* and *_svm pipeline.
set( VIAME_ENABLE_SVM                 ON  CACHE BOOL "" )

# ---------------------------------------------------------------------------
# Python, no framework
# ---------------------------------------------------------------------------
# onnx detector and refiner (35 core detector pipelines, habcam), Fast
# Foundation Stereo through onnxruntime (default-fish, fast-fdn-stereo, gfit)
# and convert_model_to_onnx.
set( VIAME_ENABLE_ONNX                ON  CACHE BOOL "" )
# colmap_registration: the sea-lion registration pipelines.
set( VIAME_ENABLE_COLMAP              ON  CACHE BOOL "" )

# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------
# By itself: SRNN, BoT-SORT and DeepSORT trackers and trainers, and the
# MINIMA-LoFTR matcher align-cameras runs.
set( VIAME_ENABLE_PYTORCH             ON  CACHE BOOL "" )
# pytorch_descriptors and pytorch_augmentation: every descriptor and query
# pipeline.
set( VIAME_ENABLE_PYTORCH-VISION      ON  CACHE BOOL "" )
# The detectors and trainers the pipelines name, one subpackage each.
set( VIAME_ENABLE_PYTORCH-RF-DETR     ON  CACHE BOOL "" )  # 62 pipelines
set( VIAME_ENABLE_PYTORCH-NETHARN     ON  CACHE BOOL "" )  # cfrnn, classifiers
set( VIAME_ENABLE_PYTORCH-MMDET       ON  CACHE BOOL "" )  # learn, habcam
set( VIAME_ENABLE_PYTORCH-ULTRALYTICS ON  CACHE BOOL "" )  # community-fish
set( VIAME_ENABLE_PYTORCH-HUGGINGFACE ON  CACHE BOOL "" )  # zero-shot
set( VIAME_ENABLE_PYTORCH-MIT-YOLO    ON  CACHE BOOL "" )  # train_detector_mit_yolo_*
set( VIAME_ENABLE_PYTORCH-DEIMV2      ON  CACHE BOOL "" )  # train_detector_deimv2_*
set( VIAME_ENABLE_PYTORCH-DETECTRON2  ON  CACHE BOOL "" )  # train_detector_detectron2_*
set( VIAME_ENABLE_PYTORCH-LITDET      ON  CACHE BOOL "" )  # train_detector_litdet_*
# Segmentation, tracking and keypoints.
set( VIAME_ENABLE_PYTORCH-SAM2        ON  CACHE BOOL "" )  # sam2, gfit, interactive
set( VIAME_ENABLE_PYTORCH-SAM3        ON  CACHE BOOL "" )  # sam3, text query
set( VIAME_ENABLE_PYTORCH-SIAMMASK    ON  CACHE BOOL "" )  # short-term tracker
set( VIAME_ENABLE_PYTORCH-SLEAP       ON  CACHE BOOL "" )  # head/tail keypoints
# Stereo: Foundation Stereo (fdn-stereo) and the DINO epipolar matcher that
# compute_measurements calls for `epipolar_descriptor_type dino` (dino3, gfit).
set( VIAME_ENABLE_PYTORCH-STEREO      ON  CACHE BOOL "" )
set( VIAME_ENABLE_PYTORCH-DINO3       ON  CACHE BOOL "" )
# The learn add-on: ReMax, MaskCut, CutLER. Forces DETECTRON2 and VIDEO on.
set( VIAME_ENABLE_PYTORCH-LEARN       ON  CACHE BOOL "" )
set( VIAME_ENABLE_PYTORCH-VIDEO       ON  CACHE BOOL "" )

# ---------------------------------------------------------------------------
# Off, and why
# ---------------------------------------------------------------------------
# No pipeline names an MDNet tracker or a Vertex AI process.
set( VIAME_ENABLE_PYTORCH-MDNET       OFF CACHE BOOL "" )
set( VIAME_ENABLE_VERTEX_AI           OFF CACHE BOOL "" )
# LightGlue only adds its pip packages; the learned matcher's code ships
# regardless, and registration falls back to SIFT where lightglue is absent.
set( VIAME_ENABLE_PYTORCH-LIGHTGLUE   OFF CACHE BOOL "" )
# One pipeline (database_apply_svm_models.pipe) reads a PostgreSQL index, and
# the plugin is its own library, lib/viame/viame_postgresql, which the wheel's
# contents do not take; the other index pipelines work without it.
set( VIAME_ENABLE_POSTGRESQL          OFF CACHE BOOL "" )
# SeaGIS StereoLib is proprietary and Windows-only; the five *_seagis
# pipelines are a desktop-installer feature.
set( VIAME_ENABLE_SEAGIS              OFF CACHE BOOL "" )

# A wheel declares its python dependencies rather than carrying them, and has
# no desktop GUI, bundled models, tests or docs.
set( VIAME_INSTALL_PYTHON_DEPS        OFF CACHE BOOL "" )
set( VIAME_ENABLE_DIVE                OFF CACHE BOOL "" )
set( VIAME_DOWNLOAD_MODELS            OFF CACHE BOOL "" )
set( VIAME_ENABLE_TESTS               OFF CACHE BOOL "" )
set( VIAME_ENABLE_DOCS                OFF CACHE BOOL "" )
