# The configuration of the published win_amd64 wheels.
#
# An initial cache (`cmake -C`) that build_matrix.ps1 loads by default, so
# running that script is building the release rather than something near it.
# These values were read back out of the CMakeCache.txt of the trees that
# built viame 0.23.5 for Windows -- the wheels on PyPI are byte-identical to
# the ones those trees produced -- and each one differs from what a bare
# configure would choose. Change one here, not on a command line, or the next
# release stops being reproducible.
#
# The toolchain is part of the recipe and is not a cache value; build_matrix.ps1
# sets it up and refuses to run without it:
#
#   CUDA toolkit   12.8    (CUDA_PATH_V12_8)
#   MSVC toolset   14.50   (VS 2026, vcvarsall -vcvars_ver=14.50)
#   generator      Ninja
#
# The interpreters are the python-build-standalone pins in
# cmake/viame_python_standalone.cmake.

# CUDA 12, not 13: 13 dropped Pascal and Volta, and these are the only Windows
# wheels. The architectures are written out rather than left to the fallback
# in viame_dependencies.cmake, which would add 61 and 89.
set( VIAME_ENABLE_CUDA          ON                   CACHE BOOL   "" )
set( VIAME_ENABLE_CUDNN         ON                   CACHE BOOL   "" )
set( VIAME_ENABLE_CUDA_KERNELS  ON                   CACHE BOOL   "" )
set( CMAKE_CUDA_ARCHITECTURES   "60;70;75;80;86;90"  CACHE STRING "" )

# The wheel's CUDA variant, and no local version. Left to the default a CUDA
# 12 wheel is `+cu12`, which PyPI refuses; the win_amd64 tag already keeps it
# apart from the manylinux cu13 wheels.
set( VIAME_WHEEL_CUDA_MAJOR     12                   CACHE STRING "" )
set( VIAME_WHEEL_LOCAL_VERSION  ""                   CACHE STRING "" )

set( VIAME_ENABLE_COLMAP        ON                   CACHE BOOL   "" )

# A wheel declares its python dependencies rather than carrying them, and has
# no desktop GUI or bundled models.
set( VIAME_INSTALL_PYTHON_DEPS  OFF                  CACHE BOOL   "" )
set( VIAME_ENABLE_DIVE          OFF                  CACHE BOOL   "" )
set( VIAME_DOWNLOAD_MODELS      OFF                  CACHE BOOL   "" )

# Only to pass the torch/CUDA check in viame_dependencies.cmake, which accepts
# the default torch on CUDA 12.6 or 13.x but not 12.8. With the python
# dependencies off, no torch is installed or built against; the torch range
# the wheel declares comes from requirements-cu12.txt.
set( VIAME_PYTORCH_VERSION      2.9.1                CACHE STRING "" )
