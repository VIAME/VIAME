# The configuration of the published manylinux_2_35_x86_64 wheels.
#
# An initial cache (`cmake -C`) that build_matrix.sh loads by default, so
# running that script is building the release rather than something near it.
# What the wheel can run is release-flags.cmake, shared with Windows; this
# file adds what is particular to Linux. Change a value in one of the two, not
# on a command line, or the next release stops being reproducible.
#
# The toolchain is part of the recipe and is not a cache value; build_matrix.sh
# names it and refuses to run without it:
#
#   CUDA toolkit   13.0    (--cuda-root, default /usr/local/cuda-13.0)
#   cuDNN          9       (--cudnn-root: the nvidia-cudnn-cu13 pip package's
#                           nvidia/cudnn directory, or a system install)
#
# The interpreters are the python-build-standalone pins in
# cmake/viame_python_standalone.cmake.

# CUDA 13, the cu13 default variant: it declares no nvidia-* packages and
# takes the CUDA runtime from torch's. The architectures are what 0.23.5 was
# built for -- read from its libviame with cuobjdump, SASS and PTX for each --
# written out so a change to the fallback in viame_dependencies.cmake does not
# silently change the release.
set( VIAME_ENABLE_CUDA          ON                   CACHE BOOL   "" )
set( VIAME_ENABLE_CUDNN         ON                   CACHE BOOL   "" )
set( VIAME_ENABLE_CUDA_KERNELS  ON                   CACHE BOOL   "" )
set( CMAKE_CUDA_ARCHITECTURES   "75;80;86;89;90"     CACHE STRING "" )

include( "${CMAKE_CURRENT_LIST_DIR}/release-flags.cmake" )
