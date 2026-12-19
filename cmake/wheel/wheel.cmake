###
# The `wheel` target
#
# Packs an already-installed VIAME into a PEP 427 wheel. It is deliberately
# *not* part of `all`, and it does not build or install anything itself: a
# wheel is made from an install prefix, and making the target depend on the
# install would mean a `make wheel` that quietly reinstalls over a prefix the
# user may be running from.
#
#   make install
#   make wheel
#
# What goes in is `cmake/wheel/contents.txt`, which is this branch's half of
# the arrangement; `build_wheel.py` is shared with the other branches and
# knows nothing about either layout. See the header of each.
##

option( VIAME_ENABLE_WHEEL "Add the `wheel` target" ON )

if( NOT VIAME_ENABLE_WHEEL )
  return()
endif()

set( VIAME_WHEEL_DIR "${CMAKE_CURRENT_LIST_DIR}" )

# The wheel's version comes from the top of RELEASE_NOTES.md, which is where
# releases are actually numbered; `VIAME_VERSION` has not tracked it.
file( STRINGS "${CMAKE_SOURCE_DIR}/RELEASE_NOTES.md" _release_head LIMIT_COUNT 1 )
if( _release_head MATCHES "v?([0-9]+\\.[0-9]+\\.[0-9]+)" )
  set( VIAME_RELEASE_VERSION "${CMAKE_MATCH_1}" )
else()
  message( FATAL_ERROR
    "Could not read a version from the first line of RELEASE_NOTES.md: "
    "'${_release_head}'" )
endif()

if( NOT DEFINED VIAME_WHEEL_VERSION )
  # RELEASE_NOTES.md is the release record, so its number is the version.
  # `VIAME_WHEEL_VERSION` can still be set to add a `.dev0` or similar for a
  # build that should not claim to be the release.
  set( VIAME_WHEEL_VERSION "${VIAME_RELEASE_VERSION}" )
endif()

# Which contents file describes this install. The layouts differ enough --
# `Lib/site-packages` against `lib/python3.X/site-packages`, `.dll` against
# `.so` -- that one file cannot serve both, and a file for the wrong platform
# matches nothing and fails the build rather than shipping an empty wheel.
if( WIN32 )
  set( VIAME_WHEEL_CONTENTS "${VIAME_WHEEL_DIR}/contents-windows.txt" )
else()
  set( VIAME_WHEEL_CONTENTS "${VIAME_WHEEL_DIR}/contents.txt" )
endif()

set( VIAME_WHEEL_OUTPUT_DIR "${CMAKE_BINARY_DIR}/wheel"
     CACHE PATH "Where `make wheel` writes the .whl" )

# The CUDA variant, read from the toolkit this build used. It decides the
# nvidia wheel layout the RUNPATH targets, which requirements-cu* is layered
# on, and what `VIAME_WHEEL_LOCAL_VERSION` defaults to. cu13 is the default
# and unmarked; cu12 is for the Pascal and Volta hardware CUDA 13 dropped.
if( VIAME_ENABLE_CUDA AND CMAKE_CUDA_COMPILER AND NOT DEFINED VIAME_WHEEL_CUDA_MAJOR )
  if( CUDA_VERSION_MAJOR )
    set( VIAME_WHEEL_CUDA_MAJOR "${CUDA_VERSION_MAJOR}" )
  elseif( CUDAToolkit_VERSION_MAJOR )
    set( VIAME_WHEEL_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}" )
  endif()
endif()

set( _wheel_variant_args )
set( _wheel_variant_requires )
if( VIAME_WHEEL_CUDA_MAJOR )
  set( _variant_file
       "${VIAME_WHEEL_DIR}/requirements-cu${VIAME_WHEEL_CUDA_MAJOR}.txt" )
  if( NOT EXISTS "${_variant_file}" )
    message( FATAL_ERROR
      "No wheel requirements for CUDA ${VIAME_WHEEL_CUDA_MAJOR}. Add "
      "cmake/wheel/requirements-cu${VIAME_WHEEL_CUDA_MAJOR}.txt and a layout "
      "in CUDA_WHEEL_DIRS in build_wheel.py." )
  endif()
  list( APPEND _wheel_variant_args --cuda-major "${VIAME_WHEEL_CUDA_MAJOR}" )
  list( APPEND _wheel_variant_requires --requires-from "${_variant_file}" )

  # A local version exists to keep two CUDA builds of one VIAME version
  # apart on the same index. Where the platform tag already does that --
  # a win_amd64 cu12 wheel and a manylinux cu13 wheel cannot be mistaken for
  # each other -- it is redundant, and it is not free: PyPI refuses any wheel
  # that carries one, so marking a wheel this way is choosing to host it
  # yourself. Empty for anything going to PyPI.
  if( NOT VIAME_WHEEL_CUDA_MAJOR EQUAL 13 )
    set( _wheel_local_default "cu${VIAME_WHEEL_CUDA_MAJOR}" )
  else()
    set( _wheel_local_default "" )
  endif()

  set( VIAME_WHEEL_LOCAL_VERSION "${_wheel_local_default}" CACHE STRING
       "PEP 440 local version for the wheel, or empty for none" )

  if( VIAME_WHEEL_LOCAL_VERSION )
    list( APPEND _wheel_variant_args
          --local-version "${VIAME_WHEEL_LOCAL_VERSION}" )
  endif()

  if( VIAME_WHEEL_LOCAL_VERSION )
    message( STATUS "  wheel: CUDA ${VIAME_WHEEL_CUDA_MAJOR}, "
             "local version +${VIAME_WHEEL_LOCAL_VERSION} (not for PyPI)" )
  else()
    message( STATUS "  wheel: CUDA ${VIAME_WHEEL_CUDA_MAJOR}, no local version" )
  endif()
endif()

# The interpreter the extension modules were built against decides the wheel's
# tag, so ask the build's python rather than whatever is first on PATH.
if( DEFINED PYTHON_EXECUTABLE )
  set( _viame_wheel_python "${PYTHON_EXECUTABLE}" )
elseif( DEFINED Python_EXECUTABLE )
  set( _viame_wheel_python "${Python_EXECUTABLE}" )
else()
  set( _viame_wheel_python "python3" )
endif()

# The default configs are selected from the install rather than listed by
# hand: which pipelines need no model is a property of the configs, and a
# hand-kept list would drift from them. Nothing from `configs/add-ons/` is
# ever selected -- add-on packs are model distributions, fetched at runtime.
set( VIAME_WHEEL_DEFAULT_CONFIGS
     "${VIAME_WHEEL_OUTPUT_DIR}/default-configs.txt" )

add_custom_target( wheel
  COMMAND "${_viame_wheel_python}"
          "${VIAME_WHEEL_DIR}/select_default_configs.py"
          --prefix "${CMAKE_INSTALL_PREFIX}"
          --manifest "${CMAKE_BINARY_DIR}/install_manifest.txt"
          --output "${VIAME_WHEEL_DEFAULT_CONFIGS}"
  COMMAND "${_viame_wheel_python}"
          "${VIAME_WHEEL_DIR}/build_wheel.py"
          --prefix     "${CMAKE_INSTALL_PREFIX}"
          --contents   "${VIAME_WHEEL_CONTENTS}"
          --contents   "${VIAME_WHEEL_DEFAULT_CONFIGS}"
          --output-dir "${VIAME_WHEEL_OUTPUT_DIR}"
          --version    "${VIAME_WHEEL_VERSION}"
          --manifest   "${CMAKE_BINARY_DIR}/install_manifest.txt"
          --top-level  viame
          # The tools go on the PATH as python launchers; the binaries they
          # exec live in {data}/libexec/viame. See contents.txt.
          --launcher   viame
          --launcher   kwiver
          # libgomp is outside the manylinux allowlist; packed only if
          # this build actually uses OpenMP
          --bundle     libgomp.so.1
          --requires-from "${VIAME_WHEEL_DIR}/requirements.txt"
          # `viame[sam3]`, `viame[all]`, ...: what each family of pipelines
          # imports beyond the base
          --extras-from "${VIAME_WHEEL_DIR}/extras.txt"
          ${_wheel_variant_requires}
          ${_wheel_variant_args}
          --license-file "${CMAKE_SOURCE_DIR}/LICENSE.txt"
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  COMMENT "Packing ${CMAKE_INSTALL_PREFIX} into a wheel"
  VERBATIM
  USES_TERMINAL
  )
