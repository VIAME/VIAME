# custom_build_python_dep.cmake
#
# This script wraps Python package builds to skip compilation when source hasn't changed.
# It checks a hash file and only runs the actual build if the hash differs.
# Optionally supports C++ build/install steps before the Python build.
# Also handles pip install with force-reinstall logic for rebuilds.
#
# Required variables:
#   LIB_NAME        - Name of the library
#   LIB_SOURCE_DIR  - Path to the library source directory
#   HASH_FILE       - Path to the hash file for comparison
#
# Optional variables:
#   ABI_TAG         - Extra string folded into the hash (the torch version)
#   WORKING_DIR     - Working directory for the build command
#   CPP_BUILD_CMD    - C++ build command (run before Python build)
#   CPP_INSTALL_CMD  - C++ install command (run after C++ build)
#   PYTHON_BUILD_CMD - Python build command (preferred name)
#   BUILD_COMMAND    - Python build command (legacy name, same as PYTHON_BUILD_CMD)
#   WHEEL_DIR        - Directory containing built wheels (for pip install)
#   PIP_INSTALL_SCRIPT - Path to pip_install_with_lock.cmake
#   Python_EXECUTABLE - Python executable for pip install
#   NO_CACHE_DIR     - If TRUE, pass --no-cache-dir to pip
#   NO_DEPS          - If TRUE, skip dependency resolution even on first install
#   ENV_VARS         - Environment variables (----separated KEY=VALUE pairs)
#   TMPDIR           - Temporary directory for Python builds

cmake_minimum_required( VERSION 3.16 )

# Function to get the current source hash
function( get_source_hash SOURCE_DIR OUT_HASH )
  # Scope both git queries to the source dir itself (-- .) so a subdir of a
  # larger repo (e.g. library/object_trackers/mdnet/mdnet inside viame) doesn't
  # report the whole viame repo's HEAD / diff. Without this, any uncommitted
  # change anywhere in viame alters the hash and forces a rebuild.
  execute_process(
    COMMAND git -C "${SOURCE_DIR}" log -1 --format=%H HEAD -- .
    OUTPUT_VARIABLE GIT_HASH
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE GIT_RESULT
  )

  if( GIT_RESULT EQUAL 0 AND GIT_HASH )
    # Patched submodules are permanently dirty, so the diff content is hashed
    # rather than flagged: a stable patch skips, an edited one rebuilds
    execute_process(
      COMMAND git -C "${SOURCE_DIR}" diff HEAD -- .
      OUTPUT_VARIABLE GIT_DIFF
      ERROR_QUIET
    )
    if( GIT_DIFF )
      string( MD5 DIFF_HASH "${GIT_DIFF}" )
      set( GIT_HASH "${GIT_HASH}-${DIFF_HASH}" )
    endif()
    set( ${OUT_HASH} "${GIT_HASH}" PARENT_SCOPE )
    return()
  endif()

  # Fallback: use file modification times
  set( HASH_INPUT "" )
  foreach( CHECK_FILE setup.py pyproject.toml setup.cfg CMakeLists.txt )
    if( EXISTS "${SOURCE_DIR}/${CHECK_FILE}" )
      file( TIMESTAMP "${SOURCE_DIR}/${CHECK_FILE}" FILE_TIME )
      string( APPEND HASH_INPUT "${CHECK_FILE}:${FILE_TIME};" )
    endif()
  endforeach()

  # Check common source directories
  foreach( CHECK_DIR src csrc detectron2 sam2 mmdeploy )
    if( IS_DIRECTORY "${SOURCE_DIR}/${CHECK_DIR}" )
      file( GLOB_RECURSE SRC_FILES "${SOURCE_DIR}/${CHECK_DIR}/*" )
      list( LENGTH SRC_FILES FILE_COUNT )
      string( APPEND HASH_INPUT "${CHECK_DIR}:${FILE_COUNT};" )
    endif()
  endforeach()

  string( MD5 FALLBACK_HASH "${HASH_INPUT}" )
  set( ${OUT_HASH} "${FALLBACK_HASH}" PARENT_SCOPE )
endfunction()

# Validate required variables
if( NOT LIB_NAME OR NOT LIB_SOURCE_DIR OR NOT HASH_FILE )
  message( FATAL_ERROR "custom_build_python_dep.cmake requires LIB_NAME, LIB_SOURCE_DIR, and HASH_FILE" )
endif()

# Support both PYTHON_BUILD_CMD and BUILD_COMMAND (legacy)
if( NOT PYTHON_BUILD_CMD AND BUILD_COMMAND )
  set( PYTHON_BUILD_CMD "${BUILD_COMMAND}" )
endif()


# Convert ----separated build commands back to lists
if( PYTHON_BUILD_CMD )
  string( REPLACE "----" ";" PYTHON_BUILD_CMD "${PYTHON_BUILD_CMD}" )
endif()

if( CPP_BUILD_CMD )
  string( REPLACE "----" ";" CPP_BUILD_CMD "${CPP_BUILD_CMD}" )
endif()

if( CPP_INSTALL_CMD )
  string( REPLACE "----" ";" CPP_INSTALL_CMD "${CPP_INSTALL_CMD}" )
endif()

# Get current source hash
get_source_hash( "${LIB_SOURCE_DIR}" CURRENT_HASH )

# Torch extensions only load against the torch they were built with, and the
# source hash alone does not notice a torch upgrade
if( ABI_TAG )
  set( CURRENT_HASH "${CURRENT_HASH}+${ABI_TAG}" )
endif()

# Read stored hash if it exists
set( STORED_HASH "" )
if( EXISTS "${HASH_FILE}" )
  file( READ "${HASH_FILE}" STORED_HASH )
  string( STRIP "${STORED_HASH}" STORED_HASH )
endif()

# Compare hashes
set( SHOULD_BUILD FALSE )
if( CURRENT_HASH STREQUAL STORED_HASH )
  message( STATUS "${LIB_NAME}: Source unchanged (${CURRENT_HASH}), skipping build" )
else()
  set( SHOULD_BUILD TRUE )
  if( STORED_HASH )
    message( STATUS "${LIB_NAME}: Source changed (${STORED_HASH} -> ${CURRENT_HASH}), running build" )
  else()
    message( STATUS "${LIB_NAME}: First build, running build" )
  endif()

  # Convert ----separated env vars back to list
  if( ENV_VARS )
    string( REPLACE "----" ";" ENV_VARS_LIST "${ENV_VARS}" )
    # Convert <PS> path separator to platform-specific separator in each env var
    set( PROCESSED_ENV_VARS )
    foreach( ENV_VAR IN LISTS ENV_VARS_LIST )
      if( WIN32 )
        # On Windows, <PS> should become ; but we need to escape it with \; for CMake
        string( REPLACE "<PS>" "\\;" ENV_VAR "${ENV_VAR}" )
      else()
        # On Unix, <PS> should become :
        string( REPLACE "<PS>" ":" ENV_VAR "${ENV_VAR}" )
      endif()
      list( APPEND PROCESSED_ENV_VARS "${ENV_VAR}" )
    endforeach()
    set( ENV_VARS_LIST "${PROCESSED_ENV_VARS}" )
  else()
    set( ENV_VARS_LIST "" )
  endif()

  # Add TMPDIR to environment
  if( TMPDIR )
    list( APPEND ENV_VARS_LIST "TMPDIR=${TMPDIR}" )
  endif()

  # Run C++ build if provided
  if( CPP_BUILD_CMD )
    message( STATUS "${LIB_NAME}: Running C++ build..." )
    set( CPP_BUILD_ARGS "${CPP_BUILD_CMD}" )
    execute_process(
      COMMAND ${CPP_BUILD_ARGS}
      WORKING_DIRECTORY "${WORKING_DIR}"
      RESULT_VARIABLE BUILD_RESULT
      COMMAND_ECHO STDOUT
    )
    if( NOT BUILD_RESULT EQUAL 0 )
      message( FATAL_ERROR "${LIB_NAME}: C++ build failed with exit code ${BUILD_RESULT}" )
    endif()
  endif()

  # Run C++ install if provided
  if( CPP_INSTALL_CMD )
    message( STATUS "${LIB_NAME}: Running C++ install..." )
    set( CPP_INSTALL_ARGS "${CPP_INSTALL_CMD}" )
    execute_process(
      COMMAND ${CPP_INSTALL_ARGS}
      WORKING_DIRECTORY "${WORKING_DIR}"
      RESULT_VARIABLE INSTALL_RESULT
      COMMAND_ECHO STDOUT
    )
    if( NOT INSTALL_RESULT EQUAL 0 )
      message( FATAL_ERROR "${LIB_NAME}: C++ install failed with exit code ${INSTALL_RESULT}" )
    endif()
  endif()

  # Run Python build if provided
  if( PYTHON_BUILD_CMD )
    # setuptools would build in the source tree and reuse any object there
    # that is newer than its source, even one compiled against another torch
    # or CUDA. Point its build directory into this build tree instead, through
    # a config file distutils reads from DIST_EXTRA_CONFIG, and empty it: a
    # rebuild happens because the source, torch or CUDA changed.
    get_filename_component( _setuptools_base "${HASH_FILE}" DIRECTORY )
    set( _setuptools_base "${_setuptools_base}/${LIB_NAME}-setuptools-build" )
    file( REMOVE_RECURSE "${_setuptools_base}" )
    file( WRITE "${_setuptools_base}.cfg"
      "[build]\nbuild_base = ${_setuptools_base}\n" )
    list( APPEND ENV_VARS_LIST "DIST_EXTRA_CONFIG=${_setuptools_base}.cfg" )

    message( STATUS "${LIB_NAME}: Running Python build..." )
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E env ${ENV_VARS_LIST} ${PYTHON_BUILD_CMD}
      WORKING_DIRECTORY "${WORKING_DIR}"
      RESULT_VARIABLE PY_BUILD_RESULT
      COMMAND_ECHO STDOUT
    )
    if( NOT PY_BUILD_RESULT EQUAL 0 )
      message( FATAL_ERROR "${LIB_NAME}: Python build failed with exit code ${PY_BUILD_RESULT}" )
    endif()
  endif()

  # The hash is deliberately NOT written here. It records "this source state is
  # fully built and installed", and the pip install below is part of that. If it
  # were written now, a failed install would still mark the source as done, and
  # every later run would take the skip path and leave the previous version
  # installed against freshly built wheels.
endif()

# Run pip install if wheel dir is provided and build occurred
if( WHEEL_DIR AND PIP_INSTALL_SCRIPT AND Python_EXECUTABLE AND SHOULD_BUILD )
  # Force reinstall without deps only for rebuilds (not first build)
  # First build: STORED_HASH is empty, need deps
  # Rebuild: STORED_HASH exists, skip deps
  if( STORED_HASH )
    set( USE_FORCE_REINSTALL TRUE )
  else()
    set( USE_FORCE_REINSTALL FALSE )
  endif()

  # Build the pip install command, passing all ENV_VARS
  # Note: ENV_VARS may have ; separators (if passed through ExternalProject_Add
  # with LIST_SEPARATOR, the ---- separators get converted back to ;)
  # We need to convert back to ---- for proper passing to pip_install_with_lock.cmake
  if( ENV_VARS )
    string( REPLACE ";" "----" ENV_VARS_FOR_PIP "${ENV_VARS}" )
  endif()

  set( PIP_INSTALL_ARGS
    -DPython_EXECUTABLE=${Python_EXECUTABLE}
    -DWHEEL_DIR=${WHEEL_DIR}
    -DNO_CACHE_DIR=${NO_CACHE_DIR}
    -DNO_DEPS=${NO_DEPS}
    -DFORCE_REINSTALL=${USE_FORCE_REINSTALL} )
  if( ENV_VARS_FOR_PIP )
    list( APPEND PIP_INSTALL_ARGS "-DENV_VARS:STRING=${ENV_VARS_FOR_PIP}" )
  endif()
  list( APPEND PIP_INSTALL_ARGS -P ${PIP_INSTALL_SCRIPT} )

  execute_process(
    COMMAND ${CMAKE_COMMAND} ${PIP_INSTALL_ARGS}
    RESULT_VARIABLE PIP_RESULT
  )
  if( NOT PIP_RESULT EQUAL 0 )
    message( FATAL_ERROR "${LIB_NAME}: pip install failed with exit code ${PIP_RESULT}" )
  endif()

  # Built and installed: only now is this source state actually done
  file( WRITE "${HASH_FILE}" "${CURRENT_HASH}" )
elseif( WHEEL_DIR AND PIP_INSTALL_SCRIPT AND Python_EXECUTABLE )
  message( STATUS "${LIB_NAME}: Build skipped, skipping pip install" )
elseif( SHOULD_BUILD )
  # No pip install step for this dependency, so the build alone completes it
  file( WRITE "${HASH_FILE}" "${CURRENT_HASH}" )
endif()
