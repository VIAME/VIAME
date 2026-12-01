# VIAME CMake Windows Helper
# Converts CACHE variables from build_cmake_*.cmake files to OPTIONS list format
#
# Usage in Windows platform files:
#   include(build_cmake_windows_helper.cmake)
#   include_cmake_preset(build_cmake_base.cmake)
#   include_cmake_preset(build_cmake_desktop.cmake)
#   # Add platform-specific options
#   add_option("VIAME_BUILD_KWIVER_DIR" "C:/tmp/kv1")
#   finalize_options()
#   # OPTIONS variable is now populated

# Initialize the options list
set(_VIAME_OPTIONS_LIST "")

# Macro to add an option to the list
macro(add_option VAR_NAME VAR_VALUE)
  list(APPEND _VIAME_OPTIONS_LIST "-D${VAR_NAME}=${VAR_VALUE}")
endmacro()

# Macro to add an option only if not already defined
macro(add_option_if_not_set VAR_NAME VAR_VALUE)
  list(FIND _VIAME_OPTIONS_LIST "-D${VAR_NAME}=*" _idx)
  if(_idx EQUAL -1)
    # Check if variable name appears in any existing option
    set(_found FALSE)
    foreach(_opt ${_VIAME_OPTIONS_LIST})
      if("${_opt}" MATCHES "^-D${VAR_NAME}=")
        set(_found TRUE)
        break()
      endif()
    endforeach()
    if(NOT _found)
      list(APPEND _VIAME_OPTIONS_LIST "-D${VAR_NAME}=${VAR_VALUE}")
    endif()
  endif()
endmacro()

# Override the set() command to capture CACHE variables
# This is called when including build_cmake_*.cmake files
macro(viame_capture_cache_var VAR_NAME VAR_VALUE FORCE_FLAG)
  # Add to options list in CMake command-line format
  # If FORCE was specified, always override
  if("${FORCE_FLAG}" STREQUAL "FORCE")
    add_option("${VAR_NAME}" "${VAR_VALUE}")
  else()
    add_option_if_not_set("${VAR_NAME}" "${VAR_VALUE}")
  endif()
endmacro()

# Include a cmake preset file and extract its cache variables
macro(include_cmake_preset PRESET_FILE)
  # Get the directory of this helper file
  get_filename_component(_helper_dir "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)

  # Read the preset file
  file(READ "${_helper_dir}/${PRESET_FILE}" _preset_content)

  # Parse set() commands for CACHE variables
  # Match: set(VAR_NAME "value" CACHE TYPE "description")
  # or: set(VAR_NAME value CACHE TYPE "description")
  string(REGEX MATCHALL "set\\([A-Za-z_][A-Za-z0-9_-]* [^\n]+ CACHE [^\n]+\\)" _set_commands "${_preset_content}")

  foreach(_cmd ${_set_commands})
    # Extract variable name and value
    # Handle both quoted and unquoted values
    # Also detect if FORCE is specified at the end
    set(_force_flag "")
    if("${_cmd}" MATCHES "FORCE\\)")
      set(_force_flag "FORCE")
    endif()

    if("${_cmd}" MATCHES "set\\(([A-Za-z_][A-Za-z0-9_-]*) \"([^\"]*)\" CACHE")
      set(_var_name "${CMAKE_MATCH_1}")
      set(_var_value "${CMAKE_MATCH_2}")
      viame_capture_cache_var("${_var_name}" "${_var_value}" "${_force_flag}")
    elseif("${_cmd}" MATCHES "set\\(([A-Za-z_][A-Za-z0-9_-]*) ([A-Za-z0-9_./-]+) CACHE")
      set(_var_name "${CMAKE_MATCH_1}")
      set(_var_value "${CMAKE_MATCH_2}")
      viame_capture_cache_var("${_var_name}" "${_var_value}" "${_force_flag}")
    endif()
  endforeach()
endmacro()

# Finalize and set the OPTIONS variable
macro(finalize_options)
  set(OPTIONS ${_VIAME_OPTIONS_LIST})
endmacro()

# Pin every MSVC compile in the build to one side-by-side toolset (e.g. 14.50),
# for when the newest one installed breaks the CUDA toolkit. This exports
# VCToolsVersion to everything ctest launches rather than passing -T: the VS
# toolset props, every nested MSBuild/CMake sub-build and the vcvars64.bat
# that nvcc runs itself all honor it, whereas -T is dropped by sub-builds
# given an explicit generator and a "version=" toolset breaks fletch's CPython
# (it forwards -T verbatim as PlatformToolset). Requires
# CTEST_CMAKE_GENERATOR_INSTANCE.
macro(viame_pin_msvc_toolset TOOLSET_VERSION)
  set(_vc_ver_file "${CTEST_CMAKE_GENERATOR_INSTANCE}/VC/Auxiliary/Build/${TOOLSET_VERSION}/Microsoft.VCToolsVersion.${TOOLSET_VERSION}.txt")
  if(NOT EXISTS "${_vc_ver_file}")
    message(FATAL_ERROR "MSVC ${TOOLSET_VERSION} toolset is not installed in "
      "${CTEST_CMAKE_GENERATOR_INSTANCE}; add it from the Visual Studio "
      "Installer (Individual components, MSVC v${TOOLSET_VERSION} build tools)")
  endif()
  file(STRINGS "${_vc_ver_file}" _vc_full_ver LIMIT_COUNT 1)
  string(STRIP "${_vc_full_ver}" _vc_full_ver)
  set(ENV{VCToolsVersion} "${_vc_full_ver}")
  message(STATUS "Pinned MSVC toolset ${_vc_full_ver}")
endmacro()
