# VIAME Pipeline Tests
#
# Integration tests that run every DIVE-runnable pipeline the way DIVE runs it.
# One ctest per pipeline, discovered from the install tree at ctest time so
# add-on pipelines from downloaded model packs are covered too.
#
# To run only pipelines tests:
#   ctest -L PIPELINES
# To list every pipeline as its own test:
#   ctest -N -L PIPELINES
# To run a single pipeline:
#   ctest -R viame_pipelines:detector:detector_default_fish

if (VIAME_ENABLE_PYTHON)
  DownloadAndExtract(
    https://viame.kitware.com/api/v1/item/6ab572e52d17596fb9c5d3e0/download
    4f89aea0e8fc4323bc48557d3efe5e98
    ${VIAME_DOWNLOAD_DIR}/pipelines_test_data.zip
    ${CMAKE_CURRENT_SOURCE_DIR} )

  set( PIPELINE_CATEGORIES detector tracker filter transcode utility stereo )

  set( PIPELINE_CASE_TIMEOUT 1800 )
  set( PIPELINE_CASE_ENVIRONMENT )
  if( NOT VIAME_ENABLE_CUDA )
    # The default fish models take minutes per frame on CPU: tell the cases
    # to run sequences on fewer frames (cases.py), and allow longer anyway
    set( PIPELINE_CASE_TIMEOUT 3600 )
    set( PIPELINE_CASE_ENVIRONMENT "VIAME_TEST_CPU_ONLY=1" )
  endif()

  # Kept apart so the template can quote the path itself
  if( WIN32 )
    set( PIPELINE_SETUP_VERB "call" )
    set( PIPELINE_SETUP_SCRIPT "${VIAME_BUILD_INSTALL_PREFIX}/setup_viame.bat" )
  else()
    set( PIPELINE_SETUP_VERB "source" )
    set( PIPELINE_SETUP_SCRIPT "${VIAME_BUILD_INSTALL_PREFIX}/setup_viame.sh" )
  endif()

  # Discovery imports cases.py outside pytest, so it misses the path
  # insertion tests/conftest.py performs
  set( _pipeline_site_packages
    "${VIAME_BUILD_INSTALL_PREFIX}/lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages" )
  string( JOIN "${VIAME_TEST_PYPATH_SEP}" PIPELINE_DISCOVERY_PYTHONPATH
    "${VIAME_BUILD_INSTALL_PREFIX}/python"
    "${_pipeline_site_packages}"
    "${VIAME_TESTS_COMMON_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}" )

  set( _pipeline_discovery
    "${CMAKE_CURRENT_BINARY_DIR}/discover_pipeline_tests.cmake" )
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/discover_pipeline_tests.cmake.in"
    "${_pipeline_discovery}"
    @ONLY )

  set_property( DIRECTORY APPEND
    PROPERTY TEST_INCLUDE_FILES "${_pipeline_discovery}" )

endif ()
