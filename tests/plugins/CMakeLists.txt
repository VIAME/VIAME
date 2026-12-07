# VIAME Plugin Tests

add_subdirectory( core )

if( VIAME_ENABLE_OPENCV )
  add_subdirectory( opencv )
endif()

if( VIAME_ENABLE_PYTORCH )
  add_subdirectory( pytorch )
endif()

# Every tracker trainer loads and survives a configuration round trip. Cheap
# enough to be worth running whatever else is enabled; trainers whose
# subsystem is not built skip themselves.
if( VIAME_ENABLE_PYTHON )
  viame_add_pytest_test(
    NAME viame_plugins:tracker_trainers_load
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_tracker_trainers_load.py"
    LABELS UNIT CORE PYTORCH
    TIMEOUT 300
    WORKING_DIRECTORY "${VIAME_BUILD_INSTALL_PREFIX}"
    SOURCE_SETUP
  )
endif()
