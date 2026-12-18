# VIAME Tools Tests

if( VIAME_ENABLE_PYTHON )
  # Cheapest possible check that every shipped extension module actually loads.
  # Runs first and fast: a bad bundled DLL makes most of the suite below fail in
  # ways that point at the wrong thing.
  viame_add_test(
    NAME    "tools:python_imports"
    TARGET  "${CMAKE_CURRENT_SOURCE_DIR}/test_python_imports.py"
    LABELS  tools
    TIMEOUT 600
    SOURCE_SETUP
  )
  viame_add_test(
    NAME    "tools:viame_applets"
    TARGET  "${CMAKE_CURRENT_SOURCE_DIR}/test_viame_applets.py"
    LABELS  tools
    TIMEOUT 900
    SOURCE_SETUP
  )
  viame_add_test(
    NAME    "tools:convert"
    TARGET  "${CMAKE_CURRENT_SOURCE_DIR}/test_convert.py"
    LABELS  tools
    TIMEOUT 600
    SOURCE_SETUP
  )

  foreach( tool IN ITEMS
    runtime_fixes
    3d
    add_ons
    configs
    csv
    disparity
    ensemble
    extract
    index
    inspect_file
    open
    json
    metadata
    monitor
    mosaic
    pipeline
    plot
    rectify
    resample
    run
    run_bulk
    score
    segment
    viame
  )
    viame_add_test(
      NAME    "tools:${tool}"
      TARGET  "${CMAKE_CURRENT_SOURCE_DIR}/test_${tool}.py"
      LABELS  tools
      TIMEOUT 600
      SOURCE_SETUP
    )
  endforeach()
endif()

if( VIAME_ENABLE_PYTHON )
  viame_add_test( NAME "unit:tools:vertex_ai_train"
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_vertex_ai_train.py"
    LABELS UNIT TIMEOUT 120 SOURCE_SETUP )
  viame_add_test( NAME "unit:tools:vertex_ai_process"
    TARGET "${CMAKE_CURRENT_SOURCE_DIR}/test_vertex_ai_process.py"
    LABELS UNIT TIMEOUT 120 SOURCE_SETUP )
endif()
