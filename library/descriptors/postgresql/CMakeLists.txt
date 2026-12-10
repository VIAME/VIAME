find_path( CppDB_INCLUDE_DIR cppdb/frontend.h REQUIRED )
find_library( CppDB_LIBRARY NAMES cppdb REQUIRED )
find_library( CppDB_POSTGRESQL_LIBRARY NAMES cppdb_postgresql REQUIRED )

add_library( viame_postgresql MODULE
  register.cxx
  descriptor_vectors.cxx
  fetch_descriptors_db_process.cxx
  read_object_track_set_db.cxx
  query_track_descriptor_set_db.cxx
  object_track_descriptors_db_process.cxx )
target_include_directories( viame_postgresql SYSTEM PRIVATE "${CppDB_INCLUDE_DIR}" )
viame_target_link_libraries( viame_postgresql PRIVATE
  kwiver::vital kwiver::vital_algo kwiver::vital_vpm kwiver::sprokit_pipeline
  "${CppDB_LIBRARY}" "${CppDB_POSTGRESQL_LIBRARY}" )
set_target_properties( viame_postgresql PROPERTIES PREFIX "" )
install( TARGETS viame_postgresql LIBRARY DESTINATION lib/viame RUNTIME DESTINATION lib/viame )
