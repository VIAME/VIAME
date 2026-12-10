###
# Build vital/util library
#
# A hard requirement for the viame_util library is that it not depend
# on viame_algorithm_framework library.
#

# ==================================================================
###
# These headers are installed
#
set( public_headers
  bounded_buffer.h
  cpu_timer.h
  data_stream_reader.h
  demangle.h
  directed_graph.h
  file_system.h
  get_paths.h
  regex.h
  run_command.h
  source_location.h
  streamable.h
  string.h
  string_editor.h
  timer.h
  token_expander.h
  token_type.h
  token_type_env.h
  token_type_symtab.h
  token_type_sysenv.h
  tokenize.h
  transform_image.h
  visit.h
  wall_timer.h
  wrap_text_block.h
  )

# ----------------------
set( private_headers
  )

# ----------------------
set( sources
  file_system.cxx
  get_paths.cxx
  regex.cxx
  run_command.cxx
  demangle.cxx
  source_location.cxx

  data_stream_reader.cxx
  string.cxx
  string_editor.cxx
  token_expander.cxx
  token_type.cxx
  token_type_env.cxx
  token_type_symtab.cxx
  token_type_sysenv.cxx
  wrap_text_block.cxx
  )



# install generated header
viame_install_headers(
  ${CMAKE_CURRENT_BINARY_DIR}/viame_util_export.h
  SUBDIR   viame/algorithm_framework/util
  NOPATH
  )

viame_add_library( viame_util
  ${public_headers}
  ${private_headers}
  ${sources}
  ${CMAKE_CURRENT_BINARY_DIR}/viame_util_export.h
  )

target_link_libraries( viame_util
  PRIVATE
                  viame_logger
  )

# `token_type_sysenv.cxx` asks winsock for the host name. PUBLIC because
# viame_util is an OBJECT library under the fold: its code ends up in
# libviame, so the import library has to reach whatever links it.
if( WIN32 )
  target_link_libraries( viame_util PUBLIC ws2_32 )
endif()


# Republished under the prefix the imported sources use.
viame_lite_generated( viame_util_export.h algorithm_framework/util )
