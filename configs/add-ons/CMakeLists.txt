
# Validate that all required dependencies are enabled for selected addons
ValidateAddonDependencies()

# Process downloads and install models/transforms for all enabled addons
ProcessAllAddonModels( "${CMAKE_CURRENT_SOURCE_DIR}" )

# The current sea-lion pack omits the background classifiers required by
# its water suppression and classification pipelines. The five ZIP entries
# are contiguous at the end of the published v2.11 archive. Girder's offset
# download includes their local headers and the central directory (2.2 MB).
if( VIAME_DOWNLOAD_MODELS AND VIAME_DOWNLOAD_MODELS-SEA-LION )
  set( _svm_dir "configs/pipelines/models/sea_lion_v3_bg_classifiers" )
  set( _missing_models "" )
  foreach( _model all_land cloudy coastal open_water seaweed_water )
    if( NOT EXISTS "${CMAKE_BINARY_DIR}/addon-extract/SEA-LION/${_svm_dir}/${_model}.svm" )
      list( APPEND _missing_models "${_svm_dir}/${_model}.svm" )
    endif()
  endforeach()
  if( _missing_models )
    set( _archive "${VIAME_DOWNLOAD_DIR}/sea-lion-v2.11-classifiers.zip" )
    DownloadFile( "https://viame.kitware.com/api/v1/file/64e391660ee78064c384dbba/download?offset=1832029124"
                  "${_archive}" "738e3435e529baccd546da9721aaaf5c" )
    set( _legacy "${CMAKE_CURRENT_BINARY_DIR}/sea-lion-classifiers" )
    file( MAKE_DIRECTORY "${_legacy}" )
    execute_process( COMMAND "${CMAKE_COMMAND}" -E tar xf "${_archive}" ${_missing_models}
                     WORKING_DIRECTORY "${_legacy}" COMMAND_ERROR_IS_FATAL ANY )
    foreach( _model IN LISTS _missing_models )
      install( FILES "${_legacy}/${_model}" DESTINATION "${_svm_dir}" )
    endforeach()
  endif()
endif()

# The fish spline and GFIT single-camera configs use these ONNX weights even
# when the Fast Foundation Stereo add-on's alternative default pipes are off.
if( VIAME_DOWNLOAD_MODELS AND VIAME_ENABLE_ONNX AND NOT VIAME_DOWNLOAD_MODELS-FAST-FDN-STEREO
    AND ( VIAME_DOWNLOAD_MODELS-DEFAULT-FISH OR VIAME_DOWNLOAD_MODELS-GFIT ) )
  set( _archive "${VIAME_DOWNLOAD_DIR}/VIAME-FAST-FDN-STEREO-Models.zip" )
  DownloadFile( "${VIAME_ADDON_FAST-FDN-STEREO_URL}" "${_archive}" "${VIAME_ADDON_FAST-FDN-STEREO_MD5}" )
  set( _stereo "${CMAKE_CURRENT_BINARY_DIR}/stereo-onnx-model/${VIAME_ADDON_FAST-FDN-STEREO_MD5}" )
  set( _model_base "configs/pipelines/models/fast_foundation_stereo_l" )
  set( _stamp "${_stereo}/extracted.stamp" )
  if( NOT EXISTS "${_stamp}" OR NOT EXISTS "${_stereo}/${_model_base}.onnx"
      OR NOT EXISTS "${_stereo}/${_model_base}.yaml" )
    file( MAKE_DIRECTORY "${_stereo}" )
    execute_process( COMMAND "${CMAKE_COMMAND}" -E tar xf "${_archive}" "${_model_base}.onnx" "${_model_base}.yaml"
                     WORKING_DIRECTORY "${_stereo}" COMMAND_ERROR_IS_FATAL ANY )
    file( TOUCH "${_stamp}" )
  endif()
  install( FILES "${_stereo}/${_model_base}.onnx" "${_stereo}/${_model_base}.yaml"
           DESTINATION configs/pipelines/models )
endif()

# Install each enabled add-on's pipeline files into configs/pipelines, with
# later add-ons overriding earlier ones and the core defaults by install order.
# We can't use install(DIRECTORY)/file(COPY): they skip a copy when the
# destination isn't older than the source, and these files share a git-checkout
# timestamp, so overrides get dropped. Force each copy (remove then copy) so
# install order alone decides the winner. The walk is per file rather than per
# top level entry: removing a directory wholesale would take the destination's
# other contents with it, which for a models directory means every weight
# already downloaded there. Directories therefore merge, and same named files
# are still overwritten.
foreach( _addon_name IN LISTS VIAME_ADDON_NAMES )
  if( VIAME_DOWNLOAD_MODELS-${_addon_name} )
    string( TOLOWER "${_addon_name}" _addon_dir_name )
    set( _addon_dir "${CMAKE_CURRENT_SOURCE_DIR}/${_addon_dir_name}" )
    if( IS_DIRECTORY "${_addon_dir}" )
      install( CODE "
        file( GLOB_RECURSE _addon_files RELATIVE \"${_addon_dir}\" \"${_addon_dir}/*\" )
        foreach( _addon_rel IN LISTS _addon_files )
          get_filename_component( _addon_rel_dir \"\${_addon_rel}\" DIRECTORY )
          file( REMOVE
                \"\${CMAKE_INSTALL_PREFIX}/configs/pipelines/\${_addon_rel}\" )
          file( COPY \"${_addon_dir}/\${_addon_rel}\"
                DESTINATION
                \"\${CMAKE_INSTALL_PREFIX}/configs/pipelines/\${_addon_rel_dir}\" )
        endforeach()
      " )
    endif()
  endif()
endforeach()

# Emit pipe-file comparison warnings at the end of the add-ons install phase
get_property( _pipe_warnings GLOBAL PROPERTY VIAME_PIPE_WARNINGS )
if( _pipe_warnings )
  set( _warning_code "" )
  foreach( _warn IN LISTS _pipe_warnings )
    string( APPEND _warning_code "message( WARNING \"${_warn}\" )\n" )
  endforeach()
  install( CODE "${_warning_code}" )
endif()
