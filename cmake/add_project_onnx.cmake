# Install the onnxruntime C++ runtime libs. The matching Python package
# (onnxruntime / onnxruntime-gpu, pinned per interpreter in
# add_project_python_deps: 1.23.2, or 1.24.1 on python 3.14) is installed alongside
# the rest of the pinned wheels by add_project_python_deps; that pip
# install is what `python-deps` ultimately provides, so we depend on it
# here to ordering: the libs are unpacked into the same site-packages
# subtree (${VIAME_PYTHON_PACKAGES}/onnxruntime/onnxruntimelibs) and
# would race with the wheel install if run earlier.
#
# Note the version mismatch is intentional: the prebuilt C++ libs are
# upstream's 1.12.1 build (a stable headers/.so set used
# by mmdetection's ONNX export tooling), while the Python wheel tracks
# the newer 1.23/1.24 line for CUDA 12 inference.
#
# The upstream release archives are gone (github.com/microsoft/onnxruntime
# returns 404 as of 2026-11), so pull the identical 1.12.1 build from its
# NuGet package and lay it out like the old archive (include/ + lib/).
set( ONNXRUNTIME_LIB_VERSION 1.12.1 )
set( ONNXRUNTIME_LIB_URL https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_LIB_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_LIB_VERSION}.nupkg )
set( ONNXRUNTIME_LIB_MD5 be6b1b7b9cb380fa470548d2960d0f6f )
set( ONNXRUNTIME_LIB_DOWNLOAD_DIR ${VIAME_BUILD_PREFIX}/src/onnxruntimelibs )
set( ONNXRUNTIME_LIB_INSTALL_DIR ${VIAME_PYTHON_PACKAGES}/onnxruntime/onnxruntimelibs )

if( UNIX )
  set( ONNXRUNTIME_LIB_RID linux-x64 )
elseif( WIN32 )
  set( ONNXRUNTIME_LIB_RID win-x64 )
else()
  message( FATAL_ERROR "Cannot download ONNXRUNTIME because system is not supported" )
endif()

set( ONNXRUNTIME_LIB_DEPS python-deps )
set( ONNXRUNTIME_LIB_INSTALL_COMMAND
  ${CMAKE_COMMAND} -E copy_directory
    ${ONNXRUNTIME_LIB_DOWNLOAD_DIR}/build/native/include
    ${ONNXRUNTIME_LIB_INSTALL_DIR}/include
  COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${ONNXRUNTIME_LIB_DOWNLOAD_DIR}/runtimes/${ONNXRUNTIME_LIB_RID}/native
    ${ONNXRUNTIME_LIB_INSTALL_DIR}/lib )

# The NuGet package ships only libonnxruntime.so, but its SONAME is
# libonnxruntime.so.<version>, so anything linked against it (e.g.
# mmdeploy's libmmdeploy_onnxruntime_ops.so) needs that file at runtime.
# Recreate the old archive layout: versioned real file + unversioned
# symlink. Clear both first so a re-run doesn't copy through the symlink.
if( UNIX )
  set( ONNXRUNTIME_LIB_SO ${ONNXRUNTIME_LIB_INSTALL_DIR}/lib/libonnxruntime.so )
  set( ONNXRUNTIME_LIB_INSTALL_COMMAND
    ${CMAKE_COMMAND} -E rm -f
      ${ONNXRUNTIME_LIB_SO}
      ${ONNXRUNTIME_LIB_SO}.${ONNXRUNTIME_LIB_VERSION}
    COMMAND ${ONNXRUNTIME_LIB_INSTALL_COMMAND}
    COMMAND ${CMAKE_COMMAND} -E rename
      ${ONNXRUNTIME_LIB_SO}
      ${ONNXRUNTIME_LIB_SO}.${ONNXRUNTIME_LIB_VERSION}
    COMMAND ${CMAKE_COMMAND} -E create_symlink
      libonnxruntime.so.${ONNXRUNTIME_LIB_VERSION}
      ${ONNXRUNTIME_LIB_SO} )
endif()

ExternalProject_Add( onnxruntimelibs
  DEPENDS ${ONNXRUNTIME_LIB_DEPS}
  SOURCE_DIR ""
  URL ${ONNXRUNTIME_LIB_URL}
  URL_MD5 ${ONNXRUNTIME_LIB_MD5}
  DOWNLOAD_NAME onnxruntime-${ONNXRUNTIME_LIB_VERSION}.zip
  PREFIX ${VIAME_BUILD_PREFIX}
  CONFIGURE_COMMAND ""
  BUILD_COMMAND ""
  INSTALL_COMMAND ${ONNXRUNTIME_LIB_INSTALL_COMMAND}
  )
