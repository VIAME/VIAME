# fletch External Project
#
# Required symbols are:
#   VIAME_BUILD_PREFIX - where packages are built
#   VIAME_INSTALL_PREFIX - directory install target
#   VIAME_PACKAGES_DIR - location of git submodule packages
#   VIAME_ARGS_COMMON -
##

set( VIAME_PROJECT_LIST ${VIAME_PROJECT_LIST} fletch )

if( VIAME_ENABLE_PYTHON )
  FormatPassdowns( "Python" VIAME_PYTHON_FLAGS )
endif()

# The numpy every python package in VIAME is built against, also used by
# add_project_python_deps
if( Python_VERSION VERSION_GREATER_EQUAL "3.12" )
  set( VIAME_PYTHON_NUMPY_REQ "numpy>=2.1.0,<=2.2.6" )
else()
  set( VIAME_PYTHON_NUMPY_REQ "numpy>=1.26.0,<=2.0.2" )
endif()

# fletch's OpenCV python bindings compile against numpy's headers, which it
# looks for in VIAME's site-packages and then in the build python. numpy is
# put there by python-deps, but python-deps depends on fletch, so with an
# external python that lacks numpy the bindings fail to build
# ("numpy/ndarrayobject.h: No such file or directory"). Install the pinned
# numpy ahead of fletch the same way python-deps does; a python built from
# source by fletch brings its own.
set( VIAME_FLETCH_DEPS )

if( VIAME_ENABLE_PYTHON AND NOT VIAME_BUILD_PYTHON_FROM_SOURCE )
  set( _numpy_pip_cmd ${Python_EXECUTABLE} -m pip install --user )
  if( VIAME_BUILD_NO_CACHE_DIR )
    list( APPEND _numpy_pip_cmd --no-cache-dir )
  endif()
  list( APPEND _numpy_pip_cmd "${VIAME_PYTHON_NUMPY_REQ}" )
  string( REPLACE ";" "----" _numpy_cmd_str "${_numpy_pip_cmd}" )
  string( REPLACE ";" "----" _numpy_env_str "${PYTHON_DEP_ENV_VARS}" )

  ExternalProject_Add( python-numpy
    PREFIX ${VIAME_BUILD_PREFIX}
    SOURCE_DIR ${VIAME_CMAKE_DIR}
    USES_TERMINAL_BUILD 1
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ${CMAKE_COMMAND}
      -DPKG_NAME:STRING=python-numpy
      -DHASH_INPUT:STRING=${VIAME_PYTHON_NUMPY_REQ}
      -DHASH_FILE:PATH=${VIAME_BUILD_PREFIX}/src/python-numpy-hash.txt
      -DPIP_INSTALL_CMD:STRING=${_numpy_cmd_str}
      -DENV_VARS:STRING=${_numpy_env_str}
      -P ${VIAME_CMAKE_DIR}/custom_pip_check_install.cmake
    INSTALL_COMMAND ""
    LIST_SEPARATOR "----"
    )
  set_property( TARGET python-numpy APPEND PROPERTY
    ADDITIONAL_CLEAN_FILES "${VIAME_BUILD_PREFIX}/src/python-numpy-hash.txt" )

  list( APPEND VIAME_FLETCH_DEPS python-numpy )
endif()

if( VIAME_ENABLE_CUDA )
  FormatPassdowns( "CUDA" VIAME_CUDA_FLAGS )
endif()

if( VIAME_ENABLE_CUDNN )
  FormatPassdowns( "CUDNN" VIAME_CUDNN_FLAGS )
endif()

set( FLETCH_BUILD_IMG_LIB ${VIAME_BUILD_CORE_IMAGE_LIBS} )

if( VIAME_ENABLE_VIVIA OR VIAME_ENABLE_SEAL )
  set( FLETCH_ANY_QT_GUI_ENABLED ON )
else()
  set( FLETCH_ANY_QT_GUI_ENABLED OFF )
endif()

set( FLETCH_DEP_FLAGS
  ${FLETCH_DEP_FLAGS}
  -Dfletch_ENABLE_Eigen:BOOL=ON
  -Dfletch_ENABLE_TinyXML1:BOOL=ON
  -Dfletch_BUILD_WITH_CUDA:BOOL=${VIAME_ENABLE_CUDA}
  -Dfletch_BUILD_WITH_CUDNN:BOOL=${VIAME_ENABLE_CUDNN}
  -Dfletch_BUILD_WITH_PYTHON:BOOL=${VIAME_ENABLE_PYTHON}
  -Dfletch_ENABLE_pybind11:BOOL=${VIAME_ENABLE_PYTHON}
  -Dfletch_ENABLE_PyBind11:BOOL=${VIAME_ENABLE_PYTHON}
  -Dfletch_ENABLE_OpenBLAS:BOOL=${VIAME_BUILD_PYTORCH_FROM_SOURCE}
  -Dfletch_ENABLE_CPython:BOOL=${VIAME_BUILD_PYTHON_FROM_SOURCE}
  -Dfletch_ENABLE_GTest:BOOL=${VIAME_ENABLE_TESTS}
  -Dfletch_ENABLE_PostgreSQL:BOOL=${VIAME_ENABLE_POSTGRESQL}
  -Dfletch_ENABLE_CppDB:BOOL=${VIAME_ENABLE_POSTGRESQL}
  -Dfletch_ENABLE_libjson:BOOL=${FLETCH_ANY_QT_GUI_ENABLED}
  -Dfletch_ENABLE_VXL:BOOL=${VIAME_ENABLE_VXL}
  -Dfletch_ENABLE_Boost:BOOL=OFF
  -Dfletch_ENABLE_ITK:BOOL=OFF
  -Dfletch_ENABLE_GeographicLib:BOOL=${FLETCH_ANY_QT_GUI_ENABLED}
  -Dfletch_PYTHON_MAJOR_VERSION:STRING=${Python_VERSION_MAJOR}
  -Dpybind11_SELECT_VERSION:STRING=2.13.6
)

if( VIAME_BUILD_PYTHON_FROM_SOURCE )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -DCPython_SELECT_VERSION:STRING=${VIAME_PYTHON_VERSION}
  )
endif()

if( VIAME_ENABLE_VXL OR VIAME_ENABLE_OPENCV OR
    VIAME_ENABLE_SEAL OR VIAME_ENABLE_VIVIA )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_ZLib:BOOL=ON
    -Dfletch_ENABLE_libjpeg-turbo:BOOL=${FLETCH_BUILD_IMG_LIB}
    -Dfletch_ENABLE_libtiff:BOOL=${FLETCH_BUILD_IMG_LIB}
    -Dfletch_ENABLE_PNG:BOOL=${FLETCH_BUILD_IMG_LIB}
  )
endif()

if( VIAME_ENABLE_GDAL )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_libgeotiff:BOOL=ON
    -Dfletch_ENABLE_openjpeg:BOOL=ON
    -Dfletch_ENABLE_GDAL:BOOL=ON
  )
else()
  if( VIAME_ENABLE_VXL )
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_libgeotiff:BOOL=${FLETCH_BUILD_IMG_LIB}
    )
  else()
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_libgeotiff:BOOL=OFF
    )
  endif()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_GDAL:BOOL=OFF
    -Dfletch_ENABLE_openjpeg:BOOL=OFF
  )
endif()

if( VIAME_ENABLE_GDAL OR VIAME_ENABLE_VIVIA )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_PROJ:BOOL=ON
    -Dfletch_ENABLE_SQLite3:BOOL=ON
  )
elseif( VIAME_ENABLE_VXL )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_PROJ:BOOL=${FLETCH_BUILD_IMG_LIB}
    -Dfletch_ENABLE_SQLite3:BOOL=${FLETCH_BUILD_IMG_LIB}
  )
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_PROJ:BOOL=OFF
    -Dfletch_ENABLE_SQLite3:BOOL=OFF
  )
endif()

if( VIAME_ENABLE_POSTGRESQL )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -DPostgreSQL_SELECT_VERSION:STRING=10.23
  )
endif()

if( VIAME_ENABLE_FFMPEG )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_FFmpeg:BOOL=ON
    -Dfletch_ENABLE_x264:BOOL=${VIAME_ENABLE_FFMPEG-X264}
    -Dfletch_ENABLE_x265:BOOL=${VIAME_ENABLE_FFMPEG-X265}
    -Dfletch_ENABLE_ffnvcodec:BOOL=${VIAME_ENABLE_FFMPEG-FFNV}
    -DFFmpeg_SELECT_VERSION:STRING=5.1.2
  )
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_FFmpeg:BOOL=OFF
    -Dfletch_ENABLE_x264:BOOL=OFF
    -Dfletch_ENABLE_x265:BOOL=OFF
    -Dfletch_ENABLE_ffnvcodec:BOOL=OFF
  )
endif()

if( EXTERNAL_Qt )
  if( WIN32 )
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_Qt:BOOL=OFF
      -DQt5_DIR:PATH=${EXTERNAL_Qt}/lib/cmake/Qt5
      -DQT_QMAKE_EXECUTABLE:PATH=${EXTERNAL_Qt}/bin/qmake.exe
    )
  else()
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_Qt:BOOL=OFF
      -DQt5_DIR:PATH=${EXTERNAL_Qt}/lib/cmake/Qt5
      -DQT_QMAKE_EXECUTABLE:PATH=${EXTERNAL_Qt}/bin/qmake
    )
  endif()
elseif( VIAME_ENABLE_VIVIA OR VIAME_ENABLE_SEAL )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_Qt:BOOL=ON
    -DQt_SELECT_VERSION:STRING=5.11.2
  )
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_Qt:BOOL=OFF
  )
endif()

if( VIAME_ENABLE_VIVIA OR VIAME_ENABLE_SEAL )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_qtExtensions:BOOL=ON
    -DqtExtensions_SELECT_VERSION:STRING=20200330
    -Dfletch_ENABLE_libkml:BOOL=ON
    -Dfletch_ENABLE_shapelib:BOOL=OFF
  )
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_qtExtensions:BOOL=OFF
  )
endif()

if( VIAME_ENABLE_VIVIA )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_VTK:BOOL=ON
    -Dfletch_ENABLE_VTK_PYTHON:BOOL=OFF
    -DVTK_SELECT_VERSION:STRING=8.0
  )
  if( NOT WIN32 )
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_libxml2:BOOL=ON
    )
  endif()
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_VTK:BOOL=OFF
  )
endif()

if( VIAME_ENABLE_SVM )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_libsvm:BOOL=ON
    -Dlibsvm_SELECT_VERSION:STRING=3.11
  )
endif()

if( VIAME_ENABLE_TENSORFLOW-MODELS AND NOT VIAME_ENABLE_PYTORCH )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_Protobuf:BOOL=ON
  )
endif()

if( EXTERNAL_OpenCV OR NOT VIAME_ENABLE_OPENCV )
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_OpenCV:BOOL=OFF
  )
else()
  set( FLETCH_DEP_FLAGS
    ${FLETCH_DEP_FLAGS}
    -Dfletch_ENABLE_OpenCV:BOOL=ON
    -Dfletch_ENABLE_OpenCV_contrib:BOOL=ON
    -Dfletch_ENABLE_OpenCV_Qt:BOOL=OFF
    -Dfletch_ENABLE_OpenCV_CUDA:BOOL=OFF
    -Dfletch_ENABLE_OpenCV_FFmpeg:BOOL=OFF
    -DOpenCV_SELECT_VERSION:STRING=${VIAME_OPENCV_VERSION}
  )
  if( WIN32 )
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_OpenCV_win32gui:BOOL=${VIAME_ENABLE_WIN32GUI}
    )
  endif()
  if( CMAKE_COMPILER_IS_GNUCC AND
      CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 12.0 )
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_OpenCV_TIFF:BOOL=OFF
    )
  else()
    set( FLETCH_DEP_FLAGS
      ${FLETCH_DEP_FLAGS}
      -Dfletch_ENABLE_OpenCV_TIFF:BOOL=${FLETCH_BUILD_IMG_LIB}
    )
  endif()
endif()

ExternalProject_Add(fletch
  DEPENDS ${VIAME_FLETCH_DEPS}
  PREFIX ${VIAME_BUILD_PREFIX}
  SOURCE_DIR ${VIAME_PACKAGES_DIR}/fletch
  BINARY_DIR ${VIAME_BUILD_FLETCH_DIR}
  USES_TERMINAL_BUILD 1
  BUILD_ALWAYS 1
  CMAKE_GENERATOR ${gen}
  CMAKE_CACHE_ARGS
    ${VIAME_ARGS_COMMON}
    ${VIAME_PYTHON_FLAGS}
    ${VIAME_CUDA_FLAGS}
    ${VIAME_CUDNN_FLAGS}
    ${FLETCH_DEP_FLAGS}
    -DBUILD_SHARED_LIBS:BOOL=ON
    -Dfletch_BUILD_INSTALL_PREFIX:PATH=${VIAME_INSTALL_PREFIX}
    -Dfletch_FORCE_CUDA_CSTD98:BOOL=${VIAME_FORCE_CUDA_CSTD98}
  INSTALL_DIR ${VIAME_INSTALL_PREFIX}
  INSTALL_COMMAND ${CMAKE_COMMAND}
    -DVIAME_CMAKE_DIR:PATH=${VIAME_CMAKE_DIR}
    -DVIAME_FIXUP_BUNDLE:BOOL=${VIAME_FIXUP_BUNDLE}
    -DVIAME_ENABLE_OPENCV:BOOL=${VIAME_ENABLE_OPENCV}
    -DVIAME_BUILD_PREFIX:PATH=${VIAME_BUILD_PREFIX}
    -DVIAME_BUILD_FLETCH_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}
    -DVIAME_INSTALL_PREFIX:PATH=${VIAME_INSTALL_PREFIX}
    -DMSVC=${MSVC}
    -DMSVC_VERSION=${MSVC_VERSION}
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DVIAME_BUILD_PYTHON_FROM_SOURCE=${VIAME_BUILD_PYTHON_FROM_SOURCE}
    -DPYTHON_VERSION_STRING=${VIAME_PYTHON_STRING}
    -DPYTHON_MAJOR_VERSION=${Python_VERSION_MAJOR}
    -DPYTHON_MINOR_VERSION=${Python_VERSION_MINOR}
    -P ${VIAME_SOURCE_DIR}/cmake/custom_install_fletch.cmake
  )

if( VIAME_BUILD_FORCE_REBUILD )
  RemoveProjectCMakeStamp( fletch )
endif()

if( WIN32 )
  set( VIAME_ARGS_fletch
    -Dfletch_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}
    )
else()
  set( VIAME_ARGS_fletch
    -Dfletch_DIR:PATH=${VIAME_INSTALL_PREFIX}/share/cmake
    )
endif()

if( VIAME_ENABLE_OPENCV )
  if( NOT EXTERNAL_OpenCV )
    set(VIAME_ARGS_fletch
      ${VIAME_ARGS_fletch}
      -DOpenCV_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}/build/src/OpenCV-build
      )
  else()
    set( VIAME_ARGS_fletch
      ${VIAME_ARGS_fletch}
      -DOpenCV_DIR:PATH=${EXTERNAL_OpenCV}
      )
  endif()
endif()

if( VIAME_ENABLE_VIVIA )
  set( VIAME_ARGS_libkml
     ${VIAME_ARGS_libkml}
    -DKML_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}/build/src/libkml-build
    )
  set( VIAME_ARGS_VTK
     ${VIAME_ARGS_VTK}
    -DVTK_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}/build/src/VTK-build
    )
endif()

if( VIAME_ENABLE_VIVIA OR VIAME_ENABLE_GDAL )
  set( VIAME_ARGS_PROJ4
     ${VIAME_ARGS_PROJ4}
    -DPROJ4_INCLUDE_DIR:PATH=${VIAME_INSTALL_PREFIX}/include
    )
  if( WIN32 )
    set( VIAME_ARGS_PROJ4
       ${VIAME_ARGS_PROJ4}
      -DPROJ4_LIBRARY:PATH=${VIAME_INSTALL_PREFIX}/lib/proj.lib
      )
  endif()
endif()

if( EXTERNAL_Qt )
  if( WIN32 )
    set(VIAME_ARGS_Qt
       ${VIAME_ARGS_Qt}
       -DQt5_DIR:PATH=${EXTERNAL_Qt}/lib/cmake/Qt5
       -DQT_QMAKE_EXECUTABLE:PATH=${EXTERNAL_Qt}/bin/qmake.exe
    )
  else()
    set(VIAME_ARGS_Qt
       ${VIAME_ARGS_Qt}
       -DQt5_DIR:PATH=${EXTERNAL_Qt}/lib/cmake/Qt5
       -DQT_QMAKE_EXECUTABLE:PATH=${EXTERNAL_Qt}/bin/qmake
    )
  endif()
elseif( VIAME_ENABLE_VIVIA OR VIAME_ENABLE_SEAL )
  if( WIN32 )
    set( VIAME_ARGS_Qt
       ${VIAME_ARGS_Qt}
       -DQT_QMAKE_EXECUTABLE:PATH=${VIAME_INSTALL_PREFIX}/bin/qmake.exe
    )
  else()
    set( VIAME_ARGS_Qt
       ${VIAME_ARGS_Qt}
       -DQT_QMAKE_EXECUTABLE:PATH=${VIAME_INSTALL_PREFIX}/bin/qmake
    )
  endif()
endif()

if( VIAME_ENABLE_VXL )
  set( VIAME_ARGS_VXL
    ${VIAME_ARGS_VXL}
    -DVXL_DIR:PATH=${VIAME_BUILD_FLETCH_DIR}/build/src/VXL-build
    )
  set( VIAME_ARGS_VXL_INSTALL
    ${VIAME_ARGS_VXL_INSTALL}
    -DVXL_DIR:PATH=${VIAME_INSTALL_PREFIX}/share/vxl/cmake
    )
endif()
