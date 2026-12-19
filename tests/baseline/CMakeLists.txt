# Compatibility baseline tests
#
# Each dumps what the install currently provides and compares it against the
# committed baseline. They run against the install prefix, so they need the
# setup script sourced the same way the other SOURCE_SETUP tests do.

if( NOT Python3_EXECUTABLE )
  find_package( Python3 COMPONENTS Interpreter REQUIRED )
endif()

set( baseline_dir "${CMAKE_CURRENT_SOURCE_DIR}" )
set( install_dir "${VIAME_BUILD_INSTALL_PREFIX}" )
set( output_dir "${CMAKE_CURRENT_BINARY_DIR}" )

if( WIN32 )
  set( baseline_setup "call \"${install_dir}/setup_viame.bat\"" )
else()
  set( baseline_setup "source \"${install_dir}/setup_viame.sh\"" )
endif()

# `--introspect` imports each python implementation so that its defaults can
# be read. Without it the dump records an error for every python algorithm
# and `compare_registry.py` skips the entry -- which meant that an algorithm
# ported from C++ to python silently stopped having its config keys checked,
# 143 keys across 24 implementations. It costs about eight seconds against
# one; `startup:budget` measures the dump without it, which is what an
# everyday caller pays.
add_test(
  NAME "baseline:registry"
  COMMAND bash -c
    "${baseline_setup} && \
     viame registry-dump --json --introspect --output '${output_dir}/registry.json' && \
     '${Python3_EXECUTABLE}' '${baseline_dir}/compare_registry.py' \
       '${baseline_dir}/registry.json' '${output_dir}/registry.json' \
       --removed '${baseline_dir}/removed.json' \
       --pending '${baseline_dir}/pending.json'"
)

add_test(
  NAME "baseline:pipes"
  COMMAND bash -c
    "${baseline_setup} && \
     viame pipe-check --all --json --output '${output_dir}/pipes.json' && \
     '${Python3_EXECUTABLE}' '${baseline_dir}/compare_pipes.py' \
       '${baseline_dir}/pipes.json' '${output_dir}/pipes.json' \
       --removed '${baseline_dir}/removed_pipes.json'"
)

# The same two checks with **no GPU visible**.
#
# P0-T04 recorded the baseline from a CUDA build and flagged that a CPU
# build might provide a different set. It does not, and that is now checked
# rather than assumed: nothing in VIAME registers conditionally on CUDA --
# there is not a single `#if` in any `register_algorithms.cxx` or
# `register_processes.cxx`, and the only CUDA macros in the tree are compile
# definitions inside `plugins/darknet` and the vendored `remax` extension.
# The two pipelines `configs/pipelines/CMakeLists.txt` swaps between
# configurations differ by one config **value**, `gpu_list`, and name the
# same processes and implementations.
#
# So the contract is one contract, and these two say so on every run. What
# they would catch is a registration put behind a CUDA guard, or a python
# implementation whose module probes the device while importing -- which is
# how a CPU install would quietly provide less than the baseline promises.
add_test(
  NAME "baseline:registry:no_gpu"
  COMMAND bash -c
    "${baseline_setup} && \
     CUDA_VISIBLE_DEVICES= viame registry-dump --json --introspect \
       --output '${output_dir}/registry_no_gpu.json' && \
     '${Python3_EXECUTABLE}' '${baseline_dir}/compare_registry.py' \
       '${baseline_dir}/registry.json' '${output_dir}/registry_no_gpu.json' \
       --removed '${baseline_dir}/removed.json' \
       --pending '${baseline_dir}/pending.json'"
)

add_test(
  NAME "baseline:pipes:no_gpu"
  COMMAND bash -c
    "${baseline_setup} && \
     CUDA_VISIBLE_DEVICES= viame pipe-check --all --json \
       --output '${output_dir}/pipes_no_gpu.json' && \
     '${Python3_EXECUTABLE}' '${baseline_dir}/compare_pipes.py' \
       '${baseline_dir}/pipes.json' '${output_dir}/pipes_no_gpu.json' \
       --removed '${baseline_dir}/removed_pipes.json'"
)

set_property( TEST "baseline:registry:no_gpu" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:pipes:no_gpu" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:registry:no_gpu" PROPERTY TIMEOUT 900 )
set_property( TEST "baseline:pipes:no_gpu" PROPERTY TIMEOUT 1800 )

# One symbol, one definition. Two libraries defining the same mangled name
# link and load without a word, and the loader hands one of them to every
# caller in both -- which is how `ocv_windowed` came to be running
# `plugins/core`'s chipping, and `enhance_images` before it.
add_test(
  NAME "baseline:symbols"
  COMMAND "${Python3_EXECUTABLE}" "${baseline_dir}/check_symbols.py"
          "${install_dir}/lib"
)

set_property( TEST "baseline:symbols" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:symbols" PROPERTY TIMEOUT 300 )

# Runtime VIAME modules must not import cv2, including inside functions.
# Keep the historical test name so existing CI selectors continue to work.
add_test(
  NAME "baseline:lazy_cv2"
  COMMAND "${Python3_EXECUTABLE}" "${baseline_dir}/check_lazy_cv2.py"
          "${VIAME_SOURCE_DIR}/library"
          "${VIAME_SOURCE_DIR}/tools"
          "${VIAME_SOURCE_DIR}/plugins"
)

set_property( TEST "baseline:lazy_cv2" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:lazy_cv2" PROPERTY TIMEOUT 120 )

# The other half of the same guarantee, for the packages `packages/patches`
# patches rather than the modules VIAME writes. A submodule bump is where this
# rots: upstream adds a cv2 call to a file nothing patches, the patch still
# applies, the wheel still builds, and `opencv-python-headless` can never come
# out again. This found two such files in rf-detr the moment it was written.
add_test(
  NAME "baseline:fork_cv2"
  COMMAND "${Python3_EXECUTABLE}" "${baseline_dir}/check_fork_cv2.py"
          "${VIAME_PACKAGES_DIR}"
)

set_property( TEST "baseline:fork_cv2" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:fork_cv2" PROPERTY TIMEOUT 300 )

# A flag the README advertises but the build never declares is one a user can
# set and never notice doing nothing. Two had outlived their `option()`.
add_test(
  NAME "baseline:documented_flags"
  COMMAND "${Python3_EXECUTABLE}"
          "${baseline_dir}/check_documented_flags.py"
)
set_property( TEST "baseline:documented_flags" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:documented_flags" PROPERTY TIMEOUT 60 )

# A python process that is defined but not declared does not exist here: a
# package that declares anything is not scanned. Every merge from `main`,
# where registration is by import, is a chance to lose one.
add_test(
  NAME "baseline:declared_processes"
  COMMAND "${Python3_EXECUTABLE}"
          "${baseline_dir}/check_declared_processes.py"
)
set_property( TEST "baseline:declared_processes" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:declared_processes" PROPERTY TIMEOUT 60 )

# Which configs a wheel carries. 0.23.4 was published without twenty training
# configs because an output file name read as a model; the selector's tests
# existed nowhere and ran nowhere.
add_test(
  NAME "baseline:wheel_configs"
  COMMAND "${Python3_EXECUTABLE}"
          "${VIAME_SOURCE_DIR}/cmake/wheel/test_select_default_configs.py"
)
set_property( TEST "baseline:wheel_configs" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:wheel_configs" PROPERTY TIMEOUT 60 )

# The wheel's metadata, extras included, and the import rewrites that put
# the research forks inside `viame`: a rule that rewrites the wrong thing --
# `"sam3.1"` read as a module path -- fails nowhere at build time.
add_test(
  NAME "baseline:wheel_builder"
  COMMAND "${Python3_EXECUTABLE}"
          "${VIAME_SOURCE_DIR}/cmake/wheel/test_build_wheel.py"
)
set_property( TEST "baseline:wheel_builder" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:wheel_builder" PROPERTY TIMEOUT 60 )

add_test(
  NAME "baseline:vendor_fork"
  COMMAND "${Python3_EXECUTABLE}"
          "${VIAME_SOURCE_DIR}/cmake/viame/test_vendor_python_fork.py"
)
set_property( TEST "baseline:vendor_fork" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:vendor_fork" PROPERTY TIMEOUT 60 )

# VIAME's own python imports `viame.*`, never the pre-phase-11 `kwiver`
# names: the wheel has no `kwiver` package, and imports inside functions --
# where merges from `main` put them -- fail only when a pipeline reaches one.
add_test(
  NAME "baseline:no_kwiver_imports"
  COMMAND "${Python3_EXECUTABLE}"
          "${baseline_dir}/check_no_kwiver_imports.py"
)
set_property( TEST "baseline:no_kwiver_imports" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:no_kwiver_imports" PROPERTY TIMEOUT 60 )

add_test(
  NAME "baseline:fork_cv2_guard"
  COMMAND "${Python3_EXECUTABLE}"
          "${baseline_dir}/test_check_fork_cv2.py"
)
set_property( TEST "baseline:fork_cv2_guard" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:fork_cv2_guard" PROPERTY TIMEOUT 120 )

# What the CMake helpers put where. P8-T08 replaced those helpers, and a
# build that installs a header one directory to the left compiles, links,
# tests green and breaks the next person who includes it.
#
# The set comes from re-running the install and reading what it says it
# placed, not from listing the tree: VIAME shares its prefix with fletch,
# which puts thousands of headers of its own there, and `make install` only
# ever adds, so the tree holds whatever older builds left behind too. The
# re-run takes about two seconds because everything is already up to date.
set( manifest_extra "" )
if( VIAME_DOWNLOAD_MODELS AND VIAME_DOWNLOAD_MODELS-SEA-LION )
  string( APPEND manifest_extra " --extra '${baseline_dir}/install_sea_lion_svm.txt'" )
endif()
if( VIAME_DOWNLOAD_MODELS AND VIAME_ENABLE_ONNX
    AND ( VIAME_DOWNLOAD_MODELS-FAST-FDN-STEREO OR VIAME_DOWNLOAD_MODELS-DEFAULT-FISH OR VIAME_DOWNLOAD_MODELS-GFIT ) )
  string( APPEND manifest_extra " --extra '${baseline_dir}/install_stereo_onnx.txt'" )
endif()
if( VIAME_ENABLE_POSTGRESQL )
  set( pg_manifest "lib/viame/viame_postgresql${CMAKE_SHARED_MODULE_SUFFIX}\n" )
  file( WRITE "${output_dir}/postgresql-install.txt" "${pg_manifest}" )
  string( APPEND manifest_extra " --extra '${output_dir}/postgresql-install.txt'" )
endif()
if( VIAME_ENABLE_CUDA_KERNELS )
  string( APPEND manifest_extra " --extra '${baseline_dir}/install_cuda_kernels.txt'" )
endif()
if( VIAME_ENABLE_PYTORCH-SLEAP )
  string( APPEND manifest_extra " --extra '${baseline_dir}/install_sleap.txt'" )
endif()
add_test(
  NAME "baseline:install"
  COMMAND bash -c
    "\"${CMAKE_COMMAND}\" --install '${CMAKE_BINARY_DIR}' \
       > '${output_dir}/install.log' 2>&1 && \
     '${Python3_EXECUTABLE}' '${baseline_dir}/install_manifest.py' \
       '${output_dir}/install.log' --prefix '${install_dir}' \
       --check '${baseline_dir}/install.txt' ${manifest_extra}"
)

set_property( TEST "baseline:install" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:install" PROPERTY TIMEOUT 300 )

# Alone. It re-runs the install, which rewrites files in the prefix that
# every other test reads through `setup_viame.sh` -- `baseline:pipes` failed
# once under `-j3` for exactly that reason. Two seconds of one core.
set_property( TEST "baseline:install" PROPERTY RUN_SERIAL TRUE )

set_property( TEST "baseline:registry" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:pipes" PROPERTY LABELS BASELINE )
set_property( TEST "baseline:registry" PROPERTY TIMEOUT 900 )
set_property( TEST "baseline:pipes" PROPERTY TIMEOUT 1800 )
