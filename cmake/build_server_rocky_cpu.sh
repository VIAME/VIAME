#!/bin/bash

# VIAME Rocky Linux CPU-Only Build Script

# Debugging, logging, and options
set -x

# Source utility scripts
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/build_common_functions.sh"

export VIAME_SOURCE_DIR=/viame

# Extract version from RELEASE_NOTES.md
extract_viame_version $VIAME_SOURCE_DIR
export VIAME_BUILD_DIR=$VIAME_SOURCE_DIR/build
export VIAME_INSTALL_DIR=$VIAME_BUILD_DIR/install

# Install system dependencies and use more recent compiler
install_system_deps yum

# Install more modern CMAKE and OpenSSL from source
install_openssl
install_cmake

# Install Node.js for DIVE desktop build (npm ships bundled with Node)
install_nodejs 22

# Use GCC13 for build, matching build_server_rocky.sh. PyTorch 2.12 (built
# from source) requires GCC >= 11.3 and Rocky 8's gcc-toolset-11 tops out at
# 11.2.1; gcc-toolset-12 hits a -Wmaybe-uninitialized false positive in
# fbgemm's -Werror build, gcc-13 compiles it cleanly.
setup_gcc_toolset 13

# Update VIAME sub git sources
update_git_submodules $VIAME_SOURCE_DIR
setup_build_directory $VIAME_SOURCE_DIR

# Configure Paths [should be removed when no longer necessary by fletch]
setup_build_environment $VIAME_INSTALL_DIR "" "3.10"

# Configure VIAME using cache presets
cmake ../ \
  -C ../cmake/build_cmake_base.cmake \
  -C ../cmake/build_cmake_desktop.cmake \
  -C ../cmake/build_cmake_linux.cmake \
  -C ../cmake/build_cmake_cpu.cmake

# Build VIAME and setup libraries, pipe output to file. "none" keeps the
# CUDA and CUDNN runtime out of the package: the build image may carry a CUDA
# toolkit, and copying it added ~2.8 GB of unused libraries to the CPU tarball.
run_build_and_setup_libraries none > build_log.txt 2>&1

# Verify build success and create tarball
if verify_build_success build_log.txt; then
  TARBALL_NAME="VIAME-CPU-${VIAME_VERSION}-Linux-64Bit.tar.gz"

  # Run CRITICAL tests before packaging
  if ! run_critical_tests "$VIAME_BUILD_DIR" "$VIAME_INSTALL_DIR"; then
    TESTS_PASSED=false
  else
    TESTS_PASSED=true
  fi

  # A CPU build must not ship or link CUDA: mark the tarball broken if it does
  if ! verify_no_cuda_in_install "$VIAME_INSTALL_DIR"; then
    TESTS_PASSED=false
  fi

  prepare_linux_desktop_install install "$VIAME_SOURCE_DIR"
  create_install_tarball "CPU-$VIAME_VERSION" "Linux-64Bit"
  restore_linux_desktop_install install

  if [ "$TESTS_PASSED" = "false" ]; then
    rename_tarball_broken "$TARBALL_NAME" "VIAME-CPU-BROKEN.tar.gz"
  fi
else
  exit 1
fi
