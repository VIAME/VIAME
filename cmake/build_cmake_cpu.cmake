# VIAME CMake CPU-Only Configuration
# Settings for CPU-only builds (no CUDA)
#
# Usage: cmake -C viame_cmake_base.cmake -C viame_cmake_desktop.cmake -C viame_cmake_cpu.cmake ...
#
# FORCE is required: build_cmake_base.cmake turns these ON first, and neither
# "cmake -C" nor include_cmake_preset() lets a later non-FORCE set() override it.

# Disable CUDA
set(VIAME_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA" FORCE)
set(VIAME_ENABLE_CUDNN OFF CACHE BOOL "Enable cuDNN" FORCE)

# Disable CUDA-dependent features
set(VIAME_ENABLE_TENSORRT OFF CACHE BOOL "Enable TensorRT plugins" FORCE)
set(VIAME_ENABLE_PYTORCH-LEARN OFF CACHE BOOL "Enable learning/training" FORCE)
set(VIAME_ENABLE_PYTORCH-ULTRALYTICS OFF CACHE BOOL "Enable Ultralytics" FORCE)
