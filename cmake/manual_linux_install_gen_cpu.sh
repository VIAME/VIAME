#!/bin/bash

# clean build env
docker stop viame_cpu_installer_zip || true && docker rm --force viame_cpu_installer_zip || true
rm -rf viame-src-clone || true

git clone https://github.com/VIAME/VIAME.git viame-src-clone
cd viame-src-clone

# Extract version from RELEASE_NOTES.md (first token of first line)
VIAME_VERSION=$(head -n 1 RELEASE_NOTES.md | awk '{print $1}')

# stand up a new docker build env
# Plain Rocky 8, not an nvidia/cuda image: with no CUDA toolkit present,
# nothing in the CPU build can detect nvcc and compile or link CUDA code,
# and no CUDA runtime can be copied into the package.
docker pull rockylinux/rockylinux:8
chmod +x cmake/build_server_rocky_cpu.sh
# Docker's default 64 MB /dev/shm is too small for the netharn training test:
# torch collate allocates batch tensors there and one batch does not fit.
# No --runtime=nvidia: this is a CPU-only build, so the CRITICAL tests should
# run without a GPU, and the runtime fails outright on hosts with a faulted GPU.
docker run -td --shm-size=8g --name viame_cpu_installer_zip rockylinux/rockylinux:8 bash
cd ../
docker cp viame-src-clone viame_cpu_installer_zip:/viame/

# run the build script in the fresh docker environment
docker exec -i viame_cpu_installer_zip ./viame/cmake/build_server_rocky_cpu.sh

# copy out final installer and build log — fall back to BROKEN tarball
# when critical tests failed so we still get the artifact out
docker cp viame_cpu_installer_zip:/viame/build/VIAME-CPU-${VIAME_VERSION}-Linux-64Bit.tar.gz . \
  || docker cp viame_cpu_installer_zip:/viame/build/VIAME-CPU-BROKEN.tar.gz .
docker cp viame_cpu_installer_zip:/viame/build/build_log.txt .
