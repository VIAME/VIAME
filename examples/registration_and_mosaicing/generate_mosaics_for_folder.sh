#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options. INPUT is a folder of image sequences (or of
# left/right camera subfolders); a mosaic is built for each sequence. The
# default points at a short image sequence shipped with VIAME.
export INPUT=../example_imagery/mouss_example_image_set1
export OUTPUT=output

# Extra resource utilization options
export TOTAL_GPU_COUNT=1
export PIPES_PER_GPU=1

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

viame run \
  -i "${INPUT}" -o "${OUTPUT}" -p auto --mosaic \
  -gpus ${TOTAL_GPU_COUNT} -pipes-per-gpu ${PIPES_PER_GPU} \
  -install ${VIAME_INSTALL}
