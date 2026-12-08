#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options. INPUT is a multi-camera folder (left/right or
# left/center/right camera subfolders); mosaics are only built across the
# cameras at each time slice, so the cameras' views must overlap enough to
# be related by a homography (a planar or distant scene). The default points
# at the stereo pair shipped with VIAME, whose close-range parallax is too
# strong for that; point INPUT at your own overlapping cameras, or pass
# the folder as this script's first argument.
export INPUT=${1:-../example_imagery/camtrawl_example_image_set1}
export OUTPUT=output

# Extra resource utilization options
export TOTAL_GPU_COUNT=1
export PIPES_PER_GPU=1

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

viame run \
  -i "${INPUT}" -o "${OUTPUT}" -p auto --mosaic --xcamera-only \
  -gpus ${TOTAL_GPU_COUNT} -pipes-per-gpu ${PIPES_PER_GPU} \
  -install ${VIAME_INSTALL}
