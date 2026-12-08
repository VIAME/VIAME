#!/bin/sh

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Folder of videos (or of image sequence folders) to summarize and index.
# The default points at a short image sequence shipped with VIAME.
export INPUT_DIRECTORY=../example_imagery/mouss_example_image_set1

source ${VIAME_INSTALL}/setup_viame.sh

viame run --init -d "${INPUT_DIRECTORY}" \
  --detection-plots \
  -plot-threshold 0.25 -frate 2 -plot-smooth 2 \
  -p pipelines/index_generic.pipe --build-index
