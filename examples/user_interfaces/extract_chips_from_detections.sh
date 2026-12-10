#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Input and output folders. INPUT can be a folder of videos or of image
# sequence folders, with viame_csv annotations alongside each video or
# in each sequence folder. The default points at sample data shipped
# with VIAME (one folder of images plus annotations per sequence).
export INPUT=../object_detector_training/training_data_mouss
export OUTPUT=frames
export PIPELINE=pipelines/filter_extract_chips.pipe

# The default frame rate is only used when the csvs alongside videos
# do not contain frame rates, otherwise the CSV frame rate is used.
export DEFAULT_FRAME_RATE=5

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

viame run \
  -i ${INPUT} -o ${OUTPUT} -frate ${DEFAULT_FRAME_RATE} \
  -p ${PIPELINE} -auto-detect-gt viame_csv
