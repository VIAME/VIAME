#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options
# Training data folder: labels.txt plus one subfolder of images and
# groundtruth per sequence (see README). It can also be a list of such
# folders or videos, with the labels file beside the list.
export INPUT_DIRECTORY=training_data

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

# Adjust log level
export KWIVER_DEFAULT_LOG_LEVEL=info

viame train \
  -i ${INPUT_DIRECTORY} \
  -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
  --threshold 0.0 "$@"
