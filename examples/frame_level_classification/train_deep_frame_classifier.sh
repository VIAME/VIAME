#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options
# Training data: a list of folders, each holding images and their
# groundtruth, plus the category labels to train
export INPUT_LIST=training_list.txt
export LABEL_FILE=labels.txt

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

# Adjust log level
export KWIVER_DEFAULT_LOG_LEVEL=info

viame train \
  --input-list ${INPUT_LIST} --labels ${LABEL_FILE} \
  -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
  --threshold 0.0 "$@"
