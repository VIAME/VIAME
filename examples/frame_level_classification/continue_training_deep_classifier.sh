#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options
# Training data folder: labels.txt plus one subfolder of images and
# groundtruth per sequence (see README). It can also be a list of such
# folders or videos, with the labels file beside the list.
export INPUT_DIRECTORY=training_data
# Seed model: the pack written by training, or an unpacked folder
if [ -f trained_model.zip ]; then
  export INITIAL_MODEL=trained_model.zip
elif [ -d trained_model ]; then
  export INITIAL_MODEL=trained_model
else
  export INITIAL_MODEL=category_models/trained_classifier.zip
fi

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

# Adjust log level
export KWIVER_DEFAULT_LOG_LEVEL=info

if [ -f ${INITIAL_MODEL} ]; then
  viame train \
    -i ${INPUT_DIRECTORY} \
    -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
    --init-weights ${INITIAL_MODEL} \
    --threshold 0.0 "$@"
elif [ -d deep_training ]; then
  viame train \
    -i ${INPUT_DIRECTORY} \
    -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
    --continue \
    --threshold 0.0 "$@"
else
  echo "Initial model or in progress training folder does not exist, exiting"
fi
