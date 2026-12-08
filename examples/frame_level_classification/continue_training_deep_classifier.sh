#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Core processing options
export INPUT_LIST=training_list.txt
export LABEL_FILE=labels.txt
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
    --input-list ${INPUT_LIST} --labels ${LABEL_FILE} \
    -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
    --init-weights ${INITIAL_MODEL} \
    --threshold 0.0 "$@"
elif [ -d deep_training ]; then
  viame train \
    --input-list ${INPUT_LIST} --labels ${LABEL_FILE} \
    -c ${VIAME_INSTALL}/configs/pipelines/train_frame_classifier_netharn_efficientnet.conf \
    --continue \
    --threshold 0.0 "$@"
else
  echo "Initial model or in progress training folder does not exist, exiting"
fi
