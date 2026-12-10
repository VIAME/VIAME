#!/bin/bash

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

source ${VIAME_INSTALL}/setup_viame.sh

# Folder of .svm models to apply: exported from a search (Query, Export IQR
# Model) or trained by ../object_detector_training/train_svm_over_generic_dets.sh. The script's
# first argument, if given, overrides it.
export MODEL_DIR=${1:-trained_model}

if ! ls ${MODEL_DIR}/*.svm > /dev/null 2>&1; then
  echo "Error: No .svm models found in ${MODEL_DIR}, export or train one first."
  exit 1
fi

viame ${VIAME_INSTALL}/configs/pipelines/detector_svm_over_generic_proposals.pipe \
      -s input:video_filename=ingest_list.txt \
      -s svm_refiner:refiner:svm_refiner:model_dir=${MODEL_DIR}
