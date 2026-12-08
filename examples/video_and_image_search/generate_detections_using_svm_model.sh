#!/bin/bash

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

source ${VIAME_INSTALL}/setup_viame.sh

# Folder of .svm models to apply, e.g. exported from a search (Query, Export IQR Model)
export MODEL_DIR=trained_model

if ! ls ${MODEL_DIR}/*.svm > /dev/null 2>&1; then
  echo "Error: No .svm models found in ${MODEL_DIR}, export a model from a search first."
  exit 1
fi

viame ${VIAME_INSTALL}/configs/pipelines/detector_svm_over_generic_proposals.pipe \
      -s input:video_filename=ingest_list.txt \
      -s svm_refiner:refiner:svm_refiner:model_dir=${MODEL_DIR}
