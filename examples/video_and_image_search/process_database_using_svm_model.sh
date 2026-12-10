#!/bin/bash

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

source ${VIAME_INSTALL}/setup_viame.sh

# Folder of .svm models to apply: exported from a search (Query, Export IQR
# Model) or trained by ../object_detector_training/train_svm_over_generic_dets.sh.
# The script's first argument, if given, overrides it.
export MODEL_DIR=${1:-trained_model}

if ! ls ${MODEL_DIR}/*.svm > /dev/null 2>&1; then
  echo "Error: No .svm models found in ${MODEL_DIR}, export or train one first."
  exit 1
fi

# This pipeline reads the stored tracks and descriptors of the file-backed
# index 'viame index add' builds. VIDEO_NAME is the indexed stream to process,
# the basename of its video or image list. DATABASE_DIR is the index folder;
# the second argument overrides it.
export VIDEO_NAME=ingest_list
export DATABASE_DIR=${2:-database}

if [ ! -f ${DATABASE_DIR}/${VIDEO_NAME}_tracks.csv ]; then
  echo "Error: No index of ${VIDEO_NAME} found in ${DATABASE_DIR}, build one with 'viame index add' first."
  exit 1
fi

viame runner ${VIAME_INSTALL}/configs/pipelines/database_apply_svm_models_file.pipe \
      -s reader:file_name=${DATABASE_DIR}/${VIDEO_NAME}_tracks.csv \
      -s descriptors:indexed_descriptor_file=${DATABASE_DIR}/${VIDEO_NAME}_descriptors.csv \
      -s svm_refiner:refiner:svm_refiner:model_dir=${MODEL_DIR}
