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

# This pipeline reads the stored tracks and descriptors from a PostgreSQL-backed
# index, built with 'viame index add ... --backend postgres'. VIDEO_NAME is the
# indexed stream to process, the basename of its video or image list.
# DATABASE_DIR is the index folder; the second argument overrides it.
export VIDEO_NAME=ingest_list
export DATABASE_DIR=${2:-database}

if [ ! -d ${DATABASE_DIR}/SQL ]; then
  echo "Error: No PostgreSQL index found in ${DATABASE_DIR}, build one with --backend postgres first."
  exit 1
fi

# Start the index's database server for the run, and stop it afterwards
python ${VIAME_INSTALL}/configs/database.py start ${DATABASE_DIR}

viame ${VIAME_INSTALL}/configs/pipelines/database_apply_svm_models.pipe \
      -s reader:reader:db:video_name=${VIDEO_NAME} \
      -s descriptors:video_name=${VIDEO_NAME} \
      -s svm_refiner:refiner:svm_refiner:model_dir=${MODEL_DIR}
status=$?

python ${VIAME_INSTALL}/configs/database.py stop ${DATABASE_DIR}
exit ${status}
