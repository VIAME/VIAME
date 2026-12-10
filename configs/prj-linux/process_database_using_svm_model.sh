#!/bin/bash

# Path to VIAME installation
export VIAME_INSTALL=/opt/noaa/viame

# Setup paths and run command
source ${VIAME_INSTALL}/setup_viame.sh

viame runner "${VIAME_INSTALL}/configs/pipelines/database_apply_svm_models_file.pipe" \
      -s reader:file_name=database/ingest_list_tracks.csv \
      -s descriptors:indexed_descriptor_file=database/ingest_list_descriptors.csv
