#!/bin/bash

# Setup VIAME Paths (no need to run multiple times if you already ran it)

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Processing options: an image list, and user-initialized tracks for it in
# viame_csv format. Single-state entries (a box on one frame) are seeds the
# tracker extends; multi-state entries are kept as they are.

export INPUT_LIST=input_list.txt
export INPUT_TRACKS=../object_detector_training/training_data_mouss/seq1/groundtruth.csv
export OUTPUT_TRACKS=computed_tracks.csv

source ${VIAME_INSTALL}/setup_viame.sh

# Run pipeline

kwiver runner ${VIAME_INSTALL}/configs/pipelines/utility_track_selections_default_mask.pipe \
  -s input:video_filename=${INPUT_LIST} \
  -s detection_reader:file_name=${INPUT_TRACKS} \
  -s track_reader:file_name=${INPUT_TRACKS} \
  -s track_writer:file_name=${OUTPUT_TRACKS}
