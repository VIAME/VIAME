#!/bin/sh

# VIAME Installation Location
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Setup VIAME Paths (no need to run multiple times if you already ran it)
source ${VIAME_INSTALL}/setup_viame.sh

# Input image lists and stereo calibration
export LEFT_IMAGE_LIST=cam1_images.txt
export RIGHT_IMAGE_LIST=cam2_images.txt
export CALIBRATION_FILE=calibration_matrices.npz

# Annotations (VIAME CSV) for each camera, with head/tail keypoints on the
# fish to measure; tracks with the same ID in both files are a stereo pair.
# Replace these with your own annotations. The defaults are the tracks written
# by the measure_via_default_fish example, so run that first.
export LEFT_ANNOTATIONS=computed_tracks1.csv
export RIGHT_ANNOTATIONS=computed_tracks2.csv

# Output annotations with lengths added
export LEFT_OUTPUT=measured_tracks1.csv
export RIGHT_OUTPUT=measured_tracks2.csv

# Run pipeline
viame ${VIAME_INSTALL}/configs/pipelines/stereo_measure_current_annots_default.pipe \
      -s input1:video_filename=${LEFT_IMAGE_LIST} \
      -s input2:video_filename=${RIGHT_IMAGE_LIST} \
      -s measurer:calibration_file=${CALIBRATION_FILE} \
      -s track_reader1:file_name=${LEFT_ANNOTATIONS} \
      -s track_reader2:file_name=${RIGHT_ANNOTATIONS} \
      -s track_writer1:file_name=${LEFT_OUTPUT} \
      -s track_writer2:file_name=${RIGHT_OUTPUT} "$@"
