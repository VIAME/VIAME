#!/bin/sh

# VIAME Installation Location
export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Setup VIAME Paths (no need to run multiple times if you already ran it)
source ${VIAME_INSTALL}/setup_viame.sh

# Input image lists for each camera, stereo calibration, and output folder
export LEFT_IMAGE_LIST=cam1_images.txt
export RIGHT_IMAGE_LIST=cam2_images.txt
export CALIBRATION_FILE=calibration_matrices.npz
export OUTPUT_DIRECTORY=depth_maps

mkdir -p ${OUTPUT_DIRECTORY}

# Run pipeline
viame ${VIAME_INSTALL}/configs/pipelines/stereo_compute_rectified_disparity.pipe \
      -s input1:video_filename=${LEFT_IMAGE_LIST} \
      -s input2:video_filename=${RIGHT_IMAGE_LIST} \
      -s depth_map:computer:ocv_stereo_disparity:calibration_file=${CALIBRATION_FILE} \
      -s output:file_name_template=${OUTPUT_DIRECTORY}/map%06d.png "$@"
