#!/bin/sh

# Setup VIAME Paths (no need to run multiple times if you already ran it)

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

# Images to register and mosaic, in sequence order. The default selects the
# first ten frames of a camera sequence shipped with VIAME.
export INPUT_IMAGE_PATTERN="../example_imagery/camtrawl_example_image_set1/left/0370*.jpg"

source ${VIAME_INSTALL}/setup_viame.sh 

export KWIVER_DEFAULT_LOG_LEVEL=error

# Run pipelines

ls ${INPUT_IMAGE_PATTERN} > input_list.txt

viame ${VIAME_INSTALL}/configs/pipelines/register_using_homographies.pipe \
      -s input:video_filename=input_list.txt || exit 1

python ${VIAME_INSTALL}/configs/mosaic.py first_mosaic.png output-homog.txt input_list.txt --step 1
