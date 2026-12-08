#!/bin/bash

export VIAME_INSTALL="$(cd "$(dirname ${BASH_SOURCE[0]})" && pwd)/../.."

source ${VIAME_INSTALL}/setup_viame.sh

# Existing detections to describe, a VIAME CSV for the images in ingest_list.txt.
# The default is the sample detection file shipped for these images.
export INPUT_DETECTIONS=../scoring_and_evaluation/detections.csv

viame index add -l ingest_list.txt -id ${INPUT_DETECTIONS} \
  --method existing -install ${VIAME_INSTALL}
