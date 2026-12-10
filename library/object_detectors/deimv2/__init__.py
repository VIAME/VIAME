# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""DEIMv2 detector training. Its exported model runs on the ONNX detector.

Installed only with `VIAME_ENABLE_PYTORCH-DEIMV2`, so its declarations exist
only in a build that has it.
"""

# ----------------------------------------------------------------------------
# What this package provides, without importing any of it.
#
# Each entry is ( interface, name, description, "module:Class" ).
__vital_algorithm_declarations__ = [
    ( "train_detector", "deimv2",
      "PyTorch DEIMv2 detection training routine",
      "viame.object_detectors.deimv2.deimv2_trainer:DEIMv2Trainer" ),
]
