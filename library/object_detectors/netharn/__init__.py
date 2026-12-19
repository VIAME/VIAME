# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""The netharn detector.

From `viame.pytorch` in P2-T05. Installed only with `VIAME_ENABLE_PYTORCH-NETHARN`, so its
declarations exist only in a build that has it.
"""

# ----------------------------------------------------------------------------
# What this package provides, without importing any of it.
#
# Each entry is ( interface, name, description, "module:Class" ).
__vital_algorithm_declarations__ = [
    ( "image_object_detector", "netharn",
      "PyTorch Netharn detection routine",
      "viame.object_detectors.netharn.netharn_detector:NetharnDetector" ),
    ( "train_detector", "netharn",
      "PyTorch NetHarn detection training routine",
      "viame.object_detectors.netharn.netharn_trainer:NetHarnTrainer" ),
]


# ----------------------------------------------------------------------------
# imgaug, by its own name.
#
# netharn augments through imgaug, and hands the augmenters to kwimage, which
# recognises them by type against whatever `import imgaug` gives *it*. So
# netharn must use that same module rather than `viame.imgaug` by its
# vendored name, or kwimage takes an augmenter for a plain function and calls
# it with the wrong arguments. Where no imgaug is installed -- a pip-installed
# wheel; PyPI's 0.4.0 does not run on numpy 2 -- the name is pointed at the
# copy vendored here, for every importer at once.
def _imgaug_by_its_own_name():
    import importlib.util
    if importlib.util.find_spec("imgaug") is not None:
        return
    if importlib.util.find_spec("viame.imgaug") is None:
        return
    from viame.utilities.module_aliases import install
    install({"imgaug": "viame.imgaug"})


_imgaug_by_its_own_name()
