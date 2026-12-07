# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

def __sprokit_register__():
    from kwiver.sprokit.pipeline import process_factory

    module_name = 'python:opencv.opencv_processes'

    if process_factory.is_process_module_loaded( module_name ):
        return

    from viame.opencv import multimodal_registration
    from viame.opencv import fft_filter_based_on_ref

    multimodal_registration.__sprokit_register__()

    # The loader never calls this package-level hook; the module registers
    # itself (see its __sprokit_register__), this only forwards to it.
    fft_filter_based_on_ref.__sprokit_register__()

    from . import stereo_processes
    stereo_processes.__sprokit_register__()

    process_factory.mark_process_module_as_loaded( module_name )


def __vital_algorithm_register__():
    """Register vital algorithm implementations."""
    try:
        from viame.opencv import watershed_segmenter
        watershed_segmenter.__vital_algorithm_register__()
    except ImportError:
        pass
