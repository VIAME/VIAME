# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

from viame.algo import (
    DetectedObjectSetOutput,
    ImageObjectDetector,
    TrainDetector
)

from viame.types import (
    Image, ImageContainer,
    BoundingBoxD, CategoryHierarchy,
    DetectedObjectSet, DetectedObject, DetectedObjectType
)

from viame.utilities.compat import strtobool
from shutil import copyfile

import argparse
import numpy as np
import torch
import pickle
import os
import shutil
import signal
import sys
import subprocess
import threading
import time
import random
import math

from viame.object_detectors.base import safe_crop, recurse_copy, report_cuda_errors
from viame.object_detectors.base import training_stop_file
from viame import image_kernels


class NetHarnTrainer( TrainDetector ):
    """
    Implementation of TrainDetector class
    """
    def __init__( self ):
        TrainDetector.__init__( self )

        # Kept short to reduce output path lengths (Windows MAX_PATH)
        self._identifier = "netharn"
        self._mode = "detector"
        self._arch = ""
        self._seed_model = ""
        self._train_directory = "deep_training"
        self._output_prefix = "custom_cfrnn"
        self._output_plots = True
        self._pipeline_template = ""
        self._gpu_count = -1
        self._tmp_training_file = "training_truth.json"
        self._tmp_validation_file = "validation_truth.json"
        self._augmentation = "complex"
        self._scale_jitter = "0.2"
        self._gravity = "0"
        self._gt_frames_only = False
        self._chip_width = "640"
        self._chip_height = "-1"
        self._chip_overlap = "0.20"
        self._chip_method = "use_box"
        self._chip_extension = ".png"
        self._chip_expansion = 1.0
        self._max_epochs = "50"
        self._batch_size = "auto"
        self._bstep = "4"
        # DETR fine-tuning stability: per-component lr multipliers applied to
        # the pretrained trunk. 0 freezes that group (AdamW decouples weight
        # decay by lr, so a zero lr updates nothing). Defaults match detect_fit.
        self._backbone_lr_mult = "0.1"
        self._stem_lr_mult = "0.01"
        self._learning_rate = "auto"
        self._optimizer = "auto"
        self._scheduler = "auto"
        self._batches_per_epoch = "auto"
        self._vali_batches_per_epoch = "auto"
        self._timeout = "1209600"
        self._epoch_ignore_count = "2"
        self._train_workers = "4"
        self._backbone = ""
        self._pipeline_template = ""
        self._categories = []
        self._max_scale_wrt_chip = 2.0
        self._no_format = False
        self._allow_unicode = "auto" if os.name == "nt" else "False"
        self._aux_image_labels = ""
        self._aux_image_extensions = ""
        self._area_lower_bound = 0
        self._area_upper_bound = 0
        self._border_exclude = -1
        self._detector_model = ""
        self._detector_type = "netharn"
        self._detector_config = ""
        self._detector_config_file = ""
        self._detector_gpu_count = "auto"
        self._detector_instances_per_gpu = "auto"
        self._detector = None
        self._detectors = []
        self._min_overlap_for_association = 0.90
        self._max_overlap_for_negative = 0.05
        self._max_neg_per_frame = 5
        self._negative_category = "background"
        self._reduce_category = ""
        self._scale_type_file = ""
        self._multi_output = False
        self._segmentation_head = False
        self._keypoints = False
        self._keypoint_names = "head,tail"
        self._native_seed_model = ""

    def _is_detr_arch( self ):
        return self._arch.lower().startswith( ( "rfdetr", "rf_detr" ) )

    def get_configuration( self ):
        # Inherit from the base class
        cfg = super( TrainDetector, self ).get_configuration()

        cfg.set_value( "identifier", self._identifier )
        cfg.set_value( "mode", self._mode )
        cfg.set_value( "arch", self._arch )
        cfg.set_value( "seed_model", self._seed_model )
        cfg.set_value( "train_directory", self._train_directory )
        cfg.set_value( "output_prefix", self._output_prefix )
        cfg.set_value( "output_plots", str( self._output_plots ) )
        cfg.set_value( "pipeline_template", self._pipeline_template )
        cfg.set_value( "gpu_count", str( self._gpu_count ) )
        cfg.set_value( "gt_frames_only", str( self._gt_frames_only ) )
        cfg.set_value( "augmentation", str( self._augmentation ) )
        cfg.set_value( "scale_jitter", str( self._scale_jitter ) )
        cfg.set_value( "gravity", str( self._gravity ) )
        cfg.set_value( "chip_width", str( self._chip_width ) )
        cfg.set_value( "chip_height", str( self._chip_height ) )
        cfg.set_value( "chip_overlap", str( self._chip_overlap ) )
        cfg.set_value( "chip_method", str( self._chip_method ) )
        cfg.set_value( "chip_extension", self._chip_extension )
        cfg.set_value( "chip_expansion", str( self._chip_expansion ) )
        cfg.set_value( "max_epochs", str( self._max_epochs ) )
        cfg.set_value( "batch_size", self._batch_size )
        cfg.set_value( "bstep", self._bstep )
        cfg.set_value( "backbone_lr_mult", str( self._backbone_lr_mult ) )
        cfg.set_value( "stem_lr_mult", str( self._stem_lr_mult ) )
        cfg.set_value( "learning_rate", self._learning_rate )
        cfg.set_value( "optimizer", self._optimizer )
        cfg.set_value( "scheduler", self._scheduler )
        cfg.set_value( "batches_per_epoch", self._batches_per_epoch )
        cfg.set_value( "vali_batches_per_epoch", self._vali_batches_per_epoch )
        cfg.set_value( "timeout", self._timeout )
        cfg.set_value( "epoch_ignore_count", self._epoch_ignore_count )
        cfg.set_value( "train_workers", self._train_workers )
        cfg.set_value( "backbone", self._backbone )
        cfg.set_value( "pipeline_template", self._pipeline_template )
        cfg.set_value( "max_scale_wrt_chip", str( self._max_scale_wrt_chip ) )
        cfg.set_value( "no_format", str( self._no_format ) )
        cfg.set_value( "allow_unicode", str( self._allow_unicode ) )
        cfg.set_value( "aux_image_labels", str( self._aux_image_labels ) )
        cfg.set_value( "aux_image_extensions", str( self._aux_image_extensions ) )
        cfg.set_value( "area_lower_bound", str( self._area_lower_bound ) )
        cfg.set_value( "area_upper_bound", str( self._area_upper_bound ) )
        cfg.set_value( "border_exclude", str( self._border_exclude ) )
        cfg.set_value( "detector_model", str( self._detector_model ) )
        cfg.set_value( "detector_type", self._detector_type )
        cfg.set_value( "detector_config", self._detector_config )
        cfg.set_value( "detector_config_file", self._detector_config_file )
        cfg.set_value( "detector_gpu_count", str( self._detector_gpu_count ) )
        cfg.set_value( "detector_instances_per_gpu",
                       str( self._detector_instances_per_gpu ) )
        cfg.set_value( "max_neg_per_frame", str( self._max_neg_per_frame ) )
        cfg.set_value( "negative_category", self._negative_category )
        cfg.set_value( "reduce_category", self._reduce_category )
        cfg.set_value( "scale_type_file", self._scale_type_file )
        cfg.set_value( "multi_output", str( self._multi_output ) )
        cfg.set_value( "segmentation_head", str( self._segmentation_head ) )
        cfg.set_value( "keypoints", str( self._keypoints ) )
        cfg.set_value( "keypoint_names", self._keypoint_names )
        cfg.set_value( "native_seed_model", self._native_seed_model )

        return cfg

    @report_cuda_errors("NetHarnTrainer initialization")
    def set_configuration( self, cfg_in ):
        cfg = self.get_configuration()
        cfg.merge_config( cfg_in )

        # Read configs from file
        self._identifier = str( cfg.get_value( "identifier" ) )
        self._mode = str( cfg.get_value( "mode" ) )
        self._arch = str( cfg.get_value( "arch" ) )
        self._seed_model = str( cfg.get_value( "seed_model" ) )
        self._train_directory = str( cfg.get_value( "train_directory" ) )
        self._output_prefix = str( cfg.get_value( "output_prefix" ) )
        self._output_plots = strtobool( cfg.get_value( "output_plots" ) )
        self._pipeline_template = str( cfg.get_value( "pipeline_template" ) )
        self._gpu_count = int( cfg.get_value( "gpu_count" ) )
        self._gt_frames_only = strtobool( cfg.get_value( "gt_frames_only" ) )
        self._augmentation = str( cfg.get_value( "augmentation" ) )
        self._scale_jitter = str( cfg.get_value( "scale_jitter" ) )
        self._gravity = str( cfg.get_value( "gravity" ) )
        self._chip_width = str( cfg.get_value( "chip_width" ) )
        self._chip_height = str( cfg.get_value( "chip_height" ) )
        self._chip_overlap = str( cfg.get_value( "chip_overlap" ) )
        self._chip_method = str( cfg.get_value( "chip_method" ) )
        self._chip_extension = str( cfg.get_value( "chip_extension" ) )
        self._chip_expansion = float( cfg.get_value( "chip_expansion" ) )
        self._max_epochs = str( cfg.get_value( "max_epochs" ) )
        self._batch_size = str( cfg.get_value( "batch_size" ) )
        self._learning_rate = str( cfg.get_value( "learning_rate" ) )
        self._optimizer = str( cfg.get_value( "optimizer" ) )
        self._bstep = str( cfg.get_value( "bstep" ) )
        self._backbone_lr_mult = str( cfg.get_value( "backbone_lr_mult" ) )
        self._stem_lr_mult = str( cfg.get_value( "stem_lr_mult" ) )
        self._scheduler = str( cfg.get_value( "scheduler" ) )
        self._batches_per_epoch = str( cfg.get_value( "batches_per_epoch" ) )
        self._vali_batches_per_epoch = \
            str( cfg.get_value( "vali_batches_per_epoch" ) )
        self._timeout = str( cfg.get_value( "timeout" ) )
        self._epoch_ignore_count = str( cfg.get_value( "epoch_ignore_count" ) )
        self._train_workers = str( cfg.get_value( "train_workers" ) )
        self._backbone = str( cfg.get_value( "backbone" ) )
        self._pipeline_template = str( cfg.get_value( "pipeline_template" ) )
        self._max_scale_wrt_chip = float( cfg.get_value( "max_scale_wrt_chip" ) )
        self._no_format = strtobool( cfg.get_value( "no_format" ) )
        self._allow_unicode = str( cfg.get_value( "allow_unicode" ) )
        self._aux_image_labels = str( cfg.get_value( "aux_image_labels" ) )
        self._aux_image_extensions = str( cfg.get_value( "aux_image_extensions" ) )
        self._area_lower_bound = float( cfg.get_value( "area_lower_bound" ) )
        self._area_upper_bound = float( cfg.get_value( "area_upper_bound" ) )
        self._border_exclude = float( cfg.get_value( "border_exclude" ) )
        self._detector_model = str( cfg.get_value( "detector_model" ) )
        self._detector_type = str( cfg.get_value( "detector_type" ) )
        self._detector_config = str( cfg.get_value( "detector_config" ) )
        self._detector_config_file = str( cfg.get_value( "detector_config_file" ) )
        self._detector_gpu_count = str( cfg.get_value( "detector_gpu_count" ) )
        self._detector_instances_per_gpu = \
            str( cfg.get_value( "detector_instances_per_gpu" ) )
        self._max_neg_per_frame = float( cfg.get_value( "max_neg_per_frame" ) )
        self._negative_category = str( cfg.get_value( "negative_category" ) )
        self._reduce_category = str( cfg.get_value( "reduce_category" ) )
        self._scale_type_file = str( cfg.get_value( "scale_type_file" ) )
        self._multi_output = strtobool( cfg.get_value( "multi_output" ) )
        self._segmentation_head = strtobool( cfg.get_value( "segmentation_head" ) )
        self._keypoints = strtobool( cfg.get_value( "keypoints" ) )
        self._keypoint_names = str( cfg.get_value( "keypoint_names" ) )
        self._native_seed_model = str( cfg.get_value( "native_seed_model" ) )

        # Check GPU-related variables
        gpu_memory_available = 0
        gpu_param_adj = 1

        if torch.cuda.is_available():
            if self._gpu_count < 0:
                self._gpu_count = torch.cuda.device_count()
                gpu_param_adj = self._gpu_count
            for i in range( self._gpu_count ):
                single_gpu_mem = torch.cuda.get_device_properties( i ).total_memory
                if gpu_memory_available == 0:
                    gpu_memory_available = single_gpu_mem
                else:
                    gpu_memory_available = min( gpu_memory_available, single_gpu_mem )

        if self._mode == "detector":
            if self._batch_size == "auto":
                if len( self._aux_image_labels ) > 0:
                    if gpu_memory_available >= 22e9:
                        self._batch_size = str( 2 * gpu_param_adj )
                    else:
                        self._batch_size = str( 1 * gpu_param_adj )
                elif gpu_memory_available > 9.5e9:
                    self._batch_size = str( 4 * gpu_param_adj )
                elif gpu_memory_available >= 7.5e9:
                    self._batch_size = str( 3 * gpu_param_adj )
                elif gpu_memory_available >= 4.5e9:
                    self._batch_size = str( 2 * gpu_param_adj )
                else:
                    self._batch_size = str( 1 * gpu_param_adj )
            if self._optimizer == "auto":
                self._optimizer = "adamw" if self._is_detr_arch() else "sgd"
            if self._learning_rate == "auto":
                self._learning_rate = str(
                  1e-4 if self._optimizer == "adamw" else 1e-3 )
            if self._scheduler == "auto":
                self._scheduler = "ReduceLROnPlateau-p2-c2"
        elif self._mode == "frame_classifier" or self._mode == "detection_refiner":
            if self._batch_size == "auto":
                if gpu_memory_available > 9.5e9:
                    self._batch_size = str( 64 * gpu_param_adj )
                elif gpu_memory_available >= 7.5e9:
                    self._batch_size = str( 32 * gpu_param_adj )
                elif gpu_memory_available >= 4.5e9:
                    self._batch_size = str( 16 * gpu_param_adj )
                else:
                    self._batch_size = str( 8 * gpu_param_adj )
            if self._optimizer == "auto":
                self._optimizer = "sgd"
            if self._learning_rate == "auto":
                self._learning_rate = str(
                  5e-4 * math.sqrt( float( self._batch_size ) / 64.0 ) )
            if self._scheduler == "auto":
                self._scheduler = "ReduceLROnPlateau-p3-c3"
        else:
            print( "Invalid mode string " + self._mode )
            return False

        # Make required directories and file streams
        if self._train_directory is not None:
            if not os.path.exists( self._train_directory ):
                os.mkdir( self._train_directory )
            self._training_file = os.path.join(
                self._train_directory, self._tmp_training_file )
            self._validation_file = os.path.join(
                self._train_directory, self._tmp_validation_file )
            self._chip_directory = os.path.join(
                self._train_directory, "image_chips" )
        else:
            self._training_file = self._tmp_training_file
            self._validation_file = self._tmp_validation_file

        from viame.modules import load_known_modules
        load_known_modules()

        if not self._no_format:
            self._training_writer = \
              DetectedObjectSetOutput.create( "coco" )
            self._validation_writer = \
              DetectedObjectSetOutput.create( "coco" )

            writer_conf = self._training_writer.get_configuration()
            writer_conf.set_value( "aux_image_labels", self._aux_image_labels )
            writer_conf.set_value( "aux_image_extensions", self._aux_image_extensions )
            self._training_writer.set_configuration( writer_conf )

            writer_conf = self._validation_writer.get_configuration()
            writer_conf.set_value( "aux_image_labels", self._aux_image_labels )
            writer_conf.set_value( "aux_image_extensions", self._aux_image_extensions )
            self._validation_writer.set_configuration( writer_conf )

            self._training_writer.open( self._training_file )
            self._validation_writer.open( self._validation_file )

        # Set default architecture if unset
        if not self._arch:
            if self._mode == "frame_classifier" or self._mode == "detection_refiner":
                self._arch = "resnet50"
            else:
                self._arch = "cascade"

        if self._mode == "detection_refiner" and not os.path.exists( self._chip_directory ):
            os.mkdir( self._chip_directory )

        # Load object detector(s) if enabled. Two ways to specify one:
        #   * detector_config_file = a standalone .conf with a full "detector:*"
        #     nested-algorithm block (any detector type, e.g. a windowed RF-DETR);
        #   * detector_model (+ detector_type / detector_config) for the simple
        #     single-detector case (detector_type defaults to "netharn").
        # detector_gpu_count / detector_instances_per_gpu decide how many
        # instances get built; see _resolve_detector_devices.
        self._detectors = []
        if self._detector_config_file or self._detector_model:
            devices = self._resolve_detector_devices()
            for device in devices:
                det = self._build_one_detector( device )
                if det is None:
                    print( "Unable to configure detector" )
                    return False
                self._detectors.append( det )
            self._detector = self._detectors[0]
            if len( self._detectors ) > 1:
                print( "Mining backgrounds with " + str( len( self._detectors ) ) +
                       " detectors on " + ", ".join( devices ) )

        # Load scale based on type file if enabled
        self._target_type_scales = dict()
        if self._scale_type_file:
            fin = open( self._scale_type_file, 'r' )
            for line in fin.readlines():
                line = line.rstrip()
                parsed_line = line.split()
                if len( parsed_line ) < 1:
                    continue
                target_area = float( parsed_line[-1] )
                type_str = str( ' '.join( parsed_line[:-1] ) )
                self._target_type_scales[type_str] = target_area

        # Other misc setting adjustments
        if self._chip_extension and self._chip_extension[0] != '.':
            self._chip_extension = '.' + self._chip_extension

        if int( self._chip_height ) <= 0:
            self._chip_height = self._chip_width
        if int( self._chip_width ) <= 0:
            self._chip_width = self._chip_height

        # Initialize persistent variables
        self._training_data = []
        self._validation_data = []
        self._sample_count = 0
        return True

    def check_configuration( self, cfg ):
        if not cfg.has_value( "identifier" ) or \
          len( cfg.get_value( "identifier") ) == 0:
            print( "A model identifier must be specified!" )
            return False
        return True

    def filter_truth( self, init_truth, categories ):
        filtered_truth = DetectedObjectSet()
        use_frame = True
        max_length = int( self._max_scale_wrt_chip * float( self._chip_width ) )
        for i, item in enumerate( init_truth ):
            if item.type is None:
                continue
            class_lbl = item.type.get_most_likely_class()
            if categories is not None and not categories.has_class_name( class_lbl ):
                if self._mode == "detection_refiner":
                    class_lbl = self._negative_category
                else:
                    continue
            if categories is not None:
                class_lbl = categories.get_class_name( class_lbl )
            elif class_lbl not in self._categories:
                self._categories.append( class_lbl )

            item.type = DetectedObjectType( class_lbl, 1.0 )

            if self._mode == "detector" and \
               ( item.bounding_box.width() > max_length or \
                 item.bounding_box.height() > max_length ):
                use_frame = False
                break

            filtered_truth.add( item )

        if self._gt_frames_only and len( init_truth ) == 0:
            use_frame = False

        return filtered_truth, use_frame

    def _resolve_detector_devices( self ):
        # One entry per background detector instance, or [None] to leave the
        # detector's own device setting alone. "auto" spreads over every visible
        # GPU and puts two instances on each, so one can occupy the card while
        # the other is in its python-side pre/post-processing.
        try:
            visible_gpus = torch.cuda.device_count()
        except Exception:
            visible_gpus = 0

        if visible_gpus <= 0:
            return [ None ]

        if self._detector_gpu_count.strip().lower() == "auto":
            gpu_count = visible_gpus
        else:
            gpu_count = int( float( self._detector_gpu_count ) )
            if gpu_count < 0:
                gpu_count = visible_gpus
        gpu_count = max( 1, min( gpu_count, visible_gpus ) )

        if self._detector_instances_per_gpu.strip().lower() == "auto":
            per_gpu = 2
        else:
            per_gpu = max( 1, int( float( self._detector_instances_per_gpu ) ) )

        if gpu_count * per_gpu <= 1:
            return [ None ]

        return [ "cuda:%d" % ( i % gpu_count )
                 for i in range( gpu_count * per_gpu ) ]

    def _build_one_detector( self, device ):
        # Build a single background detector. When device is not None, every
        # "*device" config key is set to it, pinning the instance to that GPU.
        if self._detector_config_file:
            from viame.config import read_config_file
            det_cfg = read_config_file( self._detector_config_file )
            if device is not None:
                for key in det_cfg.available_values():
                    if key.endswith( "device" ):
                        det_cfg.set_value( key, device )
            return ImageObjectDetector.set_nested_algo_configuration(
                "detector", det_cfg )
        elif self._detector_model:
            detector = ImageObjectDetector.create( self._detector_type )
            det_cfg = detector.get_configuration()
            # Point the detector at the model file using whichever key the
            # selected implementation exposes (netharn: "deployed",
            # rf_detr: "weight", onnx: "model").
            for model_key in ( "deployed", "weight", "net_config", "model_file",
                               "model" ):
                if det_cfg.has_value( model_key ):
                    det_cfg.set_value( model_key, self._detector_model )
                    break
            # Apply any extra "key=value;key=value" detector settings (e.g. the
            # rf_detr model_size / resolution / segmentation / threshold).
            if self._detector_config:
                for pair in self._detector_config.split( ";" ):
                    pair = pair.strip()
                    if "=" in pair:
                        key, value = pair.split( "=", 1 )
                        det_cfg.set_value( key.strip(), value.strip() )
            if device is not None:
                for key in det_cfg.available_values():
                    if key.endswith( "device" ):
                        det_cfg.set_value( key, device )
            if not detector.set_configuration( det_cfg ):
                return None
            return detector
        return None

    def compute_scale_factor( self, detections, min_scale = 0.10, max_scale = 10.0 ):
        cumulative = 0.0
        count = 0
        for i, item in enumerate( detections ):
            if item.type is None:
                continue
            class_lbl = item.type.get_most_likely_class()
            if not class_lbl in self._target_type_scales:
                continue
            box_width = item.bounding_box.width()
            box_height = item.bounding_box.height()
            box_area = float( box_width * box_height )
            if box_area < 1.0:
                continue
            cumulative += math.sqrt( self._target_type_scales[ class_lbl ] / box_area )
            count += 1
        if count == 0:
            output = 1.0
        else:
            output = cumulative / count
        if output >= max_scale:
            output = max_scale
        if output <= min_scale:
            output = min_scale
        print( "Computed image dim scale factor: " + str( output ) )
        return output

    def extract_chips_for_dets( self, image_files, truth_sets ):
        # Dispatch chip extraction serially, or across multiple GPU detectors.
        n_det = len( self._detectors )
        if n_det <= 1:
            detector = self._detectors[0] if self._detectors else None
            return self._extract_chips_range(
                image_files, truth_sets, range( len( image_files ) ), detector )

        # Partition frames round-robin, one worker thread per detector instance.
        # The heavy work (detector forward, image read/write) releases the GIL,
        # so instances overlap both across and within a GPU.
        from concurrent.futures import ThreadPoolExecutor
        all_indices = list( range( len( image_files ) ) )
        chunks = [ all_indices[k::n_det] for k in range( n_det ) ]

        def run_chunk( k ):
            return self._extract_chips_range(
                image_files, truth_sets, chunks[k], self._detectors[k] )

        output_files = []
        output_dets = []
        with ThreadPoolExecutor( max_workers=n_det ) as executor:
            for files, dets in executor.map( run_chunk, range( n_det ) ):
                output_files += files
                output_dets += dets
        return [ output_files, output_dets ]

    def _extract_chips_range( self, image_files, truth_sets, indices, detector ):
        from viame.utilities import imageops
        from viame import image_kernels
        output_files = []
        output_dets = []

        for i in indices:
            filename = image_files[ i ]
            groundtruth = truth_sets[ i ]
            detections = []
            scale = 1.0
            chip_index = 0

            if self._target_type_scales:
                scale = self.compute_scale_factor( groundtruth )

            if len( groundtruth ) > 0:
                img = imageops.read_image( filename )

                if len( np.shape( img ) ) < 2:
                    continue

                # Run the background detector on the NATIVE-resolution image
                # (matches the scale it was trained at), then map its boxes into
                # the scaled chip coordinate space used for cropping below.
                if detector is not None:
                    # Detectors see RGB at inference time, which is what
                    # `read_image` hands back, so the image goes in as read.
                    kw_image_container = ImageContainer( Image( img ) )
                    detections = detector.detect( kw_image_container )
                    if scale != 1.0:
                        for det in detections:
                            b = det.bounding_box
                            det.bounding_box = BoundingBoxD(
                                b.min_x() * scale, b.min_y() * scale,
                                b.max_x() * scale, b.max_y() * scale )

                img_max_x = np.shape( img )[1]
                img_max_y = np.shape( img )[0]

                # Scale the image for chip extraction (GSD normalization).
                if scale != 1.0:
                    img_max_x = int( scale * img_max_x )
                    img_max_y = int( scale * img_max_y )
                    img = image_kernels.resize(img, img_max_x, img_max_y)

            if len( groundtruth ) == 0 and len( detections ) == 0:
                continue

            overlaps = np.zeros( ( len( detections ), len( groundtruth ) ) )
            det_boxes = []

            for det in detections:
                bbox = det.bounding_box
                det_boxes.append( ( int( bbox.min_x() ),
                                    int( bbox.min_y() ),
                                    int( bbox.width() ),
                                    int( bbox.height() ) ) )

            for gi, gt in enumerate( groundtruth ):
                # Extract chip for this detection
                bbox = gt.bounding_box

                bbox_min_x = int( bbox.min_x() * scale )
                bbox_max_x = int( bbox.max_x() * scale )
                bbox_min_y = int( bbox.min_y() * scale )
                bbox_max_y = int( bbox.max_y() * scale )

                bbox_width = bbox_max_x - bbox_min_x
                bbox_height = bbox_max_y - bbox_min_y

                max_overlap = 0.0

                for j, det in enumerate( det_boxes ):

                    # Compute overlap between detection and truth
                    ( det_min_x, det_min_y, det_width, det_height ) = det

                    # Get the overlap rectangle
                    overlap_x0 = max( bbox_min_x, det_min_x )
                    overlap_y0 = max( bbox_min_y, det_min_y )
                    overlap_x1 = min( bbox_max_x, det_min_x + det_width )
                    overlap_y1 = min( bbox_max_y, det_min_y + det_height )

                    # Check if there is an overlap
                    if overlap_x1 - overlap_x0 <= 0 or overlap_y1 - overlap_y0 <= 0:
                        continue

                    # If yes, calculate the ratio of the overlap
                    det_area = float( det_width * det_height )
                    gt_area = float( bbox_width * bbox_height )
                    int_area = float( ( overlap_x1 - overlap_x0 ) * ( overlap_y1 - overlap_y0 ) )
                    overlap = min( int_area / det_area, int_area / gt_area )
                    overlaps[ j, gi ] = overlap

                    if overlap >= self._min_overlap_for_association and overlap > max_overlap:
                        max_overlap = overlap

                        bbox_min_x = det_min_x
                        bbox_min_y = det_min_y
                        bbox_max_x = det_min_x + det_width
                        bbox_max_y = det_min_y + det_height

                        bbox_width = det_width
                        bbox_height = det_height

                if self._chip_method == "fixed_width" or self._chip_method == "native_square":
                    if self._chip_method == "fixed_width":
                        chip_width = int( self._chip_width )
                        chip_height = int( self._chip_height )
                    else:
                        chip_width = max( bbox_width, bbox_height )
                        chip_height = chip_width
                    half_width = int( chip_width / 2 )
                    half_height = int( chip_height / 2 )

                    bbox_min_x = int( ( bbox_min_x + bbox_max_x ) / 2 ) - half_width
                    bbox_min_y = int( ( bbox_min_y + bbox_max_y ) / 2 ) - half_height
                    bbox_max_x = bbox_min_x + chip_width
                    bbox_max_y = bbox_min_y + chip_height

                    bbox_width = chip_width
                    bbox_height = chip_height

                if self._chip_expansion != 1.0:
                    bbox_width = int( bbox_width * self._chip_expansion )
                    bbox_height = int( bbox_height * self._chip_expansion )

                    bbox_min_x = int( ( bbox_min_x + bbox_max_x ) / 2 - bbox_width / 2 )
                    bbox_min_y = int( ( bbox_min_y + bbox_max_y ) / 2 - bbox_height / 2 )
                    bbox_max_x = bbox_min_x + bbox_width
                    bbox_max_y = bbox_min_y + bbox_height

                bbox_area = bbox_width * bbox_height

                if self._area_lower_bound > 0 and bbox_area < self._area_lower_bound:
                    continue
                if self._area_upper_bound > 0 and bbox_area > self._area_upper_bound:
                    continue

                if self._reduce_category and gt.type and \
                  gt.type.get_most_likely_class() == self._reduce_category and \
                  random.uniform( 0, 1 ) < 0.90:
                    continue

                if self._border_exclude > 0:
                    if bbox_min_x <= self._border_exclude:
                        continue
                    if bbox_min_y <= self._border_exclude:
                        continue
                    if bbox_max_x >= img_max_x - self._border_exclude:
                        continue
                    if bbox_max_y >= img_max_y - self._border_exclude:
                        continue

                crop = safe_crop( img, bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y )

                if crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue

                crop_str = ( '%07d_%05d' % ( i, chip_index ) ) + self._chip_extension
                chip_index = chip_index + 1
                new_file = os.path.join( self._chip_directory, crop_str )
                imageops.write_image( new_file, crop )

                # Set new box size for this detection
                gt.bounding_box = BoundingBoxD( 0, 0, np.shape( crop )[1], np.shape( crop )[0] )
                new_set = DetectedObjectSet()
                new_set.add( gt )

                output_files.append( new_file )
                output_dets.append( new_set )

            neg_count = 0

            for j, det in enumerate( detections ):

                if max( overlaps[j] ) >= self._max_overlap_for_negative:
                    continue

                bbox = det.bounding_box

                bbox_min_x = int( bbox.min_x() )
                bbox_max_x = int( bbox.max_x() )
                bbox_min_y = int( bbox.min_y() )
                bbox_max_y = int( bbox.max_y() )

                bbox_width = bbox_max_x - bbox_min_x
                bbox_height = bbox_max_y - bbox_min_y

                bbox_area = bbox_width * bbox_height

                if self._chip_method == "fixed_width" or self._chip_method == "native_square":
                    if self._chip_method == "fixed_width":
                        chip_width = int( self._chip_width )
                        chip_height = int( self._chip_height )
                    else:
                        chip_width = max( bbox_width, bbox_height )
                        chip_height = chip_width
                    half_width = int( chip_width / 2 )
                    half_height = int( chip_height / 2 )

                    bbox_min_x = int( ( bbox_min_x + bbox_max_x ) / 2 ) - half_width
                    bbox_min_y = int( ( bbox_min_y + bbox_max_y ) / 2 ) - half_height
                    bbox_max_x = bbox_min_x + chip_width
                    bbox_max_y = bbox_min_y + chip_height

                    bbox_width = chip_width
                    bbox_height = chip_height

                if self._chip_expansion != 1.0:
                    bbox_width = int( bbox_width * self._chip_expansion )
                    bbox_height = int( bbox_height * self._chip_expansion )

                    bbox_min_x = int( ( bbox_min_x + bbox_max_x ) / 2 - bbox_width / 2 )
                    bbox_min_y = int( ( bbox_min_y + bbox_max_y ) / 2 - bbox_height / 2 )
                    bbox_max_x = bbox_min_x + bbox_width
                    bbox_max_y = bbox_min_y + bbox_height

                if self._area_lower_bound > 0 and bbox_area < self._area_lower_bound:
                    continue
                if self._area_upper_bound > 0 and bbox_area > self._area_upper_bound:
                    continue

                if self._border_exclude > 0:
                    if bbox_min_x <= self._border_exclude:
                        continue
                    if bbox_min_y <= self._border_exclude:
                        continue
                    if bbox_max_x >= img_max_x - self._border_exclude:
                        continue
                    if bbox_max_y >= img_max_y - self._border_exclude:
                        continue

                # Handle random factor
                if self._max_neg_per_frame < 1.0 and random.uniform( 0, 1 ) >= self._max_neg_per_frame:
                    continue

                crop = safe_crop( img, bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y )

                if crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue

                crop_str = ( '%07d_%05d' % ( i, chip_index ) ) + self._chip_extension
                chip_index = chip_index + 1
                new_file = os.path.join( self._chip_directory, crop_str )
                imageops.write_image( new_file, crop )

                # Set new box size for this detection
                det.bounding_box = BoundingBoxD( 0, 0, np.shape( crop )[1], np.shape( crop )[0] )
                det.type = DetectedObjectType( self._negative_category, 1.0 )
                new_set = DetectedObjectSet()
                new_set.add( det )

                output_files.append( new_file )
                output_dets.append( new_set )

                # Check maximum negative count
                neg_count = neg_count + 1
                if self._max_neg_per_frame >= 1.0 and neg_count > self._max_neg_per_frame:
                    break

        return [ output_files, output_dets ]

    def add_data_from_disk( self, categories, train_files, train_dets, test_files, test_dets ):
        print("Number of selected test files : ", len(test_files))

        if self._no_format:
            return
        if len( train_files ) != len( train_dets ):
            print( "Error: train file and groundtruth count mismatch" )
            return
        if categories is not None:
            if self._detector is not None and not categories.has_class_name( self._negative_category ):
                categories.add_class( self._negative_category, "", -1 )
            self._categories = categories.all_class_names()
        if self._mode == "detection_refiner":
            [ train_files, train_dets ] = self.extract_chips_for_dets( train_files, train_dets )
            [ test_files, test_dets ] = self.extract_chips_for_dets( test_files, test_dets )
        for i in range( len( train_files ) + len( test_files ) ):
            if i < len( train_files ):
                filename = train_files[ i ]
                groundtruth, use_frame = self.filter_truth( train_dets[ i ], categories )
                if use_frame:
                    self._training_writer.write_set( groundtruth, os.path.abspath( filename ) )
            else:
                filename = test_files[ i-len( train_files ) ]
                groundtruth, use_frame = self.filter_truth( test_dets[ i-len( train_files ) ], categories )
                if use_frame:
                    self._validation_writer.write_set( groundtruth, os.path.abspath( filename ) )

    @report_cuda_errors("NetHarnTrainer training")
    def update_model( self ):
        if not self._no_format:
            self._training_writer.complete()
            self._validation_writer.complete()

        gpu_string = ','.join([ str(i) for i in range(0,self._gpu_count) ])

        cmd = [ "python.exe" if os.name == 'nt' else "python", "-m" ]

        if self._mode == "frame_classifier" or self._mode == "detection_refiner":
            cmd += [ "viame.object_detectors.netharn.netharn.clf_fit",
                     "--name=" + self._identifier,
                     "--arch=" + self._arch,
                     "--input_dims=" + self._chip_height + "," + self._chip_width,
                     "--scale_jitter=" + self._scale_jitter,
                     "--multiclass=" + ( "True" if self._multi_output else "False" ),
                     "--grad_norm_max=10",
                     "--warmup_iters=200" ]
            if "ReduceLR" in self._scheduler:
                cmd.append( "--patience=16" )
        else:
            cmd += [ "viame.object_detectors.netharn.netharn.detect_fit",
                     "--nice=" + self._identifier,
                     "--arch=" + self._arch,
                     "--input_dims=window",
                     "--window_dims=" + self._chip_height + "," + self._chip_width,
                     "--window_overlap=" + self._chip_overlap,
                     "--multiscale=False",
                     "--bstep=" + self._bstep,
                     "--backbone_lr_mult=" + self._backbone_lr_mult,
                     "--stem_lr_mult=" + self._stem_lr_mult]
            if "ReduceLR" in self._scheduler:
                cmd.append( "--patience=8" )
            if os.name == 'nt':
                cmd.append( "--test_on_finish=False" )

        cmd += [ "--train_dataset=" + self._training_file,
                 "--vali_dataset=" + self._validation_file,
                 "--workdir=" + self._train_directory,
                 "--xpu=" + gpu_string,
                 "--schedule=" + self._scheduler,
                 "--ignore_first_epochs=" + self._epoch_ignore_count,
                 "--workers=" + self._train_workers,
                 "--normalize_inputs=" + (
                   "imagenet" if self._is_detr_arch() else "True" ),
                 "--init=noop",
                 "--optim=" + self._optimizer,
                 "--num_batches=" + self._batches_per_epoch,
                 "--num_vali_batches=" + self._vali_batches_per_epoch,
                 "--augmenter=" + self._augmentation,
                 "--gravity=" + self._gravity,
                 "--max_epoch=" + self._max_epochs,
                 "--batch_size=" + self._batch_size,
                 "--lr=" + self._learning_rate,
                 "--timeout=" + self._timeout,
                 "--sampler_backend=none" ]

        if self._mode == "detector" and self._is_detr_arch():
            # Match RF-DETR TrainConfig.clip_max_norm. The generic detector
            # default (35) permits gradients 350 times larger.
            cmd.append( "--grad_norm_max=0.1" )

        if self._native_seed_model:
            if not self._is_detr_arch() or self._mode != "detector":
                raise ValueError("native_seed_model requires an RF-DETR detector")
            if self._seed_model:
                raise ValueError("Use either seed_model or native_seed_model, not both")
            if not os.path.isfile(self._native_seed_model):
                raise FileNotFoundError(self._native_seed_model)
            cmd.append("--native_seed_model=" + self._native_seed_model)

        if self._keypoints:
            cmd.append("--keypoints=True")
            cmd.append("--keypoint_names=" + self._keypoint_names)

        if len( self._seed_model ) > 0:
            cmd.append( "--pretrained=" + self._seed_model )

        if len( self._backbone ) > 0:
            cmd.append( "--backbone_init=" + self._backbone )

        if self._segmentation_head:
            cmd.append( "--segmentation_head=True" )

        if self._allow_unicode != "auto":
            cmd.append( "--allow_unicode=" + self._allow_unicode  )

        channel_str = "rgb"
        if len( self._aux_image_labels ) > 0:
            for label in self._aux_image_labels.rstrip().split(','):
                channel_str = channel_str + "," + label
        cmd.append( "--channels=" + channel_str )

        if threading.current_thread().__class__.__name__ == '_MainThread':
            signal.signal( signal.SIGINT, lambda signal, frame: self.interupt_handler() )
            signal.signal( signal.SIGTERM, lambda signal, frame: self.interupt_handler() )

        # The harness polls for this file in its workdir and ends like a timeout
        training_stop_file( self._train_directory )

        self.proc = subprocess.Popen( cmd )
        returncode = self.proc.wait()

        # A deliberate interrupt never lands here: interupt_handler exits the
        # process itself. So a nonzero code means the trainer died, and
        # continuing would report success and emit a pipeline pointing at a
        # model that was never written.
        if returncode != 0:
            raise RuntimeError(
                "netharn training failed with exit code {}; see the trainer "
                "output above for the reason. No model was produced.".format(
                    returncode ) )

        output = self.get_output_map()

        if not output:
            raise RuntimeError(
                "netharn training exited cleanly but left no model in {}. "
                "The run directory holds the training log.".format(
                    self._train_directory ) )

        print( "\nModel training complete!" )

        return output

    def interupt_handler( self ):
        self.proc.send_signal( signal.SIGINT )
        timeout = 0
        while self.proc.poll() is None:
            time.sleep( 0.1 )
            timeout += 0.1
            if timeout > 5:
                self.proc.kill()
                break
        sys.exit( 0 )

    def get_output_map( self ):
        """
        Build and return output map containing template replacements and file copies.

        Returns a dict where:
        - Keys containing '[-' and '-]' are template replacements
        - Other keys are file copies (key=output filename, value=source path)
        """
        output = {}

        # Determine output model name
        if self._mode == "frame_classifier" or self._mode == "detection_refiner":
            output_model_name = "trained_classifier.zip"
        else:
            output_model_name = "trained_detector.zip"

        # Try to find the deployed model (standard netharn output)
        final_model = os.path.join( self._train_directory,
          "fit", "nice", self._identifier, "deploy.zip" )

        # If deploy.zip doesn't exist, look for checkpoint files
        if not os.path.exists( final_model ):
            import glob

            # Architectures torch_liberator cannot package (rfdetr, mit-yolo)
            # write deploy.pt -- weights plus the recipe to rebuild them -- in
            # the run directory instead. Preferred over a bare snapshot, which
            # carries no way to reconstruct the network.
            recipe_patterns = [
              os.path.join( self._train_directory,
                "fit", "nice", self._identifier, "deploy.pt" ),
              os.path.join( self._train_directory,
                "fit", "runs", self._identifier, "*", "deploy.pt" ),
            ]

            recipe_candidates = []
            for pattern in recipe_patterns:
                recipe_candidates.extend( sorted( glob.glob( pattern ) ) )

            if recipe_candidates:
                final_model = recipe_candidates[0]
                if self._mode == "frame_classifier" or self._mode == "detection_refiner":
                    output_model_name = "trained_classifier.pt"
                else:
                    output_model_name = "trained_detector.pt"

        # If neither a deploy zip nor a recipe deploy exists, fall back to a
        # raw checkpoint. Note that a raw checkpoint is only loadable for
        # architectures torch_liberator can export.
        if not os.path.exists( final_model ):
            import glob

            # First check standard netharn location for best_snapshot.pt
            nice_snapshot = os.path.join( self._train_directory,
              "fit", "nice", self._identifier, "best_snapshot.pt" )

            # Also check MIT-YOLO location
            runs_pattern = os.path.join( self._train_directory,
              "fit", "runs", self._identifier, "*", "best_snapshot.pt" )
            runs_candidates = glob.glob( runs_pattern )

            if os.path.exists( nice_snapshot ):
                final_model = nice_snapshot
                print( "\nWARNING: deploy.zip not found, using checkpoint file instead." )
                print( "This may indicate deployment failed during training.\n" )
                # Use .pt extension for checkpoint files
                if self._mode == "frame_classifier" or self._mode == "detection_refiner":
                    output_model_name = "trained_classifier.pt"
                else:
                    output_model_name = "trained_detector.pt"
            elif runs_candidates:
                final_model = runs_candidates[0]
                # Use .pt extension for checkpoint files
                if self._mode == "frame_classifier" or self._mode == "detection_refiner":
                    output_model_name = "trained_classifier.pt"
                else:
                    output_model_name = "trained_detector.pt"

        if not os.path.exists( final_model ):
            print( "\nNo model found, training may have failed\n" )
            return output

        algo = "netharn"

        output["type"] = algo

        # Config keys matching netharn_detector inference config
        output[algo + ":deployed"] = output_model_name

        # File copies (key=output filename, value=source path)
        output[output_model_name] = final_model

        print( "\nModel found at: " + final_model )

        # Handle evaluation plots if enabled
        if self._output_plots:
            # Look for eval folder in runs directory (where netharn stores evaluation)
            runs_dir = os.path.join( self._train_directory,
               "fit", "runs", self._identifier )
            if os.path.isdir( runs_dir ):
                # Find the most recent eval results directory containing
                # pred/, metrics/, viz/, draw/ subdirectories. The full
                # structure is: <hash>/eval/<dataset>/<deploy>/<config>/
                import glob
                eval_candidates = sorted(
                    glob.glob( os.path.join( runs_dir, "*/eval/*/*/*" ) ),
                    key=os.path.getmtime, reverse=True )
                if eval_candidates:
                    output["eval_folder"] = eval_candidates[0]

        print( "\nThe " + self._train_directory + " directory can now be deleted, " \
               "unless you want to review training metrics or generated plots in " \
               "there first." )

        return output


def __vital_algorithm_register__():
    from viame.utilities.vital_registration import register_vital_algorithm

    register_vital_algorithm(
        NetHarnTrainer, "netharn", "PyTorch NetHarn detection training routine"
    )
