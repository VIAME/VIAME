# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

from viame.algo import ImageObjectDetector

import os

import scriptconfig as scfg
import ubelt as ub

from viame.object_detectors.base import (
    report_cuda_errors,
    resolve_device_str,
    vital_config_update,
    supervision_to_kwiver_detections,
    keypoints_to_detections,
    register_vital_algorithm,
    parse_bool,
    parse_resolution,
    resolution_is_set,
    ensure_rfdetr_compatibility,
    parse_temporal_offsets,
    temporal_offsets_to_frames,
)


class RFDETRDetectorConfig(scfg.DataConfig):
    """
    The configuration for :class:`RFDETRDetector`.
    """
    weight = scfg.Value(None, help='Path to a trained RF-DETR checkpoint (.pt file)')
    model_size = scfg.Value('base', help='Model size: nano, small, medium, base, or large')
    num_channels = scfg.Value(3, help=(
        'Number of input channels. 3 = RGB; 4 = RGB + a motion/flow channel. '
        'Recovered from the checkpoint when present, otherwise this value.'))
    resolution = scfg.Value(0, help=(
        'Input resolution: a square side length ("1280") or an explicit height '
        'x width ("960x1728"). 0 = use the model-size default. Must match the '
        'resolution the checkpoint was trained at so the positional embeddings '
        'load correctly; recovered from the checkpoint when present, otherwise '
        'this value.'))
    device = scfg.Value('auto', help='Device to run on: auto, cpu, cuda, or cuda:N')
    threshold = scfg.Value(0.5, help='Detection confidence threshold')
    optimize_inference = scfg.Value(True, help=(
        'Run an inference-only snapshot of the model in RF-DETR\'s export-mode '
        'forward instead of the training-mode network.'))
    segmentation = scfg.Value(False, help=(
        'Load a segmentation (mask) RF-DETR variant (RFDETRSeg*) instead of the '
        'box-only variant. Must match how the checkpoint was trained, otherwise '
        'the segmentation-head weights will not load.'))
    keypoint_names = scfg.Value('', help=(
        'Comma-separated names for the keypoint head outputs (e.g. '
        '"head,tail"). Empty = recover from the checkpoint args, falling back '
        'to head,tail. Only used when the checkpoint carries a keypoint head; '
        'keypoints ride along on each detection and viame_csv writers emit '
        'them as (kp) entries.'))

    antialias = scfg.Value(True, help=(
        'Antialias the resize to the network resolution. True reproduces the '
        'detections of RF-DETR releases before 1.12, which every model shipped '
        'so far was scored with; False is the newer RF-DETR default, which '
        'matches the antialias-free resize used in training.'))
    temporal_offsets = scfg.Value('', help=(
        'Offsets of a video checkpoint\'s extra input frames, in frames ("-1,-2") '
        'or seconds ("-1s,-2s", converted with temporal_frame_rate). Empty = '
        'recover from the checkpoint, falling back to the '
        'preceding frames. Only past frames are available: the detector buffers '
        'the images it is handed, in order, and repeats the current one until '
        'enough have arrived. Run it on whole frames of one sequence at the '
        'frame rate it was trained at, not on chips.'))
    temporal_frame_rate = scfg.Value(0.0, help=(
        'Rate (frames/s) of the images this detector is handed, used to turn '
        'second offsets into frame offsets. 0 takes the rate viame run was '
        'given (VIAME_PIPELINE_FRAME_RATE), or 5 when that is not set.'))

    temporal_feature_cache = scfg.Value(True, help=(
        'For a video checkpoint, keep the backbone features of recent frames so '
        'each frame is encoded once rather than once per appearance as context. '
        'Detections match to float rounding. Clear to save its GPU memory.'))

    def __post_init__(self):
        super().__post_init__()


class RFDETRDetector(ImageObjectDetector):
    """
    Implementation of ImageObjectDetector using RF-DETR

    RF-DETR is a real-time object detection model based on DETR architecture
    with DINOv2 backbone.
    """

    def __init__(self):
        ImageObjectDetector.__init__(self)
        self._kwiver_config = RFDETRDetectorConfig()
        self._model = None
        self._classes = None
        self._num_channels = 3

    def get_configuration(self):
        cfg = super(ImageObjectDetector, self).get_configuration()
        for key, value in self._kwiver_config.items():
            cfg.set_value(key, str(value))
        return cfg

    @report_cuda_errors("RFDETRDetector initialization")
    def set_configuration(self, cfg_in):
        cfg = self.get_configuration()
        vital_config_update(cfg, cfg_in)

        for key in self._kwiver_config.keys():
            self._kwiver_config[key] = str(cfg.get_value(key))

        self._build_model()
        return True

    # RF-DETR size taxonomy as (patch_size, dec_layers) -> default resolution,
    # mirroring src/rfdetr/config.py. Used to recover the architecture from a
    # checkpoint's weight shapes when it carries no training args (e.g. a native
    # PyTorch Lightning checkpoint). Sizes sharing a (patch_size, dec_layers) key
    # differ only by resolution, so ties break on the nearest default.
    # State-dict entries derived from the model config rather than trained.
    _REBUILT_BUFFERS = ('_kp_active_mask',)

    _DET_SIZES = {
        'nano': (16, 2, 384), 'small': (16, 3, 512), 'base': (14, 3, 560),
        'medium': (16, 4, 576), 'large': (16, 4, 704),
    }
    _SEG_SIZES = {
        'nano': (12, 4, 312), 'small': (12, 4, 384),
        'medium': (12, 5, 432), 'large': (12, 5, 504),
    }

    def _resolve_keypoint_names(self, ckpt_args, num_kp):
        # Config wins, then checkpoint args. Trainer runs have serialized the
        # names list sloppily (e.g. ["['head'", "'tail']"]), so strip list
        # punctuation from each element rather than trusting the format.
        raw = self._kwiver_config.get('keypoint_names') or ''
        names = [n.strip() for n in str(raw).split(',') if n.strip()]
        if not names:
            ck = ckpt_args.get('keypoint_names') or []
            if isinstance(ck, str):
                ck = ck.split(',')
            names = [str(n).strip(" []'\"") for n in ck]
            names = [n for n in names if n]
        if len(names) != num_kp:
            names = (['head', 'tail'] + [
                'kp_%d' % i for i in range(2, num_kp)])[:num_kp]
        return names

    @staticmethod
    def _extract_state_dict(checkpoint):
        # Deployed checkpoints store the model weights under 'model'; a native
        # PyTorch Lightning checkpoint (last.ckpt / checkpoint_epoch=N.ckpt)
        # nests them under 'state_dict' with a 'model.' prefix.
        if not isinstance(checkpoint, dict):
            return checkpoint
        if 'model' in checkpoint:
            return checkpoint['model']
        if 'state_dict' in checkpoint:
            return {k[len('model.'):]: v
                    for k, v in checkpoint['state_dict'].items()
                    if k.startswith('model.')}
        return checkpoint

    @staticmethod
    def _checkpoint_args(checkpoint):
        args = checkpoint.get('args') if isinstance(checkpoint, dict) else None
        if isinstance(args, dict):
            return args
        try:
            return vars(args)
        except TypeError:
            return {}

    @classmethod
    def _infer_architecture(cls, state_dict, ckpt_resolution=None):
        # Recover model_size, resolution, channel count and the segmentation
        # flag straight from the weight shapes so a checkpoint loads even when it
        # carries no training args. Leaves a field None when undeterminable.
        #
        # ckpt_resolution, when supplied, is the resolution recorded in the
        # checkpoint's training args. It is needed for non-square models: the
        # positional-embedding token count alone cannot tell a 60x108 grid from
        # any other factorization, so a candidate (h, w) is verified against the
        # token count rather than guessed.
        import math
        arch = {'model_size': None, 'resolution': None,
                'num_channels': None, 'segmentation': None,
                'temporal_frames': 1}
        if not isinstance(state_dict, dict):
            return arch

        proj = state_dict.get(
            'backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight')
        proj_shape = getattr(proj, 'shape', None)
        if proj_shape is None or len(proj_shape) != 4:
            return arch  # unknown backbone; leave the config values in place
        patch_size = int(proj_shape[2])
        arch['num_channels'] = int(proj_shape[1])

        arch['segmentation'] = any(
            k.startswith('segmentation_head') for k in state_dict)

        # Video checkpoint: the fusion conv takes (2T - 1) feature maps.
        fuse = state_dict.get('backbone.0.temporal_fusion.blocks.0.reduce.weight')
        fuse_shape = getattr(fuse, 'shape', None)
        if fuse_shape is not None and len(fuse_shape) == 4:
            arch['temporal_frames'] = (int(fuse_shape[1]) // int(fuse_shape[0]) + 1) // 2

        prefix = 'transformer.decoder.layers.'
        layer_ids = [int(k[len(prefix):].split('.', 1)[0])
                     for k in state_dict if k.startswith(prefix)]
        dec_layers = max(layer_ids) + 1 if layer_ids else None

        # Resolution from the DINOv2 positional-embedding grid, allowing for a
        # cls token (and optional register tokens).
        pos = state_dict.get(
            'backbone.0.encoder.encoder.embeddings.position_embeddings')
        pos_shape = getattr(pos, 'shape', None)
        if pos_shape is not None and len(pos_shape) == 3:
            n_tokens = int(pos_shape[1])

            # A non-square checkpoint's grid is not recoverable from the token
            # count, so check the recorded resolution against it first. Only
            # accept it when the implied grid actually matches the weights --
            # otherwise the model would be built at a size the weights do not fit.
            candidate = parse_resolution(ckpt_resolution) if ckpt_resolution else 0
            if resolution_is_set(candidate) and not isinstance(candidate, int):
                cand_h, cand_w = candidate
                cand_tokens = (cand_h // patch_size) * (cand_w // patch_size)
                if any(cand_tokens == n_tokens - n_special for n_special in (1, 5, 0)):
                    arch['resolution'] = candidate

            if arch['resolution'] is None:
                for n_special in (1, 5, 0):
                    grid_sq = n_tokens - n_special
                    grid = math.isqrt(grid_sq) if grid_sq > 0 else 0
                    if grid and grid * grid == grid_sq:
                        arch['resolution'] = grid * patch_size
                        break

        table = cls._SEG_SIZES if arch['segmentation'] else cls._DET_SIZES
        if dec_layers is not None:
            candidates = [name for name, (ps, dl, _) in table.items()
                          if ps == patch_size and dl == dec_layers]
            if len(candidates) == 1:
                arch['model_size'] = candidates[0]
            elif candidates:
                # Compare on the short side so a non-square resolution still picks
                # a sensible size rather than collapsing to 0 and selecting the
                # smallest candidate.
                res = arch['resolution']
                target = min(res) if isinstance(res, tuple) else (res or 0)
                arch['model_size'] = min(
                    candidates, key=lambda n: abs(table[n][2] - target))
        return arch

    def _build_model(self):
        import torch

        weight_fpath = self._kwiver_config['weight']
        model_size = self._kwiver_config['model_size'].lower()
        device = resolve_device_str(self._kwiver_config['device'])
        optimize = parse_bool(self._kwiver_config['optimize_inference'])
        num_channels = int(self._kwiver_config['num_channels'])
        resolution = parse_resolution(self._kwiver_config['resolution'])
        segmentation = parse_bool(self._kwiver_config['segmentation'])

        ensure_rfdetr_compatibility()

        # Load the checkpoint before building the network so its architecture can
        # be recovered from the weights. A deployed checkpoint embeds the training
        # args, but a native PyTorch Lightning checkpoint (last.ckpt /
        # checkpoint_epoch=N.ckpt) does not, so infer model_size, resolution,
        # channel count and the segmentation flag from the weight shapes and let
        # the embedded args, then the pipeline config, act as fallbacks. The
        # architecture must match the weights or load_state_dict fails.
        checkpoint = None
        state_dict = None
        ckpt_args = {}
        temporal_frames = 1
        if weight_fpath and ub.Path(weight_fpath).exists():
            checkpoint = torch.load(weight_fpath, map_location=device, weights_only=False)
            state_dict = self._extract_state_dict(checkpoint)
            ckpt_args = self._checkpoint_args(checkpoint)
            arch = self._infer_architecture(
                state_dict, ckpt_resolution=ckpt_args.get('resolution'))

            if arch['model_size'] is not None:
                model_size = arch['model_size']
            elif ckpt_args.get('model_size'):
                model_size = str(ckpt_args['model_size']).lower()

            if arch['segmentation'] is not None:
                segmentation = arch['segmentation']
            elif 'segmentation' in ckpt_args:
                segmentation = parse_bool(ckpt_args['segmentation'])

            if arch['num_channels'] is not None:
                num_channels = arch['num_channels']
            elif 'num_channels' in ckpt_args:
                num_channels = int(ckpt_args['num_channels'])

            if arch['resolution'] is not None:
                resolution = arch['resolution']
            elif 'resolution' in ckpt_args:
                resolution = parse_resolution(ckpt_args['resolution'])

            temporal_frames = int(arch['temporal_frames'])

        # Import the appropriate RF-DETR model class based on size and whether a
        # segmentation (mask) head is present. Seg checkpoints carry extra
        # segmentation_head.* weights that only load into the RFDETRSeg* classes.
        from viame import rfdetr
        det_models = {
            'nano': 'RFDETRNano', 'small': 'RFDETRSmall', 'medium': 'RFDETRMedium',
            'base': 'RFDETRBase', 'large': 'RFDETRLarge',
        }
        seg_models = {
            'nano': 'RFDETRSegNano', 'small': 'RFDETRSegSmall',
            'medium': 'RFDETRSegMedium', 'large': 'RFDETRSegLarge',
        }
        table = seg_models if segmentation else det_models
        if model_size not in table:
            kind = 'segmentation' if segmentation else 'detection'
            raise ValueError(f"Unknown {kind} model size: {model_size}. "
                           f"Expected one of: {', '.join(table)}")
        RFDETRModel = getattr(rfdetr, table[model_size])

        print(f"[RFDETRDetector] Loading {model_size} model on {device}")

        if checkpoint is not None:
            # Determine the actual class_embed dimension from weights.
            # RF-DETR's build_model adds +1 to num_classes for a background
            # class, but reinitialize_detection_head and the training loop
            # store weights with the raw dataset class count.  We therefore
            # read the true dimension from the checkpoint weights and call
            # reinitialize_detection_head to make the model match before
            # loading the state dict (mirroring RF-DETR's own loading path).
            if 'class_embed.weight' in state_dict:
                ckpt_num_classes = state_dict['class_embed.weight'].shape[0]
            elif ckpt_args.get('num_classes'):
                ckpt_num_classes = int(ckpt_args['num_classes'])
            else:
                ckpt_num_classes = 90  # default COCO classes

            # Get class names if available
            if ckpt_args.get('class_names'):
                self._classes = ckpt_args['class_names']

            model_kwargs = dict(
                pretrain_weights=None,
                num_classes=ckpt_num_classes,
                num_channels=num_channels,
                device=device
            )
            if resolution_is_set(resolution):
                model_kwargs['resolution'] = resolution
            if temporal_frames > 1:
                model_kwargs['temporal_frames'] = temporal_frames

            # Checkpoints from VIAME's earlier keypoint head (keypoint_head.*)
            # run on a legacy head rebuilt for them; inference only.
            if any(k.startswith('keypoint_head.') for k in state_dict):
                try:
                    from viame.rfdetr.models.heads.legacy_keypoint import (
                        legacy_num_keypoints_from_state_dict)
                except ImportError:
                    raise RuntimeError(
                        f"{weight_fpath} was trained with VIAME's earlier RF-DETR "
                        "keypoint head, which this RF-DETR build cannot load. "
                        "Update rf-detr, or retrain on its pose head.")
                num_kp = legacy_num_keypoints_from_state_dict(state_dict)
                model_kwargs['legacy_num_keypoints'] = num_kp
                self._keypoint_names = self._resolve_keypoint_names(
                    ckpt_args, num_kp)
            # Keypoints: RF-DETR's pose head adds keypoint_embed.* weights and
            # is rebuilt from the per-class keypoint counts.
            if any(k.startswith('keypoint_embed.') for k in state_dict):
                per_class = ckpt_args.get('num_keypoints_per_class')
                if not per_class:
                    names = ckpt_args.get('keypoint_names') or ['head', 'tail']
                    per_class = [len(names)] * ckpt_num_classes
                per_class = [int(n) for n in per_class]
                model_kwargs['use_grouppose_keypoints'] = True
                model_kwargs['num_keypoints_per_class'] = per_class
                self._keypoint_names = self._resolve_keypoint_names(
                    ckpt_args, max(per_class))

            self._model = RFDETRModel(**model_kwargs)

            # The constructor adds +1 for background, so resize the
            # detection head to match the checkpoint's actual dimensions.
            self._model.model.reinitialize_detection_head(ckpt_num_classes)

            # Load the state dict. Buffers newer RF-DETR releases register are
            # absent from older checkpoints and rebuilt from the config.
            result = self._model.model.model.load_state_dict(state_dict, strict=False)
            missing = [k for k in result.missing_keys if k not in self._REBUILT_BUFFERS]
            if missing or result.unexpected_keys:
                raise RuntimeError(
                    f"Checkpoint {weight_fpath} does not match the model built "
                    f"for it: missing keys {missing[:8]}, unexpected keys "
                    f"{list(result.unexpected_keys)[:8]}")

            if self._classes:
                self._model.model.class_names = self._classes
        else:
            # Use pretrained weights
            pre_kwargs = dict(num_channels=num_channels, device=device)
            if resolution_is_set(resolution):
                pre_kwargs['resolution'] = resolution
            self._model = RFDETRModel(**pre_kwargs)

        self._num_channels = num_channels
        self._setup_temporal(temporal_frames, ckpt_args)
        # Replaced below by an inference snapshot when optimize_inference is on.
        self._predictor = self._model

        # Set up class names
        if self._classes is None:
            self._classes = list(self._model.class_names)

        # Optimize for inference if requested: an eager snapshot in RF-DETR's
        # export-mode forward, which emits boxes, masks and keypoints alike.
        if optimize:
            print("[RFDETRDetector] Optimizing model for inference")
            self._predictor = self._model.inference(compile=False)

        print(f"[RFDETRDetector] Model loaded with {len(self._classes)} classes")

    def _setup_temporal(self, temporal_frames, ckpt_args):
        """Resolve which past frames a video checkpoint is fed alongside the current one."""
        self._temporal_offsets = []
        self._frame_buffer = []
        if temporal_frames <= 1:
            return

        offsets = parse_temporal_offsets(self._kwiver_config['temporal_offsets'])
        if not offsets and ckpt_args.get('temporal_offsets'):
            offsets = parse_temporal_offsets(ckpt_args['temporal_offsets'])
        if not offsets:
            offsets = [-(i + 1) for i in range(temporal_frames - 1)]
        given = offsets
        rate = float(self._kwiver_config['temporal_frame_rate'])
        if rate <= 0:
            try:
                rate = float(os.environ.get('VIAME_PIPELINE_FRAME_RATE', ''))
            except ValueError:
                rate = 0.0
        if rate <= 0:
            rate = 5.0
        offsets = temporal_offsets_to_frames(offsets, rate)

        if len(offsets) != temporal_frames - 1:
            raise ValueError(
                f"temporal_offsets {offsets} does not match a checkpoint taking "
                f"{temporal_frames} frames per sample")
        if any(off >= 0 for off in offsets):
            raise ValueError(
                f"temporal_offsets {offsets} needs future frames, which a "
                "per-frame detector never sees. Train with negative offsets.")
        self._temporal_offsets = offsets
        if parse_bool(self._kwiver_config['temporal_feature_cache']):
            # Set before the inference snapshot is taken, which copies it.
            for module in self._model.model.model.modules():
                if hasattr(module, 'set_temporal_feature_cache'):
                    module.set_temporal_feature_cache(max(-off for off in offsets) + 1)
        print(f"[RFDETRDetector] Video checkpoint: {temporal_frames} frames per "
              f"sample, offsets {given} -> frames {offsets}")

    def _stack_temporal(self, frame):
        """Stack [current, past...] along the channel axis and remember the current frame."""
        import numpy as np

        if frame.ndim == 2:
            frame = frame[:, :, None]
        # A new size means a new sequence; its past frames do not apply.
        if self._frame_buffer and self._frame_buffer[-1].shape != frame.shape:
            self._frame_buffer = []

        frames = [frame]
        for offset in self._temporal_offsets:
            pos = len(self._frame_buffer) + offset
            frames.append(self._frame_buffer[pos] if pos >= 0 else frame)

        self._frame_buffer.append(frame.copy())
        del self._frame_buffer[:-max(-off for off in self._temporal_offsets)]
        return np.concatenate(frames, axis=2)

    def check_configuration(self, cfg):
        return True

    @report_cuda_errors("RFDETRDetector detection")
    def detect(self, image_data):
        import torch
        from PIL import Image

        threshold = float(self._kwiver_config['threshold'])

        # Convert kwiver image to numpy array
        full_rgb = image_data.asarray()

        # PIL cannot represent >4 channels (and only RGB/RGBA at all), so pass
        # multi-channel imagery (e.g. RGB + flow) to predict as a numpy array;
        # predict() converts it to a (C, H, W) tensor itself.
        if self._temporal_offsets:
            model_input = self._stack_temporal(full_rgb)
        elif self._num_channels > 3 or full_rgb.ndim != 3 or full_rgb.shape[2] != 3:
            model_input = full_rgb
        else:
            model_input = Image.fromarray(full_rgb)

        # Run inference
        with torch.no_grad():
            detections = self._predictor.predict(
                model_input, threshold=threshold,
                antialias=parse_bool(self._kwiver_config['antialias']))

        # A pose model without masks returns supervision KeyPoints.
        detections = keypoints_to_detections(detections)

        # Convert supervision Detections to kwiver format
        output = supervision_to_kwiver_detections(
            detections, self._classes,
            keypoint_names=getattr(self, '_keypoint_names', None))
        return output


def __vital_algorithm_register__():
    register_vital_algorithm(
        RFDETRDetector, "rf_detr", "PyTorch RF-DETR detection routine"
    )
