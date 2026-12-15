# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

import ast
import json
import math
import os
import re
import signal
import sys
import subprocess

from viame.algo import TrainDetector

import scriptconfig as scfg
import ubelt as ub

from viame.object_detectors.base import (
    resolve_rfdetr_seed,
    ensure_fork_start_method,
    report_cuda_errors,
    vital_config_update,
    resolve_device_str,
    parse_bool,
    parse_resolution,
    format_resolution,
    resolution_is_set,
    register_vital_algorithm,
    TrainingInterruptHandler,
    ensure_rfdetr_compatibility,
    apply_rfdetr_stem_lr,
    rfdetr_plateau_callback,
    rfdetr_resume_lr_callback,
    rfdetr_stop_callback,
    training_stop_file,
    parse_timeout_seconds,
    ddp_available,
    find_python_interpreter,
    spawn_safe_worker_count,
    parse_temporal_offsets,
    temporal_offsets_to_frames,
)


# Detection (box-only) and segmentation (mask) RF-DETR variants, by size.
_DET_MODELS = {
    'nano': 'RFDETRNano', 'small': 'RFDETRSmall', 'medium': 'RFDETRMedium',
    'base': 'RFDETRBase', 'large': 'RFDETRLarge',
}
_SEG_MODELS = {
    'nano': 'RFDETRSegNano', 'small': 'RFDETRSegSmall',
    'medium': 'RFDETRSegMedium', 'large': 'RFDETRSegLarge',
}

# Native resolution of each variant, used when resolution = 0 (model default).
_DET_RESOLUTIONS = {
    'nano': 384, 'small': 512, 'medium': 576, 'base': 560, 'large': 704,
}
_SEG_RESOLUTIONS = {
    'nano': 312, 'small': 384, 'medium': 432, 'large': 504,
}

# Coefficients for batch_size = adaptive. Activation memory is treated as
# linear in pixels x images, on top of a reserve holding the weights, the
# optimizer moments, the EMA copy and the CUDA context. Calibrated on the two
# measured points from the 960x1728 runs on a 49 GB card: box micro 8 peaks
# near 47 GB, and the mask head halves that to 4.
_ADAPTIVE_RESERVE_GB = 6.0
_ADAPTIVE_GB_PER_MEGAPIXEL = 3.1
_ADAPTIVE_SEG_FACTOR = 2.0
_ADAPTIVE_MULTI_SCALE_FACTOR = 1.37
_ADAPTIVE_CHECKPOINT_FACTOR = 0.55
# Detached video context frame, as a fraction of a trained frame. Measured 0.10 (0.77 with
# gradients) on RFDETRLarge at 960x1728; the margin covers the eval pass.
_ADAPTIVE_TEMPORAL_NOGRAD_FACTOR = 0.25

# Real growth is super-linear in micro-batch (the matcher/loss cost matrices
# scale with objects per frame), so auto stops here rather than extrapolating
# the fit into a range no run has covered.
_ADAPTIVE_MAX_MICRO_BATCH = 8


def smallest_visible_vram_gb():
    """Total VRAM of the smallest visible GPU in GiB, or None without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        count = torch.cuda.device_count()
        if count < 1:
            return None
        return min(torch.cuda.get_device_properties(i).total_memory
                   for i in range(count)) / (1024.0 ** 3)
    except Exception:
        return None


def sequence_frame_rate(folder):
    """(frames/s, source) for a folder of frames, or (None, None) when unknown.

    Frames extracted from a video carry the extraction rate in a sidecar
    "<folder>_frame_rate.txt"; an image folder may carry "fps: N" in the
    metadata header of its groundtruth csv.
    """
    folder = folder.rstrip(os.sep)
    try:
        with open(folder + "_frame_rate.txt") as fh:
            rate = float(fh.read().split()[0])
        if rate > 0:
            return rate, "extraction"
    except (OSError, ValueError, IndexError):
        pass
    try:
        csvs = [n for n in os.listdir(folder) if n.lower().endswith('.csv')]
    except OSError:
        csvs = []
    for csv_name in sorted(csvs):
        try:
            with open(os.path.join(folder, csv_name)) as fh:
                for line in fh:
                    if not line.startswith('#'):
                        break
                    match = re.search(r'fps[:=]\s*([0-9.]+)', line)
                    if match and float(match.group(1)) > 0:
                        return float(match.group(1)), "csv metadata"
        except (OSError, ValueError):
            continue
    return None, None


def natural_sort_key(name):
    """Sort key ordering frame2 before frame10."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r'(\d+)', name)]


def adaptive_micro_batch(vram_gb, resolution, segmentation=False,
                         multi_scale=True, gradient_checkpointing=False,
                         temporal_frames=1, temporal_context_grad=False):
    """Largest micro-batch a single GPU of vram_gb should hold at this workload.

    Deliberately conservative: it estimates the training step only, so a card
    that lands just above a boundary still has room for the eval pass.
    """
    if isinstance(resolution, (list, tuple)):
        height, width = int(resolution[0]), int(resolution[1])
    else:
        height = width = int(resolution)

    per_image = _ADAPTIVE_GB_PER_MEGAPIXEL * (height * width) / 1e6
    if segmentation:
        per_image *= _ADAPTIVE_SEG_FACTOR
    if multi_scale:
        per_image *= _ADAPTIVE_MULTI_SCALE_FACTOR
    if gradient_checkpointing:
        per_image *= _ADAPTIVE_CHECKPOINT_FACTOR
    if temporal_frames > 1:
        # Context frames cost a full backward each, or only a forward when detached.
        per_extra = 1.0 if temporal_context_grad else _ADAPTIVE_TEMPORAL_NOGRAD_FACTOR
        per_image *= 1.0 + per_extra * (temporal_frames - 1)

    usable = float(vram_gb) - _ADAPTIVE_RESERVE_GB
    if usable <= 0 or per_image <= 0:
        return 1
    return max(1, min(int(usable // per_image), _ADAPTIVE_MAX_MICRO_BATCH))


# Bytes a complete file of each format ends with. A frame whose write was cut
# short (interrupted extraction, full disk) keeps a valid header, so PIL reports
# a size for it and only raises "image file is truncated" much later, inside a
# DataLoader worker. Under DDP that kills one rank and leaves every other rank
# blocked in the next collective until the NCCL watchdog aborts the whole job,
# ddp_timeout seconds later, with no mention of the offending file.
_IMAGE_EOF_MARKERS = {
    '.png': b"\x00\x00\x00\x00IEND\xaeB\x60\x82",
    '.jpg': b"\xff\xd9",
    '.jpeg': b"\xff\xd9",
}


def image_is_complete(fh, path):
    """True if an open image file carries its format's end-of-file marker."""
    marker = _IMAGE_EOF_MARKERS.get(os.path.splitext(path)[1].lower())

    if marker is None:
        return True

    try:
        fh.seek(-32, os.SEEK_END)
        tail = fh.read(32)
    except OSError:
        return False

    # JPEGs are commonly padded past their EOI, PNGs never are.
    if marker == b"\xff\xd9":
        return marker in tail

    return tail.endswith(marker)


def select_model_class(model_size, segmentation):
    """Return the RF-DETR model class for a size + detection/segmentation mode."""
    table = _SEG_MODELS if segmentation else _DET_MODELS
    key = str(model_size).lower()
    if key not in table:
        kind = 'segmentation' if segmentation else 'detection'
        raise ValueError(f"Unknown {kind} model size: {model_size}")
    from viame import rfdetr
    return getattr(rfdetr, table[key])


def model_block_size(model_size, segmentation):
    """Return the required divisor for both resolution dims, or None if unknown.

    The backbone splits the input into num_windows x num_windows windows of whole
    patches, so each dim must be a multiple of patch_size * num_windows.
    """
    model_class = select_model_class(model_size, segmentation)

    import viame.rfdetr.config as rfdetr_config

    # RFDETRLarge's _model_config_class is the abstract base, so resolve by name
    config_class = getattr(
        rfdetr_config, model_class.__name__ + 'Config',
        getattr(model_class, '_model_config_class', None))

    fields = getattr(config_class, 'model_fields', None) or {}
    block = 1

    for name in ('patch_size', 'num_windows'):
        field = fields.get(name)
        value = getattr(field, 'default', None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return None
        block *= value

    return block


def snap_resolution(resolution, model_size, segmentation):
    """Round a resolution to the nearest one the model can actually build.

    rfdetr only enforces divisibility at config time for non-square resolutions,
    so a bad square value trains to completion and fails later when the model is
    deployed. Snapping keeps the run alive at the closest size the backbone can
    window evenly, which is what the caller wanted from a resolution request.
    """
    if not resolution_is_set(resolution):
        return resolution

    block = model_block_size(model_size, segmentation)
    if not block:
        return resolution

    height, width = (resolution if isinstance(resolution, (list, tuple))
                     else (resolution, resolution))

    if not height % block and not width % block:
        return resolution

    snapped = [max(block, round(dim / block) * block) for dim in (height, width)]
    snapped = snapped[0] if snapped[0] == snapped[1] else tuple(snapped)

    kind = 'seg-' if parse_bool(segmentation) else ''
    print(f"[RFDETRTrainer] resolution {format_resolution(resolution)} is not a "
          f"multiple of {block} for {kind}{str(model_size).lower()}; training at "
          f"{format_resolution(snapped)} instead")

    return snapped


def detection_keypoints(det, kp_names):
    """Flatten a detection's named keypoints into COCO ``[x, y, v, ...]`` order.

    kwiver detections carry keypoints as a ``{name: Point2d}`` map (VIAME sets
    e.g. 'head'/'tail'). Names are matched case-insensitively against
    ``kp_names``; a present keypoint becomes a visible slot (v=2) and a missing
    one an absent slot (0, 0, 0). Returns ``(flat_list, num_visible)``.
    """
    present = {}
    try:
        kps = det.keypoints
    except Exception:
        kps = None
    if kps:
        for name, pt in dict(kps).items():
            try:
                value = pt.value
                present[str(name).lower()] = (float(value[0]), float(value[1]))
            except Exception:
                continue
    flat = []
    num_visible = 0
    for name in kp_names:
        key = str(name).lower()
        if key in present:
            x, y = present[key]
            flat.extend([x, y, 2])
            num_visible += 1
        else:
            flat.extend([0.0, 0.0, 0])
    return flat, num_visible


def polygon_area(flat_poly):
    """Shoelace area of a flattened [x1,y1,x2,y2,...] polygon (>=3 points)."""
    n = len(flat_poly) // 2
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = flat_poly[2 * i], flat_poly[2 * i + 1]
        j = (i + 1) % n
        x2, y2 = flat_poly[2 * j], flat_poly[2 * j + 1]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


class RFDETRTrainerConfig(scfg.DataConfig):
    """
    The configuration for :class:`RFDETRTrainer`.
    """
    identifier = "viame-rf-detr-detector"
    train_directory = "deep_training"
    seed_model = ""
    seed_model_url_fallback = scfg.Value(False, help=(
        'What to do when seed_model is set but the file is missing: false '
        'fails, true falls back to the default COCO weights, and a URL fetches '
        'the file from there. The training configs set true while pointing '
        'seed_model at the RF-DETR add-on\'s copy of those weights, so an '
        'install without the add-on downloads them as before.'))
    pretrained_dir = scfg.Value('', help=(
        'Folder holding the RF-DETR COCO seed weights (rf-detr-*.pth) used when '
        'seed_model is empty, so they are not downloaded at run time. The '
        'install\'s configs/pipelines/models, where the RF-DETR add-on puts '
        'them, is always checked as well.'))

    # RF-DETR model configuration
    model_size = scfg.Value('base', help='Model size: nano, small, medium, base, or large')
    device = scfg.Value('auto', help='Device to train on: auto, cpu, cuda, or cuda:N')
    devices = scfg.Value('auto', help=(
        'GPU count for training. "auto" uses all visible GPUs, training with '
        'DDP when more than one is present. Pinning device=cuda:N forces 1.'))
    strategy = scfg.Value('auto', help=(
        'Multi-GPU strategy. "auto" uses ddp_find_unused_parameters_true when '
        'training on more than one GPU.'))
    ddp_timeout = scfg.Value(0, help=(
        'Seconds a DDP rank may lag the others before the NCCL watchdog aborts '
        'every rank (0 = PyTorch-Lightning default, 1800). A rank that stalls '
        'longer than this kills the whole run with SIGABRT, and the ranks that '
        'report the timeout are the victims, not the culprit -- the straggler '
        'is whichever rank is absent from the error. Raise it when a rank can '
        'legitimately be slow (checkpoint writes to network storage, a long '
        'eval); it does NOT rescue a genuine deadlock, it only delays it, so '
        'a hung run holds its GPUs for this long before dying.'))
    num_channels = scfg.Value(3, help=(
        'Number of input channels. 3 = RGB; 4 = RGB + a motion/flow channel '
        '(RGBA). RF-DETR adapts the pretrained input conv to match.'))
    resolution = scfg.Value(0, help=(
        'Input resolution fed to the network. 0 = use the model-size default '
        '(large=704). Either a square side length ("1280") or an explicit '
        'height x width ("960x1728") to feed the network aspect-preserving '
        'imagery instead of squashing wide frames into a square. Larger values '
        'let the network resolve smaller objects on high-res imagery without '
        'gridding; the pretrained positional embeddings are bicubic-'
        'interpolated to the new grid. Every dim must be divisible by '
        'patch_size*num_windows (32 for large, 56 for base, 32 for '
        'nano/small/medium).'))
    temporal_offsets = scfg.Value('', help=(
        'Train a video detector: comma-separated offsets, relative to each '
        'training frame, of the extra frames given to the network, e.g. '
        '"-1,-2" for the two preceding frames, or in seconds with an "s" '
        'suffix, e.g. "-1s,-2s", converted per sequence with its frame rate '
        '(see temporal_fallback_rate). Empty trains a single-frame '
        'model. Every frame goes through the shared backbone and the feature '
        'maps are fused before the decoder, starting from an identity so a '
        'single-frame seed_model keeps its accuracy at step 0. Neighbours are '
        'found by sorted file name in the training frame\'s own folder, so the '
        'frames must be on disk in temporal order (videos and augmentation '
        'pipelines are extracted that way); a missing neighbour is replaced by '
        'the frame itself. Use non-positive offsets for a detector that can '
        'run online: the rf_detr detector buffers past frames only. Needs '
        'windowing mode = disabled, and num_channels stays the per-frame count.'))
    temporal_fallback_rate = scfg.Value(5.0, help=(
        'Frame rate (frames/s) used to turn second offsets into frame offsets '
        'for a sequence with no known rate. Frames extracted from a video use '
        'the extraction rate; an image folder uses the fps in its groundtruth '
        'csv metadata when present; anything else uses this value.'))
    temporal_context_grad = scfg.Value(False, help=(
        'Backpropagate through the extra frames as well as the training frame. '
        'Off, they only feed the fusion layers and the backbone learns through '
        'the training frame alone, which keeps memory near the single-frame '
        'cost; on, memory grows with the frame count.'))
    gradient_checkpointing = scfg.Value(False, help=(
        'Trade compute for memory by recomputing backbone activations in the '
        'backward pass (~30%% slower, roughly halves activation memory). '
        'Enable to fit higher resolutions or larger batches on limited VRAM.'))
    segmentation = scfg.Value(False, help=(
        'Train a segmentation (mask) model (RFDETRSeg*) instead of the '
        'detection-only model. Requires polygon annotations in the training '
        'data; the chip polygons are written to the COCO segmentation field. '
        'Note: seg model sizes (e.g. large) constrain the input resolution '
        '(divisible by patch_size*num_windows = 24 for seg-large).'))
    keypoints = scfg.Value(False, help=(
        'Train a keypoint head alongside boxes. Named keypoints on the input '
        'detections (e.g. head/tail) are written to the COCO keypoints field '
        'and the model learns to regress them. A detection missing a given '
        'named keypoint contributes an absent (visibility 0) slot, so objects '
        'with 0, 1, or 2 points train together. Combinable with segmentation. '
        'Uses the CPU augmentation backend (keypoints are not transformed on '
        'the GPU pipeline).'))
    keypoint_names = scfg.Value('head,tail', help=(
        'Comma-separated, ordered keypoint slot names to train when '
        'keypoints=True. Defines the fixed COCO keypoint order; '
        'num_keypoints = number of names. Names are matched case-insensitively '
        'against each detection\'s keypoints.'))

    # Training hyperparameters
    max_epochs = scfg.Value(100, help='Maximum number of epochs to train for')
    batch_size = scfg.Value(4, help=(
        'Images per micro-batch. "adaptive" sizes it from the VRAM of the '
        'smallest visible GPU (estimated from resolution, segmentation, '
        'multi_scale and gradient_checkpointing) and sets grad_accum_steps so '
        'the global batch still hits auto_batch_target_effective -- one config '
        'then runs unchanged on an 8 GB card or a 141 GB one. It resolves once '
        'here, so every DDP rank is handed the same numbers. "auto" instead '
        'has RF-DETR probe the real model for the largest micro-batch that '
        'fits: more accurate, but it costs a probe pass, needs CUDA, and each '
        'rank probes for itself.'))
    auto_batch_target_effective = scfg.Value(16, help=(
        'Effective batch (micro-batch * grad_accum * ranks) targeted when '
        'batch_size is "adaptive" or "auto"; both divide it by the GPU count, '
        'so it is the GLOBAL batch the learning rate should be tuned for. '
        'Ignored for a fixed batch_size.'))
    learning_rate = scfg.Value(1e-4, help='Learning rate')
    learning_rate_encoder = scfg.Value(1.5e-4, help='Learning rate for encoder')
    lr_vit_layer_decay = scfg.Value(0.8, help=(
        'Per-block LR decay down the ViT backbone; at the 0.8 default the '
        'patch-embed stem runs ~20x slower than the last block. 1.0 trains '
        'every block at learning_rate_encoder.'))
    lr_component_decay = scfg.Value(0.7, help=(
        'Whole-component LR multiplier: decoder gets learning_rate * this, the '
        'backbone a further square of it. 1.0 disables it.'))
    lr_stem = scfg.Value(0.0, help=(
        'Absolute LR for the patch-embed stem, overriding its place at the '
        'bottom of the lr_vit_layer_decay ladder. Set this instead of '
        'flattening the decays when only the input stem needs to move -- with '
        'motion or extra-channel infusion the stem has to learn a non-RGB '
        'input while the trunk above it is already converged. 0 disables the '
        'override and leaves the stem on the ladder.'))
    grad_accum_steps = scfg.Value(4, help='Gradient accumulation steps')
    weight_decay = scfg.Value(1e-4, help='Weight decay for optimizer')
    warmup_epochs = scfg.Value(0.0, help='Number of warmup epochs')
    lr_drop = scfg.Value(100, help='Epoch to drop learning rate (step schedule)')
    lr_scheduler = scfg.Value('step', help=(
        'Learning-rate schedule: "step" (hold LR, then a single 10x drop at '
        'lr_drop), "cosine" (smoothly anneal LR toward 0 across all epochs) '
        'or "plateau" (hold LR, and cut it by lr_plateau_factor whenever the '
        'validation metric early stopping follows has not improved for '
        'lr_plateau_patience evaluations). Cosine or plateau + early stopping '
        'avoids the constant-LR overfitting seen with a step drop scheduled '
        'beyond the run length; plateau needs no run length, so it suits runs '
        'that early stopping ends.'))
    lr_plateau_patience = scfg.Value(2, help=(
        'Plateau schedule: evaluations without a gain in the validation '
        'metric (of at least early_stopping_min_delta) before the LR is cut. '
        'Keep early_stopping_patience above this plus lr_plateau_cooldown, so '
        'the run has time to gain at the lower LR before it is stopped.'))
    lr_plateau_cooldown = scfg.Value(2, help=(
        'Plateau schedule: evaluations after a cut before evaluations without '
        'a gain count toward the next one'))
    lr_plateau_factor = scfg.Value(0.1, help=(
        'Plateau schedule: what each cut multiplies every LR by'))

    # EMA settings
    use_ema = scfg.Value(True, help='Use exponential moving average')
    ema_decay = scfg.Value(0.993, help='EMA decay rate')

    # Early stopping
    early_stopping = scfg.Value(False, help=(
        'Stop training once the validation metric (best_model_metric, mAP by '
        'default) has not improved for early_stopping_patience evaluated '
        'epochs. The best checkpoint so far is the one exported.'))
    early_stopping_patience = scfg.Value(10, help=(
        'Evaluated epochs without improvement before early stopping ends the run'))
    early_stopping_min_delta = scfg.Value(0.001, help=(
        'Smallest gain in the validation metric that counts as an improvement '
        'and resets the early stopping patience'))

    # Data augmentation
    multi_scale = scfg.Value(True, help='Use multi-scale training')
    augmentation = scfg.Value('default', help=(
        'Augmentation preset: "default" (RF-DETR built-in), "geometric" '
        '(flips only, no photometric ops — safe for motion-infused channels), '
        '"none", or a named preset (conservative, aggressive, aerial, industrial, '
        'motion_rgb, motion_grey, motion_only). The motion_* presets drop the '
        'vertical flip and restrict brightness/contrast/colour ops to the '
        'appearance channels, leaving motion channels untouched; their channel '
        'indices assume the layout the matching train_aug_* pipeline writes.'))

    # Checkpointing
    checkpoint_interval = scfg.Value(10, help='Save checkpoint every N epochs')
    resume = scfg.Value(False, help=(
        'Continue seed_model as a run in progress instead of starting a fresh '
        'one from its weights. seed_model must then be a checkpoint carrying '
        'training state -- rf_detr_output/last.ckpt, written every epoch -- so '
        'the Adam moments and the EMA survive and there is no re-warming '
        'transient at the handover. The learning rates do NOT carry over: '
        'PyTorch-Lightning restores them from the checkpoint, and VIAME then '
        'puts the config values back and restarts the schedule, so the '
        'learning_rate*, lr_scheduler and lr_drop settings below still apply. '
        'That is deliberate -- a schedule that has annealed to ~0 has no '
        'training left in it, so resuming onto it would do nothing. A '
        'checkpoint that already completed max_epochs trains another full '
        'round: the total extends to the next multiple of max_epochs.'))
    skip_best_epochs = scfg.Value(0, help=(
        'Ignore the first N epochs when tracking the best regular/EMA '
        'checkpoints. Set this when seeding from a converged model: warmup '
        'holds the weights near the seed, so the epoch-0 EMA can win '
        'best-checkpoint selection outright and the exported model ends up '
        'being the seed rather than the trained result.'))

    # DataLoader performance (accuracy-neutral). Seg models augment on the CPU,
    # so the default of 2 workers/GPU can starve the GPUs; set num_workers near
    # the CPUs-per-GPU available. These change throughput only, not the model.
    num_workers = scfg.Value(2, help='DataLoader worker processes per GPU (0 = main process)')
    pin_memory = scfg.Value(True, help='Pin host memory for faster host->GPU copies')
    persistent_workers = scfg.Value(True, help='Keep DataLoader workers alive across epochs')
    prefetch_factor = scfg.Value(4, help='Batches each worker prefetches (only used when num_workers>0)')

    # Validation cost (accuracy-neutral for model selection; do a full eval on
    # the final best checkpoint if the headline number must use every detection).
    eval_interval = scfg.Value(1, help='Run validation every N epochs')
    eval_max_dets = scfg.Value(500, help=(
        'Max detections per image scored during validation. The model emits '
        '~num_queries predictions; values below that drop the lowest-scoring '
        'ones from scoring and shrink the (slow) IoU matrices.'))
    val_subsample = scfg.Value(0, help=(
        'If > 0, validate on at most this many chips (deterministically '
        'sampled). Seg validation forward-passes every vali chip at batch 1 '
        '(batch>1 is unusable), so this dominates epoch time on large vali '
        'sets. A subsample gives a fast, stable selection signal; run a full '
        'eval on the final best checkpoint for the headline number.'))
    val_min_class_instances = scfg.Value(0, help=(
        'Ground-truth instances each class is guaranteed in the val_subsample. 0 '
        'samples uniformly, leaving rare classes a handful of boxes apiece and '
        'their AP swinging epoch to epoch. Above 0, chips are reserved rarest-'
        'class-first, then the budget is filled uniformly. Needs val_subsample.'))
    min_class_support = scfg.Value(0, help=(
        'Ground-truth instances a class needs to count toward the macro mAP and '
        'macro-F1, and so toward checkpoint selection. Thinner classes stay in the '
        'per-class table and val/AP/<name>. Pairs with val_min_class_instances.'))
    verify_images = scfg.Value(True, help=(
        'Exclude images missing their end-of-file marker when building the COCO '
        'dataset, catching chips a crashed chipping pass left truncated. Costs a '
        'second read per file; turn off to re-scan an already-validated cache.'))
    dataset_scan_threads = scfg.Value(0, help=(
        'Threads reading image dimensions while building the COCO dataset. Bound '
        'by filesystem round trips, not bytes or CPU, so counts well past the core '
        'count help. 0 auto-sizes from the CPU count; 1 disables the pool.'))
    class_agnostic_eval = scfg.Value(True, help=(
        'Also evaluate with every label collapsed to one class, logged as '
        'val/mAP_50_95_agnostic: scores whether the object was found at all, '
        'independent of naming. Boxes and base model only, so the cost is small.'))
    max_mask_instances = scfg.Value(0, help=(
        'Cap matched instances per chip used by the segmentation mask loss '
        '(0 = off). The RF-DETR mask loss allocates per-matched-instance '
        'tensors and OOMs on densely-annotated chips (100s of objects); this '
        'bounds it (box/class losses still use all objects). Exported as '
        'RFDETR_MAX_MASK_INSTANCES so the rfdetr criterion (incl. the DDP '
        'subprocess) reads it.'))

    # Logging
    use_tensorboard = scfg.Value(True, help='Enable TensorBoard logging')

    # Timeout
    timeout = scfg.Value('1209600', help='Max training time in seconds (default=1209600, two weeks)')

    categories = []

    def __post_init__(self):
        super().__post_init__()


class RFDETRTrainer(TrainDetector):
    """
    Implementation of TrainDetector for RF-DETR models.
    """
    def __init__(self):
        TrainDetector.__init__(self)
        self._config = RFDETRTrainerConfig()
        self._class_names = []
        self._train_image_files = []
        self._train_detections = []
        self._test_image_files = []
        self._test_detections = []

    def get_configuration(self):
        print('[RFDETRTrainer] get_configuration')
        cfg = super(TrainDetector, self).get_configuration()
        for key, value in self._config.items():
            cfg.set_value(key, str(value))
        return cfg

    @report_cuda_errors("RFDETRTrainer initialization")
    def set_configuration(self, cfg_in):
        print('[RFDETRTrainer] set_configuration')
        cfg = self.get_configuration()
        vital_config_update(cfg, cfg_in)
        for key in self._config.keys():
            self._config[key] = str(cfg.get_value(key))
        self._config.__post_init__()

        for key, value in self._config.items():
            setattr(self, "_" + key, value)

        if self._train_directory is not None:
            if not os.path.exists(self._train_directory):
                os.mkdir(self._train_directory)

        return True

    def check_configuration(self, cfg):
        if not cfg.has_value("identifier") or len(cfg.get_value("identifier")) == 0:
            print("A model identifier must be specified!")
            return False
        return True

    def add_data_from_disk(self, categories, train_files, train_dets,
                           test_files, test_dets):
        print("[RFDETRTrainer] Adding training data from disk")
        print("  Training files: ", len(train_files))
        print("  Training detections: ", len(train_dets))
        print("  Test files: ", len(test_files))
        print("  Test detections: ", len(test_dets))

        if categories is not None:
            self._class_names = categories.all_class_names()
        else:
            self._class_names = []

        self._train_image_files = list(train_files)
        self._train_detections = list(train_dets)
        self._test_image_files = list(test_files)
        self._test_detections = list(test_dets)

    def _keypoint_names_list(self):
        """Ordered keypoint slot names parsed from the keypoint_names config.

        The documented form is comma separated -- head,tail -- but a list
        arrives just as often, either because the caller set the config from
        Python or because the value was written as a literal in a .conf. Both
        have to work: str() of a list is "['head', 'tail']", and splitting that
        on the comma yields "['head'" and "'tail']", which match no keypoint on
        any detection. Nothing downstream notices, because a name that matches
        nothing is indistinguishable from a detection that carries no keypoint,
        so the run reaches the training loop with an entirely empty coordinate
        target and every slot reported as not visible.
        """
        value = self._keypoint_names

        if isinstance(value, (list, tuple)):
            items = list(value)
        else:
            text = str(value).strip()

            if text.startswith('[') and text.endswith(']'):
                try:
                    parsed = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    items = text[1:-1].split(',')
                else:
                    items = (list(parsed) if isinstance(parsed, (list, tuple))
                             else [parsed])
            else:
                items = text.split(',')

        names = []

        for item in items:
            name = str(item).strip().strip('"\'').strip()

            if name:
                names.append(name)

        return names

    def _tile_channel_subsets(self, preset):
        """
        Repeat a preset's ChannelSubset indices over every frame of a video sample.

        The presets index the channels of one frame; a video sample stacks its
        frames on the channel axis, so each frame gets the same treatment.
        """
        frames = 1 + len(parse_temporal_offsets(self._temporal_offsets))
        if frames == 1:
            return list(preset)
        per_frame = int(self._num_channels)
        tiled = []
        for entry in preset:
            subset = entry.get("ChannelSubset") if isinstance(entry, dict) else None
            if subset is not None:
                channels = [c + per_frame * f for f in range(frames)
                            for c in subset["channels"]]
                entry = {"ChannelSubset": dict(subset, channels=channels)}
            tiled.append(entry)
        return tiled

    def _resolve_aug_config(self, augmentation):
        """
        Map the 'augmentation' config value to an RF-DETR aug_config.

        Returns None to defer to RF-DETR's built-in default preset. "geometric"
        is restricted to flips so no photometric/color augmentation runs, which
        would otherwise corrupt motion-infused channels.

        A preset is either a dict keyed by transform name or a list of single-key
        dicts; the list form is what lets a preset repeat a transform, which the
        motion presets need in order to treat appearance and motion channels
        differently. Both forms are passed through as-is.
        """
        key = str(augmentation).strip().lower()
        if key in ('', 'default'):
            return None
        if key == 'none':
            return {}
        if key == 'geometric':
            return {"HorizontalFlip": {"p": 0.5}, "VerticalFlip": {"p": 0.5}}

        presets = {
            'conservative': 'AUG_CONSERVATIVE',
            'aggressive': 'AUG_AGGRESSIVE',
            'aerial': 'AUG_AERIAL',
            'industrial': 'AUG_INDUSTRIAL',
            # Motion-infused inputs. Photometric ops are confined to the
            # appearance channels; the channel indices are baked into the preset
            # and must match what the augmentation pipeline writes.
            'motion_rgb': 'AUG_MOTION_RGB',
            'motion_grey': 'AUG_MOTION_GREY',
            'motion_only': 'AUG_MOTION_ONLY',
        }
        if key in presets:
            from viame.rfdetr.datasets import aug_configs as rfdetr_aug
            preset = getattr(rfdetr_aug, presets[key])
            if isinstance(preset, list):
                return self._tile_channel_subsets(preset)
            return dict(preset)

        raise ValueError(f"Unknown augmentation preset: {augmentation}")

    def _warn_if_augmentation_unavailable(self):
        """
        RF-DETR builds every augmentation through albumentations and silently
        drops the whole pipeline when the import fails, so a run configured for
        flips can train with no augmentation at all and only say so in a line of
        library log spam. Make that loud instead.
        """
        if self._resolve_aug_config(self._augmentation) in (None, {}):
            return
        try:
            import albumentations  # noqa: F401
        except ImportError:
            print(f"[RFDETRTrainer] WARNING: augmentation = "
                  f"'{self._augmentation}' was requested, but albumentations is "
                  f"not importable. RF-DETR will silently skip ALL augmentation "
                  f"and train on unaugmented imagery. Install albumentations.")

    def _resolve_adaptive_batch(self, n_gpus):
        """Replace batch_size = adaptive with concrete per-device values.

        What VRAM decides is only how the target batch is *split* -- into a
        micro-batch the smallest visible GPU can hold plus however many
        accumulation steps make up the difference. The batch the optimizer
        actually steps on stays auto_batch_target_effective on every machine,
        so the same config keeps the learning rate it was tuned with instead of
        training at whatever global batch the hardware happens to imply.
        """
        segmentation = parse_bool(self._segmentation)
        resolution = self._resolution
        if not resolution_is_set(resolution):
            table = _SEG_RESOLUTIONS if segmentation else _DET_RESOLUTIONS
            resolution = table.get(str(self._model_size).lower(), 704)

        vram_gb = smallest_visible_vram_gb()
        if vram_gb is None:
            fits = 1
        else:
            fits = adaptive_micro_batch(
                vram_gb, resolution, segmentation=segmentation,
                multi_scale=parse_bool(self._multi_scale),
                gradient_checkpointing=parse_bool(self._gradient_checkpointing),
                temporal_frames=1 + len(parse_temporal_offsets(self._temporal_offsets)),
                temporal_context_grad=parse_bool(self._temporal_context_grad))

        target = max(1, int(self._auto_batch_target_effective))
        ranks = max(1, int(n_gpus))

        # Split the target across the ranks, then over as few accumulation steps
        # as fit -- and only over ones that divide it evenly, so the global batch
        # lands on the target rather than above it. Bigger cards therefore buy
        # fewer accumulation steps, not a larger (and differently tuned) batch;
        # spending spare VRAM means raising auto_batch_target_effective and the
        # learning rate with it.
        per_rank = int(math.ceil(target / float(ranks)))
        accum = max(1, int(math.ceil(per_rank / float(fits))))
        while per_rank % accum:
            accum += 1
        micro = max(1, per_rank // accum)

        if vram_gb is None:
            print("[RFDETRTrainer] batch_size = adaptive, but no GPU is "
                  "visible; using micro-batch 1")
        else:
            print(f"[RFDETRTrainer] batch_size = adaptive: {vram_gb:.1f} GiB "
                  f"on the smallest of {ranks} GPU(s), "
                  f"{format_resolution(resolution)}"
                  f"{', segmentation' if segmentation else ''} -> fits "
                  f"{fits}/GPU, using {micro} x {accum} accum x {ranks} = "
                  f"{micro * accum * ranks}")
            if fits <= 1 and accum > 1:
                print("[RFDETRTrainer] WARNING: only one image per GPU fits at "
                      "this resolution, so the effective batch is reached "
                      "entirely by accumulation. gradient_checkpointing = True "
                      "trades ~30% speed for roughly double the micro-batch.")

        self._batch_size = micro
        self._grad_accum_steps = accum

    def _report_effective_batch(self, n_gpus):
        """
        batch_size and grad_accum_steps are per-device and the learning rate is
        never scaled by world size, so the global batch a given LR is actually
        seeing is easy to get wrong by a factor of the GPU count.
        """
        if self._batch_size == 'auto':
            return
        devices = max(int(n_gpus), 1)
        micro = int(self._batch_size)
        effective = micro * int(self._grad_accum_steps) * devices
        print(f"[RFDETRTrainer] Effective batch = {micro} x "
              f"{int(self._grad_accum_steps)} grad_accum x {devices} device(s) "
              f"= {effective} (lr = {self._learning_rate}, "
              f"lr_encoder = {self._learning_rate_encoder}, "
              f"vit_layer_decay = {self._lr_vit_layer_decay}, "
              f"component_decay = {self._lr_component_decay}"
              + (f", lr_stem = {self._lr_stem}"
                 if float(self._lr_stem) > 0 else "") + ")")

    def _resolve_scan_threads(self):
        """Threads for the COCO dimension scan; 0 auto-sizes from the CPU count.

        Oversubscribed at 4x cores because the threads block on I/O rather than
        hold the GIL; capped so a big node does not bury network storage.
        """
        configured = int(self._dataset_scan_threads)
        if configured > 0:
            return configured
        return max(1, min(32, (os.cpu_count() or 4) * 4))

    @staticmethod
    def _subsample_val_indices(val_dets, cat_name_to_id, n_sub, min_per_class):
        """Pick which validation images to keep, as a sorted index list.

        With min_per_class = 0 this is a plain uniform sample. Above 0 it first
        reserves images until every class that can reach the floor has at least
        that many instances, then fills the remaining budget uniformly.

        A uniform sample of a long-tailed set gives rare classes single-digit
        instance counts, and an AP over five boxes moves in visible steps from
        epoch to epoch -- noise that lands directly in the macro-averaged mAP that
        selects the exported checkpoint. Reserving a floor costs a few images of
        budget and cuts that variance at the source.

        Classes whose whole-set count is already below the floor take every image
        they appear in; nothing can be done for them beyond that.
        """
        import random
        from collections import Counter

        order = list(range(len(val_dets)))
        random.Random(1234).shuffle(order)

        if min_per_class <= 0:
            return sorted(order[:n_sub])

        per_image = []
        for det_set in val_dets:
            counts = Counter()
            if det_set is not None:
                for det in det_set:
                    det_type = det.type
                    if det_type is None:
                        continue
                    name = det_type.get_most_likely_class()
                    if name in cat_name_to_id:
                        counts[name] += 1
            per_image.append(counts)

        totals = Counter()
        for counts in per_image:
            totals.update(counts)

        selected = set()
        held = Counter()
        # Rarest first: a rare class has few images to draw on, and an image taken
        # for it also credits every other class in the same frame. Filling common
        # classes first would spend the budget before the tail is reached.
        for name, _ in sorted(totals.items(), key=lambda kv: kv[1]):
            for i in order:
                if held[name] >= min_per_class:
                    break
                if i in selected or not per_image[i][name]:
                    continue
                selected.add(i)
                held.update(per_image[i])

        reserved = len(selected)
        for i in order:
            if len(selected) >= n_sub:
                break
            selected.add(i)

        # Recounted over the final selection, not the reserved subset: the uniform
        # fill carries instances of its own and can lift a class over the floor.
        final = Counter()
        for i in selected:
            final.update(per_image[i])
        short = sorted(
            name for name, total in totals.items()
            if final[name] < min_per_class and total >= min_per_class
        )
        print(f"[RFDETRTrainer] Stratified validation: {reserved} chip(s) "
              f"reserved to give {len(totals)} class(es) >= {min_per_class} "
              f"instance(s)")
        if reserved > n_sub:
            print(f"[RFDETRTrainer] WARNING: the per-class floor needs "
                  f"{reserved} chips, over the val_subsample budget of {n_sub}; "
                  f"keeping all of them")
        if short:
            print(f"[RFDETRTrainer] WARNING: below the floor despite having "
                  f"enough instances overall: {', '.join(short)}")
        return sorted(selected)

    def _prepare_roboflow_dataset(self):
        """
        Convert stored kwiver data directly to Roboflow directory format
        expected by RF-DETR.

        Creates:
          rf_detr_dataset/
            train/_annotations.coco.json
            valid/_annotations.coco.json
            test/_annotations.coco.json

        Returns (dataset_dir, class_names).
        """
        from PIL import Image

        dataset_dir = ub.Path(self._train_directory) / "rf_detr_dataset"
        train_dir = dataset_dir / "train"
        valid_dir = dataset_dir / "valid"
        test_dir = dataset_dir / "test"

        train_dir.ensuredir()
        valid_dir.ensuredir()
        test_dir.ensuredir()

        # Build category mapping (0-indexed for RF-DETR)
        class_names = list(self._class_names)
        cat_name_to_id = {name: idx for idx, name in enumerate(class_names)}

        categories_json = [
            {"id": idx, "name": name, "supercategory": name}
            for idx, name in enumerate(class_names)
        ]

        seg_enabled = parse_bool(self._segmentation)
        kp_enabled = parse_bool(self._keypoints)
        kp_names = self._keypoint_names_list() if kp_enabled else []
        if kp_enabled:
            # COCO keypoint category metadata: fixed, ordered slot names.
            for category in categories_json:
                category["keypoints"] = list(kp_names)

        unreadable = []
        verify_images = parse_bool(self._verify_images)
        scan_threads = self._resolve_scan_threads()
        print(f"[RFDETRTrainer] Image scan: {scan_threads} thread(s), "
              f"truncation check {'on' if verify_images else 'off'}")

        def probe_image(item):
            """Read one image's dimensions. Returns (index, width, height, error)."""
            img_idx, img_path = item
            try:
                with open(img_path, 'rb') as fh:
                    with Image.open(fh) as im:  # lazy: header only, ~57 bytes
                        width, height = im.size
                    # Seeks past the buffer the header read filled, so it costs a
                    # second round trip per file.
                    if verify_images and not image_is_complete(fh, img_path):
                        raise OSError("image file is truncated")
            except Exception as exc:
                return img_idx, None, None, f"{type(exc).__name__}: {exc}"
            return img_idx, width, height, None

        def probe_block(items):
            """Map probe_image over (index, path) pairs, threaded when worthwhile.

            Bound by filesystem round trips, not bytes or CPU, so threads overlap
            the waiting and oversubscription helps.
            """
            if scan_threads > 1 and len(items) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=scan_threads) as pool:
                    return {i: (w, h, e) for i, w, h, e in pool.map(probe_image, items)}
            return {i: (w, h, e) for i, w, h, e in map(probe_image, items)}

        # Blocked, not all at once: one entry per image over a 5M-image split would
        # cost ~1 GB on top of the COCO lists already accumulating here.
        probe_block_size = 20000

        temporal_offsets = parse_temporal_offsets(self._temporal_offsets)
        folder_frames = {}
        temporal_stats = {"found": 0, "missing": 0}
        rate_sources = {}
        uses_seconds = any(isinstance(off, str) for off in temporal_offsets)

        def temporal_neighbours(img_path):
            """Paths of the frames at temporal_offsets from img_path, by sorted name."""
            folder, name = os.path.split(img_path)
            if folder not in folder_frames:
                ext = os.path.splitext(name)[1].lower()
                names = sorted(
                    (n for n in os.listdir(folder)
                     if os.path.splitext(n)[1].lower() == ext),
                    key=natural_sort_key)
                rate, source = (sequence_frame_rate(folder) if uses_seconds
                                else (None, "frames"))
                if rate is None and uses_seconds:
                    rate, source = float(self._temporal_fallback_rate), "fallback"
                rate_sources[source] = rate_sources.get(source, 0) + 1
                folder_frames[folder] = (
                    names, {n: i for i, n in enumerate(names)},
                    temporal_offsets_to_frames(temporal_offsets, rate or 1.0))
            names, index, frame_offsets = folder_frames[folder]
            neighbours = []
            for offset in frame_offsets:
                pos = index.get(name, -1)
                other = pos + offset if pos >= 0 else -1
                if 0 <= other < len(names):
                    neighbours.append(os.path.join(folder, names[other]))
                    temporal_stats["found"] += 1
                else:
                    # Sequence edge: repeat the frame, as the detector does at start-up.
                    neighbours.append(img_path)
                    temporal_stats["missing"] += 1
            return neighbours

        def build_coco_json(image_files, detection_sets):
            images_json = []
            annotations_json = []
            ann_id = 1
            total = min(len(image_files), len(detection_sets))
            probed = {}

            for img_idx in range(total):
                img_path = str(image_files[img_idx])
                det_set = detection_sets[img_idx]

                if img_idx % probe_block_size == 0:
                    # Only the I/O is parallel: the loop below walks kwiver
                    # detection objects, which are not safe to share.
                    probed = probe_block([
                        (i, str(image_files[i]))
                        for i in range(img_idx, min(img_idx + probe_block_size, total))
                    ])
                    # Silence here is indistinguishable from a hang.
                    if total > probe_block_size:
                        print(f"[RFDETRTrainer] Scanning image dimensions: "
                              f"{img_idx}/{total}", flush=True)

                # No exists() pre-check: probe_image's open() already catches a
                # missing path, and now reports it instead of skipping silently.
                width, height, error = probed[img_idx]
                if error is not None:
                    unreadable.append((img_path, error))
                    continue

                img_id = img_idx
                abs_path = os.path.abspath(img_path)

                images_json.append({
                    "id": img_id,
                    "file_name": abs_path,
                    "width": width,
                    "height": height,
                })
                if temporal_offsets:
                    images_json[-1]["temporal_files"] = temporal_neighbours(abs_path)

                if det_set is None:
                    continue

                for det in det_set:
                    bbox = det.bounding_box
                    x1, y1 = bbox.min_x(), bbox.min_y()
                    x2, y2 = bbox.max_x(), bbox.max_y()
                    w = x2 - x1
                    h = y2 - y1

                    if w <= 0 or h <= 0:
                        continue

                    det_type = det.type
                    if det_type is None:
                        continue
                    class_name = det_type.get_most_likely_class()
                    if class_name not in cat_name_to_id:
                        continue

                    ann = {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_name_to_id[class_name],
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }

                    # Each disconnected piece belongs to the same instance.
                    # RF-DETR rasterizes the union of these COCO polygons.
                    if seg_enabled:
                        polygons = [list(poly) for poly in det.get_flattened_polygons()
                                    if len(poly) >= 6 and polygon_area(poly) > 0]
                        if polygons:
                            ann["segmentation"] = polygons
                            ann["area"] = sum(polygon_area(poly) for poly in polygons)

                    # For a keypoint run, write the detection's named keypoints
                    # (head/tail, ...) to the COCO keypoints field in the fixed
                    # slot order; RF-DETR's loader reads them as (x, y, vis).
                    if kp_enabled:
                        flat_kps, num_vis = detection_keypoints(det, kp_names)
                        ann["keypoints"] = flat_kps
                        ann["num_keypoints"] = num_vis

                    annotations_json.append(ann)
                    ann_id += 1

            return {
                "images": images_json,
                "annotations": annotations_json,
                "categories": categories_json,
            }

        # Build train split
        train_coco = build_coco_json(
            self._train_image_files, self._train_detections
        )
        with open(train_dir / "_annotations.coco.json", "w") as f:
            json.dump(train_coco, f)
        print(f"[RFDETRTrainer] Train: {len(train_coco['images'])} images, "
              f"{len(train_coco['annotations'])} annotations")

        if kp_enabled:
            # A keypoint run whose annotations carry no VISIBLE keypoints trains
            # nothing useful and says nothing about it: loss_keypoint masks to
            # visible slots, so the coordinate head keeps its zero init and
            # emits the box centre forever, while loss_keypoint_vis still
            # descends happily on the all-absent targets. The result is a
            # checkpoint with a dead coordinate head and a normal-looking log.
            # The usual cause is an annotation reader that drops the source
            # keypoint fields, so the detections arrive without any.
            n_vis = sum(a.get("num_keypoints", 0) for a in train_coco["annotations"])
            n_ann = len(train_coco["annotations"])
            print(f"[RFDETRTrainer] Keypoints: {n_vis} visible slot(s) over "
                  f"{n_ann} annotation(s), names={kp_names}")
            if n_vis == 0:
                raise RuntimeError(
                    "keypoints=True but not one of the {} training annotations "
                    "carries a visible keypoint. The keypoint coordinate head "
                    "cannot learn from this and would train silently to a dead "
                    "zero-init. Check that the annotation reader parses the "
                    "keypoint fields of the input format, and that "
                    "keypoint_names={} matches the names on the "
                    "detections.".format(n_ann, kp_names))

        # Build valid split (from test data). Optionally subsample the vali
        # chips: seg validation forward-passes every chip at batch 1, which
        # dominates epoch time on large vali sets. The subsample is
        # deterministic so the selection signal is stable across epochs/runs.
        val_files = self._test_image_files
        val_dets = self._test_detections
        n_sub = int(self._val_subsample)
        if n_sub > 0 and len(val_files) > n_sub:
            idx = self._subsample_val_indices(
                val_dets, cat_name_to_id, n_sub,
                int(self._val_min_class_instances))
            val_files = [val_files[i] for i in idx]
            val_dets = [val_dets[i] for i in idx]
            print(f"[RFDETRTrainer] Validation subsampled to {len(val_files)} "
                  f"of {len(self._test_image_files)} chips (deterministic)")

        valid_coco = build_coco_json(val_files, val_dets)
        with open(valid_dir / "_annotations.coco.json", "w") as f:
            json.dump(valid_coco, f)
        print(f"[RFDETRTrainer] Valid: {len(valid_coco['images'])} images, "
              f"{len(valid_coco['annotations'])} annotations")

        # RF-DETR requires a test split; reuse validation data
        with open(test_dir / "_annotations.coco.json", "w") as f:
            json.dump(valid_coco, f)

        if temporal_offsets:
            found, missing = temporal_stats["found"], temporal_stats["missing"]
            print(f"[RFDETRTrainer] Video detector: offsets {temporal_offsets}, "
                  f"{found} neighbouring frame(s) found, {missing} replaced by "
                  f"their own frame")
            if uses_seconds:
                rates = {}
                for _, _, frame_offsets in folder_frames.values():
                    rates[tuple(frame_offsets)] = rates.get(tuple(frame_offsets), 0) + 1
                print(f"[RFDETRTrainer] Second offsets: sequence frame rate from "
                      f"{rate_sources} (fallback {float(self._temporal_fallback_rate):g} fps); "
                      f"frame offsets used {rates} (offsets: sequences)")
            if found == 0:
                raise RuntimeError(
                    "temporal_offsets is set but no training frame has a "
                    "neighbouring frame beside it on disk, so the video detector "
                    "would train on repeated stills. The frames must sit in "
                    "per-sequence folders in temporal order.")

        if unreadable:
            report = ub.Path(self._train_directory) / "unreadable_images.txt"
            with open(report, "w") as f:
                for path, reason in unreadable:
                    f.write(f"{path}\t{reason}\n")
            print(f"[RFDETRTrainer] WARNING: excluded {len(unreadable)} "
                  f"truncated or unreadable image(s) from training; full list "
                  f"in {report}")
            for path, reason in unreadable[:10]:
                print(f"[RFDETRTrainer]   {path} ({reason})")
            if len(unreadable) > 10:
                print(f"[RFDETRTrainer]   ... and {len(unreadable) - 10} more")

        return dataset_dir, class_names

    @report_cuda_errors("RFDETRTrainer training")
    def update_model(self):
        import torch

        # On Windows, reconfigure stdout/stderr to use UTF-8 encoding.
        # Third-party libraries (rich, etc.) use emoji characters that
        # cannot be encoded in the default cp1252 Windows codepage.
        if sys.platform == 'win32':
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, 'reconfigure'):
                    stream.reconfigure(encoding='utf-8', errors='replace')

        print("[RFDETRTrainer] Starting RF-DETR training")

        # Prepare dataset directory in Roboflow format
        dataset_dir, self._class_names = self._prepare_roboflow_dataset()

        # Determine device
        device = resolve_device_str(self._device)

        ensure_rfdetr_compatibility()

        # Python 3.14 defaults Linux to the forkserver start method, which cannot
        # pickle rfdetr's ChannelSubset transform and kills every DataLoader
        # worker. Applied here for the in-process single-GPU path below; the
        # multi-GPU subprocess does not inherit this and re-applies it itself
        # (see rf_detr_launcher.py). No-op on Python <= 3.13 and off Linux.
        ensure_fork_start_method()

        # Make the mask-loss instance cap reproducible from the config: export it
        # to the env the rfdetr criterion reads. The DDP subprocess copies
        # os.environ, so this is inherited there too.
        if int(self._max_mask_instances) > 0:
            os.environ['RFDETR_MAX_MASK_INSTANCES'] = str(int(self._max_mask_instances))

        # Box-only annotations train the mask head on the ellipse inscribed in
        # the box rather than on an empty mask, as VIAME's RF-DETR always has.
        if parse_bool(self._segmentation):
            os.environ.setdefault('RFDETR_BOX_ONLY_MASK', 'ellipse')

        # Normalize the resolution before dispatching: the multi-GPU path
        # re-serializes it with format_resolution(), which only accepts the
        # parsed form. Parsing after the dispatch would hand it the raw config
        # string and blow up on any non-square value ("960x1728").
        self._resolution = parse_resolution(self._resolution)
        self._resolution = snap_resolution(
            self._resolution, self._model_size, self._segmentation)

        self._warn_if_augmentation_unavailable()

        # Use all available GPUs by default. DDP cannot launch from this embedded
        # interpreter, so multi-GPU training runs in a subprocess (see
        # rf_detr_launcher.py); single-GPU stays in-process below.
        n_gpus = self._resolve_gpu_count(device)

        if str(self._batch_size).strip().lower() == 'adaptive':
            self._resolve_adaptive_batch(n_gpus)

        if n_gpus > 1:
            print(f"[RFDETRTrainer] {n_gpus} GPUs visible; training with DDP "
                  "across all of them")
            self._report_effective_batch(n_gpus)
            return self._train_multi_gpu(dataset_dir, n_gpus)

        self._report_effective_batch(n_gpus)

        # Select model class based on size and detection/segmentation mode
        model_size = self._model_size.lower()
        segmentation = parse_bool(self._segmentation)
        RFDETRModel = select_model_class(model_size, segmentation)
        if segmentation:
            print(f"[RFDETRTrainer] Segmentation (mask) model enabled: "
                  f"RFDETRSeg{model_size}")

        num_channels = int(self._num_channels)
        gradient_checkpointing = parse_bool(self._gradient_checkpointing)

        # Shared construction kwargs. resolution is a ModelConfig field: passing
        # it builds the network at that grid and triggers bicubic interpolation
        # of the pretrained positional embeddings to match (see
        # rfdetr.models.weights.interpolate_position_embeddings).
        model_kwargs = dict(num_channels=num_channels, device=device)
        # Explicit num_classes makes load_pretrain_weights keep every seed
        # weight except the classification head, which is reinitialized at the
        # dataset's class count. Without it a seed checkpoint's head size wins
        # and a larger dataset class count crashes CUDA in the criterion.
        if self._class_names:
            model_kwargs['num_classes'] = len(self._class_names)
        if resolution_is_set(self._resolution):
            model_kwargs['resolution'] = self._resolution
        if gradient_checkpointing:
            model_kwargs['gradient_checkpointing'] = True
        temporal_offsets = parse_temporal_offsets(self._temporal_offsets)
        if temporal_offsets:
            model_kwargs['temporal_frames'] = 1 + len(temporal_offsets)
            model_kwargs['temporal_context_grad'] = parse_bool(self._temporal_context_grad)
            print(f"[RFDETRTrainer] Video detector: {1 + len(temporal_offsets)} "
                  f"frames per sample (offsets {temporal_offsets})")
        keypoints_enabled = parse_bool(self._keypoints)
        if keypoints_enabled:
            kp_names = self._keypoint_names_list()
            if not kp_names:
                raise ValueError("keypoints=True requires at least one name in keypoint_names")
            # Every class gets the same named slots; RF-DETR's pose head takes counts per class.
            model_kwargs['use_grouppose_keypoints'] = True
            model_kwargs['num_keypoints_per_class'] = (
                [len(kp_names)] * max(1, len(self._class_names)))
            print(f"[RFDETRTrainer] Keypoint head enabled: {kp_names}")

        print(f"[RFDETRTrainer] Using RF-DETR {model_size} model on {device} "
              f"with {num_channels} input channels"
              + (f" at {format_resolution(self._resolution)}px"
                 if resolution_is_set(self._resolution) else "")
              + (" (gradient checkpointing)" if gradient_checkpointing else ""))

        # Create model. Seed via pretrain_weights so the weights survive into
        # RFDETRModelModule, which rebuilds the network from model_config inside
        # train() and loads only model_config.pretrain_weights (a load_state_dict on
        # the wrapper here would be discarded). With num_classes set above,
        # load_pretrain_weights sizes the head for this dataset and keeps the rest
        # of the checkpoint.
        seed = resolve_rfdetr_seed(self._seed_model, self._seed_model_url_fallback,
                                   RFDETRModel, [self._pretrained_dir])
        if seed:
            print(f"[RFDETRTrainer] Seeding from {seed}")
            model = RFDETRModel(pretrain_weights=seed, **model_kwargs)
        else:
            # rfdetr fetches the variant's default COCO weights itself.
            model = RFDETRModel(**model_kwargs)

        # Parse training parameters
        resume_from = self._resolve_resume()
        epochs = self._resolve_epochs(resume_from)
        # "auto" lets RF-DETR probe for the largest micro-batch that fits VRAM.
        if str(self._batch_size).strip().lower() == 'auto':
            batch_size = 'auto'
        else:
            batch_size = int(self._batch_size)
        lr = float(self._learning_rate)
        lr_encoder = float(self._learning_rate_encoder)
        lr_vit_layer_decay = float(self._lr_vit_layer_decay)
        lr_component_decay = float(self._lr_component_decay)
        grad_accum_steps = int(self._grad_accum_steps)
        weight_decay = float(self._weight_decay)
        warmup_epochs = float(self._warmup_epochs)
        use_ema = parse_bool(self._use_ema)
        ema_decay = float(self._ema_decay)
        early_stopping = parse_bool(self._early_stopping)
        early_stopping_patience = int(self._early_stopping_patience)
        multi_scale = parse_bool(self._multi_scale)
        checkpoint_interval = int(self._checkpoint_interval)
        use_tensorboard = parse_bool(self._use_tensorboard)
        aug_config = self._resolve_aug_config(self._augmentation)

        timeout_seconds = parse_timeout_seconds(self._timeout)
        stop_file = training_stop_file(self._train_directory)

        output_dir = ub.Path(self._train_directory) / "rf_detr_output"
        output_dir.ensuredir()

        # On Windows, DataLoader worker subprocesses fail because
        # multiprocessing spawn tries to re-invoke viame.exe as Python.
        train_kwargs = dict(
            dataset_dir=str(dataset_dir),
            output_dir=str(output_dir),
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lr_encoder=lr_encoder,
            lr_vit_layer_decay=lr_vit_layer_decay,
            lr_component_decay=lr_component_decay,
            grad_accum_steps=grad_accum_steps,
            weight_decay=weight_decay,
            **self._lr_schedule_kwargs(),
            use_ema=use_ema,
            ema_decay=ema_decay,
            early_stopping=early_stopping,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=float(self._early_stopping_min_delta),
            multi_scale=multi_scale,
            checkpoint_interval=checkpoint_interval,
            skip_best_epochs=int(self._skip_best_epochs),
            eval_interval=int(self._eval_interval),
            eval_max_dets=int(self._eval_max_dets),
            min_class_support=int(self._min_class_support),
            class_agnostic_eval=parse_bool(self._class_agnostic_eval),
            # Upstream's opt-in form of the fork's always-on tolerance of unreadable images.
            skip_unreadable_images=True,
            tensorboard=use_tensorboard,
            wandb=False,
        )
        if resume_from:
            train_kwargs["resume"] = resume_from
        # Omit aug_config when None so RF-DETR applies its own default preset.
        if aug_config is not None:
            train_kwargs["aug_config"] = aug_config
        # When probing for the batch size, target this per-device effective batch
        # (micro-batch * grad_accum); RF-DETR derives grad_accum_steps itself.
        if batch_size == 'auto':
            train_kwargs["auto_batch_target_effective"] = int(self._auto_batch_target_effective)
        train_kwargs.update(self._dataloader_kwargs())

        # RF-DETR (>=1.7.0) trains via PyTorch Lightning; graceful stop goes
        # through Trainer.should_stop. Inject a callback that flips it on timeout,
        # interrupt or stop file, wrapping build_trainer as train() has no other seam.
        import viame.rfdetr.training as rfdetr_training

        stop_control = rfdetr_stop_callback(timeout_seconds, stop_file)
        original_build_trainer = rfdetr_training.build_trainer
        extra_callbacks = [stop_control]
        if resume_from:
            extra_callbacks.append(rfdetr_resume_lr_callback())
        if self._uses_plateau():
            extra_callbacks.append(rfdetr_plateau_callback(warmup_epochs))

        def _build_trainer_with_stop_control(*args, **kwargs):
            trainer = original_build_trainer(*args, **kwargs)
            trainer.callbacks.extend(extra_callbacks)
            return trainer

        rfdetr_training.build_trainer = _build_trainer_with_stop_control

        # Must land before train() builds the optimizer param groups.
        apply_rfdetr_stem_lr(self._lr_stem, lr_encoder, lr_component_decay,
                             lr_vit_layer_decay)

        with TrainingInterruptHandler("RFDETRTrainer", on_interrupt=stop_control.request_stop,
                                      stop_file=stop_file) as handler:
            try:
                model.train(**train_kwargs)
            except KeyboardInterrupt:
                print("[RFDETRTrainer] Training interrupted by user")
            finally:
                rfdetr_training.build_trainer = original_build_trainer

            self._interrupted = handler.interrupted

        output = self._get_output_map(output_dir)

        print("\n[RFDETRTrainer] Model training complete!")

        return output

    def _gate_nccl_p2p(self, python, env, n_gpus):
        """
        Some hosts silently zero direct GPU-to-GPU copies. NCCL would use that
        path for every collective, so verify it first and make NCCL stage
        through host memory if it is broken. Runs in a throwaway subprocess so
        no CUDA context or NCCL communicator lingers in this one.
        """
        if "NCCL_P2P_DISABLE" in env:
            return
        cmd = [python, "-m", "viame.object_detectors.netharn.netharn.host_parallel"]
        cmd += [str(i) for i in range(n_gpus)]
        try:
            result = subprocess.run(cmd, env=env, capture_output=True,
                                    text=True, timeout=600)
        except Exception as exc:
            print(f"[RFDETRTrainer] GPU peer-copy check did not run ({exc}); "
                  "leaving NCCL peer access enabled", flush=True)
            return
        if result.returncode == 0:
            return
        if "corrupted across GPUs" not in result.stdout:
            print("[RFDETRTrainer] GPU peer-copy check failed to run; leaving "
                  "NCCL peer access enabled\n" + result.stderr.strip()[-2000:],
                  flush=True)
            return
        print("[RFDETRTrainer] Direct GPU-to-GPU copies are corrupted on this "
              "host; setting NCCL_P2P_DISABLE=1 so DDP stages through host "
              "memory\n" + result.stdout.strip(), flush=True)
        env["NCCL_P2P_DISABLE"] = "1"

    def _resolve_gpu_count(self, device):
        """Number of GPUs to train on. 'auto' uses all visible GPUs; a pinned
        cuda:N device or a CPU device forces a single-process run."""
        requested = str(self._devices).strip().lower()
        if requested not in ('auto', ''):
            try:
                return self._cap_to_ddp_support(max(0, int(requested)))
            except ValueError:
                pass
        if str(device).startswith('cpu'):
            return 0
        if ':' in str(device):
            return 1
        try:
            import torch
            count = torch.cuda.device_count()
        except Exception:
            return 1

        return self._cap_to_ddp_support(count)

    @staticmethod
    def _cap_to_ddp_support(count):
        """Hold a multi-GPU request to one GPU when DDP cannot run.

        Multi-GPU means DDP, and DDP on GPUs means NCCL. The Windows build has
        torch.distributed -- it is built with libuv now -- but gloo is its only
        backend, and Lightning asks for NCCL whenever the device is CUDA. One
        GPU trains; two would die on the first collective, after chipping the
        dataset and spawning the ranks. See `ddp_available`.
        """
        if count > 1 and not ddp_available():
            print(f"[RFDETRTrainer] {count} GPUs requested, but this PyTorch "
                  "build has no NCCL, which DDP needs for GPU collectives. "
                  "Training on one GPU.", flush=True)
            return 1

        return count

    def _resolve_strategy(self, n_gpus):
        strat = str(self._strategy).strip().lower()
        if strat not in ('auto', ''):
            return self._strategy
        return 'ddp_find_unused_parameters_true'

    def _resolve_resume(self):
        """Return the ckpt_path to resume from, or '' for a fresh run.

        Resume reuses seed_model rather than taking a path of its own. The
        network is built and head-aligned from model_config.pretrain_weights
        before fit(ckpt_path=) restores into it, so two separate paths could
        disagree on num_classes and fail the restore on class_embed, and a
        resume path with no seed_model would build the default 90-class head
        that a single-class checkpoint cannot load into.
        """
        if not parse_bool(self._resume):
            return ''
        path = str(self._seed_model).strip()
        if not path:
            raise ValueError(
                "resume = true requires seed_model to point at the checkpoint "
                "to continue (rf_detr_output/last.ckpt).")
        if not os.path.exists(path):
            raise ValueError(f"resume seed_model does not exist: {path}")
        if not path.endswith('.ckpt'):
            raise ValueError(
                f"resume needs a PyTorch-Lightning .ckpt, got: {path}. The "
                "checkpoint_best_*.pth files carry weights but no optimizer or "
                "EMA state, so there is nothing to resume -- set resume = "
                "false to warm-start from one of those instead.")
        return path

    def _resolve_epochs(self, resume_from):
        """Total epochs to pass to fit(). A resumed checkpoint that already
        finished its schedule would restore and stop without training a step,
        so extend the total to the next multiple of max_epochs -- a finished
        run continued with --continue trains another full round, while a
        partially-trained one (including a prior extension) just runs to the
        end of its current round."""
        epochs = int(self._max_epochs)
        if not resume_from:
            return epochs
        import torch
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        # last.ckpt is written inside the final epoch's end-of-epoch hooks, so
        # the stored epoch is the just-finished one; Lightning only advances
        # past it at restore time.
        try:
            saved_epoch = int(ckpt["epoch"])
        except (KeyError, TypeError, ValueError):
            saved_epoch = int(ckpt["loops"]["fit_loop"]
                              ["epoch_progress"]["current"]["processed"])
        completed = saved_epoch + 1
        del ckpt
        total = epochs * (completed // epochs + 1)
        if total != epochs:
            print(f"[RFDETRTrainer] Resume checkpoint has completed "
                  f"{completed} epochs; extending schedule to {total} total")
        return total

    def _dataloader_kwargs(self):
        """Accuracy-neutral DataLoader tuning passed to model.train().

        persistent_workers/prefetch_factor only apply when num_workers > 0, and
        Windows can only keep workers for 3-channel runs -- see
        spawn_safe_worker_count().
        """
        num_workers = spawn_safe_worker_count(
            self._num_workers, num_channels=self._num_channels,
            reason_prefix="[RFDETRTrainer] ")
        kw = dict(num_workers=num_workers, pin_memory=parse_bool(self._pin_memory))
        if num_workers > 0:
            kw["persistent_workers"] = parse_bool(self._persistent_workers)
            kw["prefetch_factor"] = int(self._prefetch_factor)
        return kw

    def _uses_plateau(self):
        return str(self._lr_scheduler).strip().lower() == "plateau"

    def _selection_metric(self):
        """The validation metric best-checkpoint selection and early stopping
        follow, as rfdetr.training.trainer._append_training_callbacks names it
        for best_model_metric "map" (the default, which VIAME keeps)."""
        segmentation = parse_bool(self._segmentation)
        if parse_bool(self._keypoints) and not segmentation:
            return "val/keypoint_map_50_95"
        metric = "val/segm_mAP_50_95" if segmentation else "val/mAP_50_95"
        if int(self._min_class_support) > 0:
            metric += "_gated"
        return metric

    def _lr_schedule_kwargs(self):
        """TrainConfig fields for the configured learning-rate schedule."""
        name = str(self._lr_scheduler).strip().lower()
        if name != "plateau":
            return {"lr_scheduler": name,
                    "lr_scheduler_kwargs": {"lr_drop": int(self._lr_drop)},
                    "warmup_epochs": float(self._warmup_epochs)}
        patience = int(self._lr_plateau_patience)
        if patience < 1:
            raise ValueError("lr_plateau_patience must be at least 1")
        # Torch counts the evaluations a cut waits beyond the first without
        # a gain; lr_plateau_patience counts the one that triggers it too,
        # as early_stopping_patience does.
        return {
            "lr_scheduler": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "lr_scheduler_kwargs": {
                "mode": "max",
                "factor": float(self._lr_plateau_factor),
                "patience": patience - 1,
                "cooldown": int(self._lr_plateau_cooldown),
                "threshold": float(self._early_stopping_min_delta),
                "threshold_mode": "abs",
            },
            "lr_scheduler_interval": "epoch",
            "lr_scheduler_monitor": self._selection_metric(),
            # rfdetr cannot put its warmup in front of a plateau schedule;
            # rfdetr_plateau_callback runs the ramp instead.
            "warmup_epochs": 0.0,
        }

    def _train_multi_gpu(self, dataset_dir, n_gpus):
        """Launch DDP training in a subprocess across all GPUs. PTL re-execs the
        entrypoint once per rank; this process waits, then packages the result."""
        output_dir = ub.Path(self._train_directory) / "rf_detr_output"
        output_dir.ensuredir()

        if str(self._batch_size).strip().lower() == 'auto':
            batch_size = 'auto'
        else:
            batch_size = int(self._batch_size)

        resume_from = self._resolve_resume()
        train_kwargs = dict(
            dataset_dir=str(dataset_dir),
            output_dir=str(output_dir),
            epochs=self._resolve_epochs(resume_from),
            batch_size=batch_size,
            lr=float(self._learning_rate),
            lr_encoder=float(self._learning_rate_encoder),
            lr_vit_layer_decay=float(self._lr_vit_layer_decay),
            lr_component_decay=float(self._lr_component_decay),
            grad_accum_steps=int(self._grad_accum_steps),
            weight_decay=float(self._weight_decay),
            **self._lr_schedule_kwargs(),
            use_ema=parse_bool(self._use_ema),
            ema_decay=float(self._ema_decay),
            early_stopping=parse_bool(self._early_stopping),
            early_stopping_patience=int(self._early_stopping_patience),
            early_stopping_min_delta=float(self._early_stopping_min_delta),
            multi_scale=parse_bool(self._multi_scale),
            checkpoint_interval=int(self._checkpoint_interval),
            skip_best_epochs=int(self._skip_best_epochs),
            eval_interval=int(self._eval_interval),
            eval_max_dets=int(self._eval_max_dets),
            min_class_support=int(self._min_class_support),
            class_agnostic_eval=parse_bool(self._class_agnostic_eval),
            # Upstream's opt-in form of the fork's always-on tolerance of unreadable images.
            skip_unreadable_images=True,
            tensorboard=parse_bool(self._use_tensorboard),
            wandb=False,
            class_names=list(self._class_names),
            devices=n_gpus,
            strategy=self._resolve_strategy(n_gpus),
        )
        if resume_from:
            train_kwargs["resume"] = resume_from
        ddp_timeout = int(self._ddp_timeout)
        if ddp_timeout > 0:
            train_kwargs["ddp_timeout_seconds"] = ddp_timeout
        if batch_size == 'auto':
            train_kwargs["auto_batch_target_effective"] = \
                int(self._auto_batch_target_effective)
        aug_config = self._resolve_aug_config(self._augmentation)
        if aug_config is not None:
            train_kwargs["aug_config"] = aug_config
        train_kwargs.update(self._dataloader_kwargs())

        params = dict(
            model_size=self._model_size.lower(),
            segmentation=parse_bool(self._segmentation),
            keypoints=parse_bool(self._keypoints),
            keypoint_names=self._keypoint_names_list(),
            num_channels=int(self._num_channels),
            resolution=format_resolution(self._resolution),
            gradient_checkpointing=parse_bool(self._gradient_checkpointing),
            temporal_frames=1 + len(parse_temporal_offsets(self._temporal_offsets)),
            temporal_context_grad=parse_bool(self._temporal_context_grad),
            seed_model=self._seed_model,
            seed_model_url_fallback=str(self._seed_model_url_fallback),
            pretrained_dir=self._pretrained_dir,
            class_names=list(self._class_names),
            # Not a TrainConfig field, so it cannot ride in train_kwargs (pydantic
            # extra="ignore" would drop it silently). The launcher applies it as a
            # patch per rank instead.
            lr_stem=float(self._lr_stem),
            lr_plateau=self._uses_plateau(),
            warmup_epochs=float(self._warmup_epochs),
            # Every rank stops on these; see rfdetr_stop_callback.
            timeout_seconds=parse_timeout_seconds(self._timeout),
            stop_file=os.path.abspath(training_stop_file(self._train_directory)),
            train_kwargs=train_kwargs,
        )

        params_path = os.path.join(self._train_directory,
                                   "rf_detr_mgpu_params.json")
        with open(params_path, 'w') as f:
            json.dump(params, f)

        # This install's own interpreter, so VIAME's version-specific extension
        # modules (torch/torchvision/rfdetr) import in the subprocess. Anything
        # found on PATH instead can be an unrelated interpreter -- a base conda
        # env, or on Windows a Microsoft Store alias that is not one at all.
        python = find_python_interpreter()

        if not python:
            raise RuntimeError(
                "Multi-GPU RF-DETR training needs a standalone Python "
                "interpreter to launch the DDP ranks, and none was found "
                "beside this install or on PATH. Pin a single GPU with "
                "trainer:rf_detr:device = cuda:0 to train in-process instead.")

        impl = os.path.join(os.path.dirname(__file__), "rf_detr_launcher.py")

        # The embedded VIAME interpreter resolves its packages via sys.path
        # entries that are not all present in the inherited PYTHONPATH env var,
        # so a plain subprocess can find a partial/!=torchvision. Propagate this
        # process's sys.path AND the site dirs of the packages it actually
        # imported (torch/torchvision/rfdetr) so the DDP subprocess (and PTL's
        # per-rank re-execs) import exactly what this process does.
        env = dict(os.environ)
        # Vendored trees are excluded. The embedded interpreter carries
        # `setuptools/_vendor` on sys.path, and propagating it puts that ahead
        # of site-packages for the child, which then imports setuptools' old
        # vendored typing_extensions rather than the real one and dies on
        # `cannot import name 'Sentinel'` -- pydantic_core needs it, rfdetr
        # imports pydantic, so DDP training fails before the first batch. A
        # `_vendor` directory is a package's private copy of its own
        # dependencies and belongs only to that package's import machinery.
        extra_paths = [p for p in sys.path
                       if "_vendor" not in p.replace("\\", "/").split("/")]
        for mod_name in ("torch", "torchvision", "rfdetr", "viame"):
            try:
                mod = __import__(mod_name)
                extra_paths.append(
                    os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__))))
            except Exception:
                pass
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            extra_paths.append(existing_pp)
        # De-dup while preserving order.
        seen = set()
        ordered = []
        for p in extra_paths:
            if p and p not in seen:
                seen.add(p)
                ordered.append(p)
        env["PYTHONPATH"] = os.pathsep.join(ordered)

        self._gate_nccl_p2p(python, env, n_gpus)

        print(f"[RFDETRTrainer] Launching {n_gpus}-GPU DDP training: "
              f"{python} {impl}", flush=True)
        # Its own process group: a terminal Ctrl+C then reaches only this
        # process, which asks the ranks to stop through the stop file so they
        # finish the batch and keep their checkpoints.
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                 if os.name == "nt" else {"start_new_session": True})
        proc = subprocess.Popen([python, impl, params_path], env=env, **group)

        def request_stop():
            with open(params["stop_file"], "w") as f:
                f.write("stop\n")

        try:
            with TrainingInterruptHandler("RFDETRTrainer", on_interrupt=request_stop,
                                          stop_file=params["stop_file"]):
                returncode = proc.wait()
        except BaseException:
            # A second interrupt, or anything else: do not leave the ranks running.
            if proc.poll() is None:
                proc.kill() if os.name == "nt" else os.killpg(proc.pid, signal.SIGKILL)
            raise
        try:
            if returncode != 0:
                raise subprocess.CalledProcessError(returncode, proc.args)
        except subprocess.CalledProcessError as exc:
            # A rank killed by SIGKILL is the kernel/cgroup OOM killer reclaiming
            # host RAM -- it raises no Python exception and no CUDA OOM, so the
            # bare CalledProcessError gives no hint of the actual cause. Every
            # rank forks num_workers DataLoader workers, so host memory scales as
            # n_gpus * num_workers * prefetch_factor * batch_size.
            if exc.returncode == -9:
                n_workers = int(self._num_workers)
                raise RuntimeError(
                    f"A DDP rank was killed with SIGKILL, which means the host "
                    f"(not the GPU) ran out of memory. This run had {n_gpus} "
                    f"ranks x {n_workers} DataLoader workers = "
                    f"{n_gpus * n_workers} worker processes, each prefetching "
                    f"{int(self._prefetch_factor)} x {self._batch_size} images. "
                    f"Ask the scheduler for more memory (Slurm: --mem and "
                    f"--cpus-per-task), or lower num_workers / prefetch_factor / "
                    f"val_subsample."
                ) from exc
            if exc.returncode == -6:
                secs = int(self._ddp_timeout) or 1800
                raise RuntimeError(
                    f"A DDP rank aborted with SIGABRT: the NCCL watchdog tore "
                    f"every rank down after a collective sat unmatched for "
                    f"{secs}s (ddp_timeout). The ranks that report the timeout "
                    f"are the victims -- the cause is whichever rank is MISSING "
                    f"from those errors. Search the log above for that rank's "
                    f"'[rankN]:' traceback; it precedes the timeout by {secs}s "
                    f"and names the real failure."
                ) from exc
            raise

        output = self._get_output_map(output_dir)
        print("\n[RFDETRTrainer] Model training complete!")
        return output

    def _get_output_map(self, output_dir):
        """
        Build and return output map containing template replacements and
        file copies. The C++ process_trainer_output handles copying files
        to the output directory and generating the pipeline from a template.
        """
        output = {}
        output_model_name = "trained_detector.pth"

        # Find the best checkpoint
        output_dir = ub.Path(output_dir)
        checkpoint_candidates = sorted(output_dir.glob("*.pth"))

        best_candidates = [
            output_dir / "checkpoint_best_total.pth",
            output_dir / "checkpoint_best_ema.pth",
            output_dir / "checkpoint_best_regular.pth",
            output_dir / "checkpoint_best.pth",
        ]

        final_ckpt = None
        for candidate in best_candidates:
            if candidate.exists():
                final_ckpt = candidate
                break

        if final_ckpt is None and checkpoint_candidates:
            final_ckpt = checkpoint_candidates[-1]

        # Best-checkpoint selection needs enough validation signal to fire. A
        # short run -- few optimizer steps, small val_subsample -- can finish
        # without ever writing a checkpoint_best_*.pth, leaving only the
        # last.ckpt that PyTorch-Lightning saves each epoch. That is still a
        # trained model, so use it rather than returning nothing.
        if final_ckpt is None:
            last_ckpt = output_dir / "last.ckpt"
            if last_ckpt.exists():
                print("\n[RFDETRTrainer] No best checkpoint was selected; "
                      "falling back to last.ckpt. Short runs may not produce "
                      "enough validation signal to rank checkpoints.")
                final_ckpt = last_ckpt

        # Returning an empty output map here used to be silent: update_model()
        # printed "Model training complete!" anyway and the tool exited 0 after
        # writing a pipeline with no weights behind it.
        if final_ckpt is None:
            raise RuntimeError(
                "RF-DETR training produced no checkpoint in {}. The trainer "
                "output above carries the reason; no model was written.".format(
                    output_dir))

        # Embed class metadata into the checkpoint so the detector knows
        # the trained categories and model architecture.
        if hasattr(self, '_class_names') and self._class_names:
            import torch
            checkpoint = torch.load(final_ckpt, map_location='cpu', weights_only=False)
            if not isinstance(checkpoint, dict):
                checkpoint = {'model': checkpoint}
            args = checkpoint.get('args', {})
            if not isinstance(args, dict):
                args = vars(args)
            # rfdetr may pre-seed args['num_classes']=None, so check the value,
            # not just key presence, or the deployed model gets num_classes=None.
            if not args.get('num_classes'):
                args['num_classes'] = len(self._class_names)
            args['class_names'] = self._class_names
            args['model_size'] = self._model_size
            args['segmentation'] = parse_bool(self._segmentation)
            if parse_bool(self._keypoints):
                args['keypoints'] = True
                args['keypoint_names'] = self._keypoint_names_list()
                args['num_keypoints'] = len(self._keypoint_names_list())
                args['num_keypoints_per_class'] = (
                    [len(self._keypoint_names_list())] * max(1, len(self._class_names)))
            args['num_channels'] = int(self._num_channels)
            temporal_offsets = parse_temporal_offsets(self._temporal_offsets)
            if temporal_offsets:
                args['temporal_frames'] = 1 + len(temporal_offsets)
                args['temporal_offsets'] = temporal_offsets
            if resolution_is_set(self._resolution):
                args['resolution'] = self._resolution
            checkpoint['args'] = args
            torch.save(checkpoint, final_ckpt)
            print(f"[RFDETRTrainer] Embedded {len(self._class_names)} class names into checkpoint")

        algo = "rf_detr"

        output["type"] = algo

        # Config key matching rf_detr detector inference config
        output[algo + ":weight"] = output_model_name

        # Record the architecture in the generated pipeline so inference builds
        # the right model directly, without having to recover it from the
        # checkpoint weights. model_size and segmentation select the model class;
        # num_channels and resolution size the inputs and positional embeddings.
        output[algo + ":model_size"] = str(self._model_size)
        output[algo + ":num_channels"] = str(int(self._num_channels))
        output[algo + ":segmentation"] = str(parse_bool(self._segmentation))
        # Written out so the model keeps low-scoring boxes on installs whose
        # detector default is still the old 0.5; DIVE filters at 0.1 itself
        output[algo + ":threshold"] = "0.1"
        if resolution_is_set(self._resolution):
            output[algo + ":resolution"] = format_resolution(self._resolution)

        # File copy entry (key=destination filename, value=source path)
        output[output_model_name] = str(final_ckpt)

        print(f"\nModel found at: {final_ckpt}")
        print(f"\nThe {self._train_directory} directory can now be deleted, "
              "unless you want to review training metrics first.")

        return output


def __vital_algorithm_register__():
    register_vital_algorithm(
        RFDETRTrainer, "rf_detr", "PyTorch RF-DETR detection training routine"
    )
