# This file is part of VIAME, and is distributed under an OSI-approved        #
# BSD 3-Clause License. See top-level LICENSE.txt or                          #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.           #
"""Standalone RF-DETR training entrypoint for multi-GPU (DDP) runs.

The embedded viame train interpreter cannot launch DDP (which needs a
re-executable script with a ``__main__`` guard), so rf_detr_trainer.py spawns
this module as a subprocess when more than one GPU is available. PTL then
re-execs it once per rank. Parameters arrive as a JSON file (argv[1])."""
import os
import sys
import json


def build_and_train(params):
    import warnings

    import torch

    # rfdetr points its CSVLogger at output_dir with no name/version, so
    # hparams.yaml lands beside the checkpoints and ModelCheckpoint then reports
    # the directory as non-empty on a clean run. Expected, not a resume.
    warnings.filterwarnings(
        "ignore",
        message=r".*Checkpoint directory .* exists and is not empty.*",
        module=r"pytorch_lightning\.callbacks\.model_checkpoint")

    from viame.object_detectors.base import (
        apply_rfdetr_stem_lr, ensure_fork_start_method,
        ensure_rfdetr_compatibility, parse_resolution, resolution_is_set,
        resolve_rfdetr_seed, rfdetr_plateau_callback, rfdetr_resume_lr_callback,
        rfdetr_stop_callback)

    # Python 3.14 defaults Linux to the forkserver start method, which cannot
    # pickle rfdetr's ChannelSubset transform and kills every DataLoader worker.
    # PTL re-execs this script per rank, so each rank runs this before building
    # its own dataloaders. No-op on Python <= 3.13 and off Linux.
    ensure_fork_start_method()

    # rf_detr_trainer.py applies this shim in ITS process; we are a fresh
    # subprocess (and PTL re-execs us again per rank), so apply it here too.
    ensure_rfdetr_compatibility()

    from viame import rfdetr
    if params.get("segmentation"):
        sizes = {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall",
                 "medium": "RFDETRSegMedium", "large": "RFDETRSegLarge"}
    else:
        sizes = {"nano": "RFDETRNano", "small": "RFDETRSmall",
                 "medium": "RFDETRMedium", "base": "RFDETRBase",
                 "large": "RFDETRLarge"}
    model_cls = getattr(rfdetr, sizes[params["model_size"]])

    model_kwargs = dict(num_channels=params["num_channels"], device="cuda")
    # Explicit num_classes makes load_pretrain_weights keep every seed weight
    # except the classification head, which is reinitialized at the dataset's
    # class count (see rf_detr_trainer.py).
    if params.get("class_names"):
        model_kwargs["num_classes"] = len(params["class_names"])
    # Arrives as a string ("1280" or "960x1728") so a non-square pair survives JSON.
    resolution = parse_resolution(params.get("resolution", 0))
    if resolution_is_set(resolution):
        model_kwargs["resolution"] = resolution
    if params.get("gradient_checkpointing"):
        model_kwargs["gradient_checkpointing"] = True
    if int(params.get("temporal_frames", 1) or 1) > 1:
        model_kwargs["temporal_frames"] = int(params["temporal_frames"])
        model_kwargs["temporal_context_grad"] = bool(params.get("temporal_context_grad"))
    if params.get("keypoints") and params.get("keypoint_names"):
        # Every class gets the same named slots; RF-DETR's pose head takes counts per class.
        model_kwargs["use_grouppose_keypoints"] = True
        model_kwargs["num_keypoints_per_class"] = (
            [len(params["keypoint_names"])] * max(1, len(params.get("class_names") or [])))

    # Seed from a prior checkpoint by routing it through pretrain_weights. train()
    # rebuilds the network inside RFDETRModelModule from model_config and loads
    # only model_config.pretrain_weights, so a post-construction load_state_dict on
    # the wrapper would be silently discarded. With num_classes set above,
    # load_pretrain_weights sizes the head for this dataset and keeps the rest
    # of the checkpoint.
    seed = resolve_rfdetr_seed(params.get("seed_model"), params.get("seed_model_url_fallback", False),
                               model_cls, [params.get("pretrained_dir") or ""])
    if seed:
        print(f"[rf_detr_launcher] Seeding from {seed}", flush=True)
        model = model_cls(pretrain_weights=seed, **model_kwargs)
    else:
        # rfdetr fetches the variant's default COCO weights itself.
        model = model_cls(**model_kwargs)

    train_kwargs = params["train_kwargs"]

    # TrainConfig is a pydantic model with the default extra="ignore", so an rfdetr
    # predating ddp_timeout_seconds would drop it silently and leave the run on the
    # 30-minute watchdog while the config claims otherwise. Say so instead.
    if "ddp_timeout_seconds" in train_kwargs:
        from viame.rfdetr.config import TrainConfig

        if "ddp_timeout_seconds" not in getattr(TrainConfig, "model_fields", {}):
            print("[rf_detr_launcher] WARNING: installed rfdetr does not support "
                  "ddp_timeout_seconds; DDP stays on PyTorch-Lightning's 30-minute "
                  "process-group timeout.", flush=True)
            train_kwargs.pop("ddp_timeout_seconds")

    # PTL re-execs this script per rank and each rank builds its own optimizer,
    # so this has to be applied here rather than inherited from the parent, and
    # before train() constructs the param groups.
    apply_rfdetr_stem_lr(
        params.get("lr_stem", 0.0),
        train_kwargs["lr_encoder"],
        train_kwargs["lr_component_decay"],
        train_kwargs["lr_vit_layer_decay"],
    )

    # Callbacks every rank needs, since PTL re-execs this script per rank and each
    # builds its own trainer; train() exposes no callbacks seam, so wrap
    # build_trainer. rf_detr_trainer.py injects the same ones on the single-GPU path.
    import viame.rfdetr.training as rfdetr_training

    extra_callbacks = [rfdetr_stop_callback(
        params.get("timeout_seconds"), params.get("stop_file"))]
    # A resume restores the optimizer and scheduler, learning rates included, so
    # without this the config's LRs are silently discarded.
    if train_kwargs.get("resume"):
        extra_callbacks.append(rfdetr_resume_lr_callback())
    if params.get("lr_plateau"):
        extra_callbacks.append(rfdetr_plateau_callback(params.get("warmup_epochs", 0.0)))

    original_build_trainer = rfdetr_training.build_trainer

    def _build_trainer_with_callbacks(*args, **kwargs):
        trainer = original_build_trainer(*args, **kwargs)
        trainer.callbacks.extend(extra_callbacks)
        return trainer

    rfdetr_training.build_trainer = _build_trainer_with_callbacks

    model.train(**train_kwargs)


if __name__ == "__main__":
    # This script lives in viame/pytorch/, which contains helper packages named
    # torchvision, netharn and srnn. Python puts the script's own directory at
    # sys.path[0], so those would SHADOW the real PyPI packages (the local
    # torchvision has no .transforms) and break "import rfdetr". Drop the script
    # directory so torch/torchvision/rfdetr resolve to the installed packages.
    # This also runs on PyTorch-Lightning's per-rank re-execs of this script.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != _here]
    build_and_train(json.load(open(sys.argv[1])))
