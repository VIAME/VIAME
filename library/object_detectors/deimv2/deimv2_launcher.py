# This file is part of VIAME, and is distributed under an OSI-approved        #
# BSD 3-Clause License. See top-level LICENSE.txt or                          #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.           #
"""Standalone DEIMv2 training and export entrypoint.

deimv2_trainer.py writes the dataset and a parameter file, then runs this
module as a subprocess: "prepare <params.json>" writes the training YAML,
"train" runs it (once per GPU, under torch.distributed.run when there are
several) and "export" turns the best checkpoint into the ONNX package the onnx
detector loads, recording what it wrote in <output_dir>/result.json."""
import json
import os
import sys
import types


def log(message):
    print(f"[deimv2_launcher] {message}", flush=True)


def import_deimv2():
    """Import the deimv2 package, standing in for its optional FLOPs counter."""
    try:
        import calflops  # noqa: F401
    except ImportError:
        # Only used to print a model summary line before training starts.
        stub = types.ModuleType("calflops")
        stub.calculate_flops = lambda **kwargs: ("n/a", "n/a", None)
        sys.modules["calflops"] = stub
    from viame import deimv2
    alias_transform_hooks()
    return deimv2


def alias_transform_hooks():
    """Let upstream's transforms run on torchvision >= 0.21.

    They implement the v2 hooks under their old private names, _transform and
    _get_params, which newer torchvision calls transform and make_params."""
    import inspect
    import pkgutil
    import importlib
    from torchvision.transforms import v2
    import viame.deimv2.data.transforms as package

    if not hasattr(v2.Transform, "make_params"):
        return
    for info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if not issubclass(cls, v2.Transform) or cls.__module__ != module.__name__:
                continue
            for old, new in (("_transform", "transform"), ("_get_params", "make_params")):
                if old in vars(cls) and new not in vars(cls):
                    setattr(cls, new, vars(cls)[old])


def variant_config_path(variant):
    import viame.deimv2.configs as _vendored_submodule; from viame import deimv2
    root = list(deimv2.configs.__path__)[0]
    family = "dinov3" if variant in ("s", "m", "l", "x") else "hgnetv2"
    path = os.path.join(root, "deimv2", f"deimv2_{family}_{variant}_coco.yml")
    if not os.path.isfile(path):
        raise RuntimeError(f"No DEIMv2 configuration for variant '{variant}' at {path}")
    return path


def load_merged_yaml(path):
    from viame.deimv2.core.yaml_utils import load_config
    # An explicit dict: upstream's default argument is shared between calls.
    return load_config(path, cfg={})


def variant_normalization(variant_cfg):
    """(mean, std) the variant normalises its input with, or (None, None)."""
    ops = variant_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]
    for op in ops:
        if op.get("type") == "Normalize":
            return list(op["mean"]), list(op["std"])
    return None, None


def num_top_queries(variant_cfg, n_classes):
    """The variant's postprocessor top-k, capped at the queries x classes
    scores it chooses from; None when the variant does not say."""
    try:
        top = int(variant_cfg["PostProcessor"]["num_top_queries"])
        queries = int(variant_cfg["DEIMTransformer"]["num_queries"])
    except (KeyError, TypeError, ValueError):
        return None
    return max(1, min(top, queries * max(int(n_classes), 1)))


def build_config(params):
    """Write the training YAML for this run; returns its path."""
    import yaml

    variant_path = variant_config_path(params["variant"])
    variant_cfg = load_merged_yaml(variant_path)
    mean, std = variant_normalization(variant_cfg)

    size = int(params["resolution"])
    aug_epochs = int(params["max_epochs"])
    no_aug_epochs = int(params["no_aug_epochs"])
    total_epochs = aug_epochs + no_aug_epochs
    # Upstream's fine-tuning recipe: plain augmentation, then mosaic/mixup up
    # to the flat-LR boundary, then cosine decay, then the no-augmentation tail.
    start_epoch = min(int(params["aug_start_epoch"]), max(aug_epochs - 1, 0))
    flat_epoch = min(start_epoch + aug_epochs // 2, aug_epochs)

    normalize = ([{"type": "Normalize", "mean": mean, "std": std}]
                 if mean is not None else [])
    train_ops = [
        {"type": "Mosaic", "output_size": size // 2, "rotation_range": 10,
         "translation_range": [0.1, 0.1], "scaling_range": [0.5, 1.5],
         "probability": 1.0, "fill_value": 0, "use_cache": True,
         "max_cached_images": 50, "random_pop": True},
        {"type": "RandomPhotometricDistort", "p": 0.5},
        {"type": "RandomZoomOut", "fill": 0},
        {"type": "RandomIoUCrop", "p": 0.8},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [size, size]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
    ] + normalize + [
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ]
    val_ops = [
        {"type": "Resize", "size": [size, size]},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
    ] + normalize

    cfg = {
        "__include__": [variant_path],
        "output_dir": params["output_dir"],
        "num_classes": len(params["class_names"]),
        "remap_mscoco_category": False,
        "eval_spatial_size": [size, size],
        "use_amp": bool(params["amp"]),
        "print_freq": int(params["print_interval"]),
        "checkpoint_freq": int(params["checkpoint_interval"]),
        "epoches": total_epochs,
        "flat_epoch": flat_epoch,
        "no_aug_epoch": no_aug_epochs,
        "warmup_iter": int(params["warmup_iters"]),
        "train_dataloader": {
            "total_batch_size": int(params["batch_size"]),
            "num_workers": int(params["num_workers"]),
            "dataset": {
                "img_folder": "/",
                "ann_file": params["train_json"],
                "transforms": {
                    "ops": train_ops,
                    "policy": {"epoch": [start_epoch, flat_epoch, aug_epochs]},
                    "mosaic_prob": float(params["mosaic_prob"]),
                },
            },
            "collate_fn": {
                "base_size": size,
                "base_size_repeat": int(params["multiscale_repeat"]) or None,
                "mixup_prob": float(params["mixup_prob"]),
                "mixup_epochs": [start_epoch, flat_epoch],
                "copyblend_prob": float(params["copyblend_prob"]),
                "copyblend_epochs": [start_epoch, aug_epochs],
                "stop_epoch": aug_epochs,
            },
        },
        "val_dataloader": {
            "total_batch_size": int(params["val_batch_size"]),
            "num_workers": int(params["num_workers"]),
            "dataset": {
                "img_folder": "/",
                "ann_file": params["val_json"],
                "transforms": {"ops": val_ops},
            },
        },
        "DEIMCriterion": {"matcher": {
            "matcher_change_epoch": max(int(0.9 * aug_epochs), 1)}},
        # Read by DetSolver.fit on VIAME's DEIMv2 fork (branch viame/main).
        # Counting starts with mosaic and mixup, whose arrival dips mAP.
        "early_stopping": {
            "enabled": bool(params.get("early_stopping", False)),
            "aug_patience": int(params.get("early_stopping_aug_patience", 0)),
            "no_aug_patience": int(params.get("early_stopping_no_aug_patience", 0)),
            "min_delta": float(params.get("early_stopping_min_delta", 0.0)),
            "ignore_before": start_epoch,
        },
    }

    # The postprocessor keeps the top-k of queries x classes, and upstream's
    # k of 300 was set for COCO's 80 classes: with atto, femto or pico (100,
    # 150, 200 queries) and few classes it asks for more scores than exist,
    # and the first validation pass fails in torch.topk.
    top = num_top_queries(variant_cfg, len(params["class_names"]))
    if top is not None:
        cfg["PostProcessor"] = {"num_top_queries": top}

    # Learning rates: the variant's parameter groups, with its own values
    # unless the trainer set them.
    optimizer = variant_cfg["optimizer"]
    if params.get("learning_rate"):
        optimizer["lr"] = float(params["learning_rate"])
    if params.get("backbone_learning_rate"):
        for group in optimizer.get("params", []):
            if "lr" in group:
                group["lr"] = float(params["backbone_learning_rate"])
    if params.get("weight_decay"):
        optimizer["weight_decay"] = float(params["weight_decay"])
    cfg["optimizer"] = optimizer

    path = os.path.join(params["output_dir"], "train_config.yml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def seed_path(params):
    """Where the seed checkpoint is read from, in upstream's tuning format."""
    seed = params.get("seed_model") or ""
    if seed.endswith(".safetensors"):
        return os.path.join(params["output_dir"], "seed_model.pth")
    return seed


def prepare(params):
    """Write the training YAML and convert the seed, once, before the ranks start."""
    import_deimv2()
    build_config(params)
    seed = params.get("seed_model") or ""
    if seed.endswith(".safetensors"):
        # Hugging Face releases hold the bare model weights.
        import torch
        from safetensors.torch import load_file
        torch.save({"model": load_file(seed)}, seed_path(params))


def patch_reduce_dict():
    """Keep the logged-loss all_reduce the same size on every rank.

    A batch with no boxes has no denoising losses, and upstream's all_reduce of
    differently sized loss dicts hangs until the NCCL watchdog ends the run."""
    from viame.deimv2.misc import dist_utils
    upstream = dist_utils.reduce_dict

    def reduce_dict(data, avg=True):
        shared = {k: v for k, v in data.items() if "_dn_" not in k}
        return {**data, **upstream(shared, avg)}

    dist_utils.reduce_dict = reduce_dict


def train(params):
    import_deimv2()
    from viame.deimv2.core import YAMLConfig
    from viame.deimv2.misc import dist_utils
    from viame.deimv2.solver import TASKS

    dist_utils.setup_distributed(0, "builtin", seed=int(params["seed"]))
    patch_reduce_dict()

    update = {"seed": int(params["seed"]), "use_amp": bool(params["amp"]),
              "output_dir": params["output_dir"]}
    if params.get("device"):
        update["device"] = params["device"]

    last = os.path.join(params["output_dir"], "last.pth")
    if params.get("resume") and os.path.isfile(last):
        update["resume"] = last
        log(f"Resuming from {last}")
    elif seed_path(params):
        update["tuning"] = seed_path(params)

    cfg = YAMLConfig(os.path.join(params["output_dir"], "train_config.yml"), **update)
    if "HGNetv2" in cfg.yaml_cfg and (update.get("resume") or update.get("tuning")):
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.fit()
    dist_utils.cleanup()


def best_checkpoint(output_dir):
    """(path, weights) of the best readable checkpoint, or (None, None)."""
    import torch
    for name in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
        path = os.path.join(output_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            # A run stopped while it was writing this file leaves it truncated.
            log(f"Skipping unreadable {name}: {exc}")
            continue
        return path, state["ema"]["module"] if "ema" in state else state["model"]
    return None, None


def export(params):
    """Export the best checkpoint as an ONNX package for the onnx detector."""
    import torch
    import torch.nn as nn

    import_deimv2()
    from viame.deimv2.core import YAMLConfig

    output_dir = params["output_dir"]
    checkpoint, weights = best_checkpoint(output_dir)
    if checkpoint is None:
        raise RuntimeError(
            f"No DEIMv2 checkpoint in {output_dir}: training stopped before "
            f"its first validation pass.")
    log(f"Exporting {checkpoint}")

    config_path = os.path.join(output_dir, "train_config.yml")
    cfg = YAMLConfig(config_path)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    cfg.model.load_state_dict(weights)

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    size = int(params["resolution"])
    model = Deploy().eval()
    images = torch.rand(1, 3, size, size)
    sizes = torch.tensor([[size, size]])
    with torch.no_grad():
        model(images, sizes)

    package = os.path.join(output_dir, "package")
    os.makedirs(package, exist_ok=True)
    stem = f"deimv2_h{size}_w{size}"
    onnx_path = os.path.join(package, stem + ".onnx")
    torch.onnx.export(
        model, (images, sizes), onnx_path,
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"}},
        opset_version=int(params["onnx_opset"]),
        do_constant_folding=True, dynamo=False)

    # Sidecar read by viame.object_detectors.onnx.onnx_predictor: how to feed and decode the graph.
    mean, std = variant_normalization(
        load_merged_yaml(variant_config_path(params["variant"])))
    spec = {
        "modelId": f"deimv2_{params['variant']}_{size}x{size}",
        "input": {"shape_hw": [size, size], "channels": 3,
                  "dtype": "float32", "layout": "NCHW"},
        "preprocess": {
            "scale": 1.0 / 255.0,
            "normalize_mean": mean or [0.0, 0.0, 0.0],
            "normalize_std": std or [1.0, 1.0, 1.0],
            "channel_order": "rgb",
            "interpolation": "area",
        },
        "postprocess": {
            "decoder": "detr",
            "score_thresh": float(params["score_thresh"]),
            "nms_iou_thresh": float(params["nms_thresh"]),
            "topk": int(cfg.yaml_cfg["PostProcessor"]["num_top_queries"]),
        },
        "meta": {"variant": f"deimv2_{params['variant']}",
                 "category_names": list(params["class_names"]),
                 "opset": int(params["onnx_opset"])},
    }
    with open(os.path.join(package, stem + ".modelspec.json"), "w") as f:
        json.dump(spec, f, indent=2)
    with open(os.path.join(package, "labels.json"), "w") as f:
        json.dump(list(params["class_names"]), f)

    # The exported weights alone, as a seed for further training: a third of
    # the size of the training checkpoint, which also holds the optimizer.
    weights_path = os.path.join(output_dir, "trained_weights.pth")
    torch.save({"model": weights}, weights_path)

    with open(os.path.join(output_dir, "result.json"), "w") as f:
        json.dump({"checkpoint": checkpoint, "weights": weights_path,
                   "package": package, "onnx": onnx_path}, f, indent=2)
    log(f"Wrote {onnx_path}")


def main():
    commands = {"prepare": prepare, "train": train, "export": export}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        raise SystemExit("usage: deimv2_launcher.py prepare|train|export <params.json>")
    with open(sys.argv[2]) as f:
        params = json.load(f)
    commands[sys.argv[1]](params)


if __name__ == "__main__":
    # Plugin folders beside this file (torchvision/, ...) would shadow the
    # installed packages of the same name while it is the script directory.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != _here]
    main()
