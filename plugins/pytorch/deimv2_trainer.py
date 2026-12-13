# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

import json
import os
import shutil
import signal
import subprocess
import sys

from kwiver.vital.algo import TrainDetector

import scriptconfig as scfg
import ubelt as ub

from viame.pytorch.utilities import (
    download_rfdetr_seed,
    report_cuda_errors,
    vital_config_update,
    parse_bool,
    register_vital_algorithm,
    TrainingInterruptHandler,
    find_python_interpreter,
    training_stop_file,
    parse_timeout_seconds,
)

VARIANTS = ('atto', 'femto', 'pico', 'n', 's', 'm', 'l', 'x')


def resolve_deimv2_seed(seed_model, seed_model_url_fallback):
    """The weights a run starts from: ``seed_model`` when it exists, or a copy
    fetched from ``seed_model_url_fallback`` when that is a URL. A set but
    missing ``seed_model`` without a URL is an error; empty stays empty."""
    seed = str(seed_model or '').strip()
    if not seed or os.path.isfile(seed):
        return seed
    fallback = str(seed_model_url_fallback or '').strip()
    if not fallback.lower().startswith(('http://', 'https://')):
        raise RuntimeError(
            f"seed_model = {seed} does not exist. Install the DEIMv2 add-on, "
            f"or set seed_model_url_fallback to a URL to fetch it from.")
    return download_rfdetr_seed(
        fallback, seed, tag="DEIMv2Trainer",
        cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "viame", "deimv2"))


class DEIMv2TrainerConfig(scfg.DataConfig):
    """
    The configuration for :class:`DEIMv2Trainer`.
    """
    identifier = "viame-deimv2-detector"
    train_directory = "deep_training"
    seed_model = scfg.Value('', help=(
        'Local DEIMv2 weights to fine-tune from: an upstream or VIAME-trained '
        'checkpoint (.pth) or a Hugging Face release (.safetensors) of the '
        'same variant. Class-head weights that do not fit are re-initialised. '
        'Empty trains from random weights.'))
    seed_model_url_fallback = scfg.Value('', help=(
        'What to do when seed_model is set but the file is missing: empty or '
        'false fails, and a URL fetches the file from there, beside seed_model '
        'when that folder is writable and otherwise in ~/.cache/viame/deimv2. '
        'The training configs point seed_model at the DEIMv2 add-on\'s copy of '
        'the COCO weights and set this to their Hugging Face release, so an '
        'install without the add-on downloads them.'))
    resume = scfg.Value(False, help=(
        'Continue from last.pth in the training directory when it exists.'))

    # Model
    variant = scfg.Value('x', help=(
        'DEIMv2 model size: s, m, l or x (DINOv3 backbones) or atto, femto, '
        'pico, n (HGNetv2 backbones).'))
    resolution = scfg.Value(640, help=(
        'Square network input side in pixels; frames are resized to it '
        'without keeping their aspect. Must divide by 32.'))
    gpu_count = scfg.Value(-1, help=(
        'GPUs to train on, one process each. -1 uses every visible GPU.'))

    # Schedule
    max_epochs = scfg.Value(20, help=(
        'Epochs trained with augmentation. The first half (after '
        'aug_start_epoch) uses mosaic and mixup at a flat learning rate, the '
        'second half decays it.'))
    no_aug_epochs = scfg.Value(8, help=(
        'Further epochs without augmentation or multi-scale, at the minimum '
        'learning rate, restarted from the best checkpoint so far.'))
    aug_start_epoch = scfg.Value(4, help=(
        'Epoch at which mosaic, mixup and copy-blend switch on.'))

    # Early stopping
    early_stopping = scfg.Value(False, help=(
        'Shorten a run whose validation mAP has stopped improving. An '
        'augmented-stage plateau skips ahead to the no-augmentation stage, '
        'which restarts from the best checkpoint as the full schedule does; '
        'a plateau there ends the run. The best checkpoint is exported.'))
    early_stopping_aug_patience = scfg.Value(4, help=(
        'Augmented epochs without a gain, counted from aug_start_epoch, '
        'before skipping to the no-augmentation stage. 0 never skips.'))
    early_stopping_no_aug_patience = scfg.Value(2, help=(
        'No-augmentation epochs without a gain before the run ends. 0 runs '
        'the stage out.'))
    early_stopping_min_delta = scfg.Value(0.001, help=(
        'Smallest gain in validation mAP (0 to 1) that counts as an improvement'))
    batch_size = scfg.Value(16, help=(
        'Total frames per step over all GPUs; must divide by gpu_count.'))
    val_batch_size = scfg.Value(16, help='Total validation frames per step')
    learning_rate = scfg.Value('', help=(
        'Learning rate of everything but the backbone. Empty keeps the '
        'variant\'s own (5e-4 for the DINOv3 sizes at batch 32).'))
    backbone_learning_rate = scfg.Value('', help=(
        'Learning rate of the backbone. Empty keeps the variant\'s own '
        '(1e-5 for x at batch 32).'))
    weight_decay = scfg.Value('', help='Empty keeps the variant\'s own')
    warmup_iters = scfg.Value(2000, help=(
        'Warmup steps; capped at one epoch of the training set.'))
    amp = scfg.Value(True, help='Mixed-precision training')

    # Augmentation
    mosaic_prob = scfg.Value(0.5, help='Mosaic probability while it is on')
    mixup_prob = scfg.Value(0.5, help='Mixup probability while it is on')
    copyblend_prob = scfg.Value(0.5, help='Copy-blend probability while it is on')
    multiscale_repeat = scfg.Value(3, help=(
        'Weight of the base size among the random training scales (0.75x to '
        '1.25x of resolution). 0 trains at resolution only.'))

    # Output
    score_thresh = scfg.Value(0.3, help='Default score threshold of the exported model')
    nms_thresh = scfg.Value(0.5, help='Default NMS IoU of the exported model')
    onnx_opset = scfg.Value(17, help='ONNX opset of the exported model')

    num_workers = scfg.Value(4, help='DataLoader worker processes per GPU')
    print_interval = scfg.Value(100, help='Iterations between progress lines')
    checkpoint_interval = scfg.Value(5, help='Epochs between numbered checkpoints')
    random_seed = scfg.Value(0, help='Seed of the sampling and augmentation RNGs')

    # Timeout
    timeout = scfg.Value('1209600', help=(
        'Max training time in seconds (default=1209600, two weeks). When it '
        'passes, training is stopped and the best checkpoint so far is exported.'))

    categories = []

    def __post_init__(self):
        super().__post_init__()


class DEIMv2Trainer(TrainDetector):
    """
    Implementation of TrainDetector for DEIMv2 detectors.

    Trains with the upstream solver in a child process and exports the result
    as an ONNX package, which the onnx detector runs.
    """
    def __init__(self):
        TrainDetector.__init__(self)
        self._config = DEIMv2TrainerConfig()
        self._class_names = []
        self._train_image_files = []
        self._train_detections = []
        self._test_image_files = []
        self._test_detections = []

    def get_configuration(self):
        print('[DEIMv2Trainer] get_configuration')
        cfg = super(TrainDetector, self).get_configuration()
        for key, value in self._config.items():
            cfg.set_value(key, str(value))
        return cfg

    @report_cuda_errors("DEIMv2Trainer initialization")
    def set_configuration(self, cfg_in):
        print('[DEIMv2Trainer] set_configuration')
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
        print("[DEIMv2Trainer] Adding training data from disk")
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

    def _write_coco(self, image_files, detection_sets, path, unreadable):
        """Write one COCO file with absolute image paths; returns (frames, boxes)."""
        from PIL import Image

        cat_name_to_id = {name: idx for idx, name in enumerate(self._class_names)}
        images, annotations = [], []
        for img_idx in range(min(len(image_files), len(detection_sets))):
            img_path = os.path.abspath(str(image_files[img_idx]))
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception as exc:
                unreadable.append((img_path, f"{type(exc).__name__}: {exc}"))
                continue

            image_id = len(images) + 1
            # The loader joins this onto its image folder, which is "/".
            images.append({"id": image_id, "file_name": img_path.lstrip(os.sep),
                           "width": width, "height": height})
            for det in (detection_sets[img_idx] or []):
                bbox = det.bounding_box
                x1, y1 = max(0.0, bbox.min_x()), max(0.0, bbox.min_y())
                x2, y2 = min(width, bbox.max_x()), min(height, bbox.max_y())
                if x2 - x1 <= 0 or y2 - y1 <= 0 or det.type is None:
                    continue
                class_name = det.type.get_most_likely_class()
                if class_name not in cat_name_to_id:
                    continue
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": cat_name_to_id[class_name],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})

        categories = [{"id": idx, "name": name}
                      for idx, name in enumerate(self._class_names)]
        with open(path, "w") as f:
            json.dump({"images": images, "annotations": annotations,
                       "categories": categories}, f)
        return len(images), len(annotations)

    def _prepare_dataset(self):
        unreadable = []
        train_json = os.path.join(self._train_directory, "deimv2_train.json")
        val_json = os.path.join(self._train_directory, "deimv2_val.json")
        n_train, n_train_boxes = self._write_coco(
            self._train_image_files, self._train_detections, train_json, unreadable)
        n_val, n_val_boxes = self._write_coco(
            self._test_image_files, self._test_detections, val_json, unreadable)
        print(f"[DEIMv2Trainer] Train: {n_train} frames, {n_train_boxes} boxes")
        print(f"[DEIMv2Trainer] Valid: {n_val} frames, {n_val_boxes} boxes")
        if n_train == 0 or n_train_boxes == 0:
            raise RuntimeError("No training frame with a usable box was provided.")
        if n_val == 0 or n_val_boxes == 0:
            raise RuntimeError(
                "DEIMv2 picks its checkpoint on validation data and none with "
                "a usable box was provided.")

        if unreadable:
            report = ub.Path(self._train_directory) / "unreadable_images.txt"
            with open(report, "w") as f:
                for path, reason in unreadable:
                    f.write(f"{path}\t{reason}\n")
            print(f"[DEIMv2Trainer] WARNING: excluded {len(unreadable)} unreadable "
                  f"image(s) from training; full list in {report}")
        return train_json, val_json, n_train

    def _resolve_gpu_count(self):
        import torch
        visible = max(torch.cuda.device_count(), 1)
        requested = int(self._gpu_count)
        return visible if requested < 0 else max(min(requested, visible), 1)

    def _launch_params(self, train_json, val_json, n_train, output_dir, n_gpus):
        variant = str(self._variant).strip().lower()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown DEIMv2 variant: {self._variant}. "
                             f"Expected one of: {', '.join(VARIANTS)}")

        resolution = int(float(self._resolution))
        if resolution <= 0 or resolution % 32:
            raise ValueError(f"resolution must be a multiple of 32, not {resolution}")

        seed_model = resolve_deimv2_seed(self._seed_model, self._seed_model_url_fallback)
        if not seed_model:
            print("[DEIMv2Trainer] WARNING: no seed_model, training from random weights")

        batch_size = int(self._batch_size)
        val_batch_size = int(self._val_batch_size)
        for label, value in (("batch_size", batch_size),
                             ("val_batch_size", val_batch_size)):
            if value % n_gpus:
                raise ValueError(
                    f"{label} = {value} does not divide by the {n_gpus} GPUs in use")

        iters_per_epoch = max(n_train // batch_size, 1)
        warmup_iters = min(int(self._warmup_iters), iters_per_epoch)

        return {
            "train_json": os.path.abspath(train_json),
            "val_json": os.path.abspath(val_json),
            "output_dir": os.path.abspath(str(output_dir)),
            "class_names": list(self._class_names),
            "variant": variant,
            "resolution": resolution,
            "seed_model": os.path.abspath(seed_model) if seed_model else "",
            "resume": parse_bool(self._resume),
            "device": "",
            "max_epochs": int(self._max_epochs),
            "no_aug_epochs": int(self._no_aug_epochs),
            "aug_start_epoch": int(self._aug_start_epoch),
            "early_stopping": parse_bool(self._early_stopping),
            "early_stopping_aug_patience": int(self._early_stopping_aug_patience),
            "early_stopping_no_aug_patience": int(self._early_stopping_no_aug_patience),
            "early_stopping_min_delta": float(self._early_stopping_min_delta),
            "batch_size": batch_size,
            "val_batch_size": val_batch_size,
            "learning_rate": str(self._learning_rate).strip(),
            "backbone_learning_rate": str(self._backbone_learning_rate).strip(),
            "weight_decay": str(self._weight_decay).strip(),
            "warmup_iters": warmup_iters,
            "amp": parse_bool(self._amp),
            "mosaic_prob": float(self._mosaic_prob),
            "mixup_prob": float(self._mixup_prob),
            "copyblend_prob": float(self._copyblend_prob),
            "multiscale_repeat": int(self._multiscale_repeat),
            "score_thresh": float(self._score_thresh),
            "nms_thresh": float(self._nms_thresh),
            "onnx_opset": int(self._onnx_opset),
            "num_workers": int(self._num_workers),
            "print_interval": max(1, int(self._print_interval)),
            "checkpoint_interval": max(1, int(self._checkpoint_interval)),
            "seed": int(self._random_seed),
        }

    def _child_env(self):
        """Environment handing the child the import paths of this process."""
        env = dict(os.environ)
        # Vendored trees must not be propagated (see rf_detr_trainer.py).
        extra_paths = [p for p in sys.path
                       if "_vendor" not in p.replace("\\", "/").split("/")]
        for mod_name in ("torch", "torchvision", "deimv2", "viame"):
            try:
                mod = __import__(mod_name)
                extra_paths.append(
                    os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__))))
            except Exception:
                pass
        if env.get("PYTHONPATH"):
            extra_paths.append(env["PYTHONPATH"])
        ordered = []
        for p in extra_paths:
            if p and p not in ordered:
                ordered.append(p)
        env["PYTHONPATH"] = os.pathsep.join(ordered)
        return env

    @report_cuda_errors("DEIMv2Trainer training")
    def update_model(self):
        train_json, val_json, n_train = self._prepare_dataset()

        output_dir = ub.Path(self._train_directory) / "deimv2_output"
        output_dir.ensuredir()
        # A stale result would be packaged if this run died before writing its own.
        (output_dir / "result.json").delete()

        n_gpus = self._resolve_gpu_count()
        params = self._launch_params(train_json, val_json, n_train, output_dir, n_gpus)
        params_path = os.path.join(self._train_directory, "deimv2_params.json")
        with open(params_path, 'w') as f:
            json.dump(params, f, indent=2)

        python = find_python_interpreter()
        if not python:
            raise RuntimeError(
                "DEIMv2 training needs a standalone Python interpreter to "
                "launch its training processes, and none was found beside "
                "this install or on PATH.")
        impl = os.path.join(os.path.dirname(__file__), "deimv2_launcher.py")
        env = self._child_env()

        subprocess.run([python, impl, "prepare", params_path], env=env, check=True)

        command = [python, impl, "train", params_path]
        if n_gpus > 1:
            # One process per GPU, as upstream trains under torchrun.
            command = [python, "-m", "torch.distributed.run",
                       f"--nproc_per_node={n_gpus}", impl, "train", params_path]
        print(f"[DEIMv2Trainer] Launching training on {n_gpus} GPU(s): "
              f"{' '.join(command)}", flush=True)
        proc = subprocess.Popen(command, env=env)

        # Upstream's loop has no stop hook, so a stop request, a stop file or
        # the timeout ends the processes; the export below then packages the
        # best checkpoint they had written.
        def stop_child():
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)

        timeout_seconds = parse_timeout_seconds(self._timeout)
        stop_file = training_stop_file(self._train_directory)
        timed_out = False
        with TrainingInterruptHandler("DEIMv2Trainer", on_interrupt=stop_child,
                                      stop_file=stop_file) as handler:
            try:
                returncode = proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                print(f"[DEIMv2Trainer] Timeout reached ({timeout_seconds:.0f}s); "
                      f"stopping", flush=True)
                timed_out = True
                stop_child()
            if handler.interrupted or timed_out:
                try:
                    returncode = proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    returncode = proc.wait()

        if returncode != 0 and not (handler.interrupted or timed_out):
            raise RuntimeError(
                f"DEIMv2 training exited with code {returncode}. The trainer "
                f"output above carries the reason; no model was written.")

        subprocess.run([python, impl, "export", params_path], env=env, check=True)

        output = self._get_output_map(output_dir)
        print("\n[DEIMv2Trainer] Model training complete!")
        return output

    def _get_output_map(self, output_dir):
        """
        Build and return output map containing template replacements and
        file copies. The C++ process_trainer_output handles copying files
        to the output directory and generating the pipeline from a template.
        """
        output_dir = ub.Path(output_dir)
        result_path = output_dir / "result.json"
        if not result_path.exists():
            raise RuntimeError(
                "DEIMv2 training produced no exported model in {}. The trainer "
                "output above carries the reason; no model was written.".format(
                    output_dir))
        with open(result_path) as f:
            result = json.load(f)

        archive = shutil.make_archive(
            str(output_dir / "trained_detector"), "zip",
            root_dir=str(output_dir), base_dir="package")

        algo = "onnx"
        output_model_name = "trained_detector.zip"
        output_weights_name = "trained_detector.pth"

        output = {}
        output["type"] = algo

        # Config keys of the onnx detector; the package carries its own input
        # size, normalisation, classes and default thresholds.
        output[algo + ":model"] = output_model_name
        output[algo + ":device"] = "cuda"

        # File copy entries (key=destination filename, value=source path). The
        # weights are not used by the detector; they seed further training.
        output[output_model_name] = str(archive)
        output[output_weights_name] = str(result["weights"])

        print(f"\nModel found at: {archive}")
        print(f"\nThe {self._train_directory} directory can now be deleted, "
              "unless you want to review training metrics first.")

        return output


def __vital_algorithm_register__():
    register_vital_algorithm(
        DEIMv2Trainer, "deimv2", "PyTorch DEIMv2 detection training routine"
    )
