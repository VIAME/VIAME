# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

from kwiver.vital.algo import (
    DetectedObjectSetOutput,
    TrainDetector
)

import os
import json
import shutil
import sys
import subprocess

from .kwcoco_train_detector import KWCocoTrainDetector
from .kwcoco_train_detector import KWCocoTrainDetectorConfig
from .kwcoco_train_detector import _align_kwcoco_categories

import scriptconfig as scfg
import ubelt as ub

from viame.pytorch.utilities import (
    find_python_interpreter,
    report_cuda_errors,
    resolve_device_str,
    vital_config_update,
    register_vital_algorithm,
    TrainingInterruptHandler,
    training_stop_file,
)


class LitDetTrainerConfig(KWCocoTrainDetectorConfig):
    identifier = "viame-litdet-detector"
    train_directory = "deep_training"
    seed_model = scfg.Value('', help=(
        'Lightning checkpoint from an earlier LitDet run to continue training '
        'from, e.g. litdet_output/checkpoints/last.ckpt. Training resumes at the '
        'epoch it stopped, so max_epochs must exceed that'))

    tmp_training_file = "training_truth.json"
    tmp_validation_file = "validation_truth.json"

    config_file = scfg.Value('', help='Path to the user Hydra YAML configuration file')
    device = scfg.Value('auto', help='Device to train on: auto, cpu, cuda, or cuda:N')

    # These override the Hydra config file when set, and leave its value alone
    # when left empty.
    max_epochs = scfg.Value('', help='Maximum training epochs')
    batch_size = scfg.Value('', help='Image train batch size')
    learning_rate = scfg.Value('', help='Training learning rate')
    categories = []


class LitDetTrainer(KWCocoTrainDetector):
    def __init__(self):
        TrainDetector.__init__(self)
        self._config = LitDetTrainerConfig()

    def get_configuration(self):
        print('[LitDetTrainer] get_configuration')
        cfg = super().get_configuration()
        for key, value in self._config.items():
            cfg.set_value(key, str(value))
        return cfg

    @report_cuda_errors("LitDetTrainer initialization")
    def set_configuration(self, cfg_in):
        print('[LitDetTrainer] set_configuration')
        cfg = self.get_configuration()
        vital_config_update(cfg, cfg_in)
        for key in self._config.keys():
            self._config[key] = str(cfg.get_value(key))

        for key, value in self._config.items():
            setattr(self, "_" + key, value)

        self._post_config_set()
        return True

    def _post_config_set(self):
        print('[LitDetTrainer] _post_config_set')
        assert self._config['mode'] == "detector"

        if self._train_directory is not None:
            if not os.path.exists(self._train_directory):
                os.mkdir(self._train_directory)
            self._training_file = os.path.join(self._train_directory, self._tmp_training_file)
            self._validation_file = os.path.join(self._train_directory, self._tmp_validation_file)
        else:
            self._training_file = self._tmp_training_file
            self._validation_file = self._tmp_validation_file

        from kwiver.vital.modules import load_known_modules
        load_known_modules()

        if not self._no_format:
            self._training_writer = DetectedObjectSetOutput.create("coco")
            self._validation_writer = DetectedObjectSetOutput.create("coco")

            writer_conf = self._training_writer.get_configuration()
            self._training_writer.set_configuration(writer_conf)

            writer_conf = self._validation_writer.get_configuration()
            self._validation_writer.set_configuration(writer_conf)

            self._training_writer.open(self._training_file)
            self._validation_writer.open(self._validation_file)

    def _ensure_format_writers(self):
        if not self._no_format:
            self._training_writer.complete()
            self._validation_writer.complete()

            class_list = list(self._categories)
            if not class_list:
                raise ValueError("LitDet categories must be initialized before writing kwcoco files")

            import kwcoco
            train_fpath = ub.Path(self._training_file)
            if train_fpath.exists():
                print("[LitDetTrainer] Conforming training dataset")
                train_dset = kwcoco.CocoDataset(train_fpath)
                train_dset.conform()
                _align_kwcoco_categories(train_dset, class_list)
                train_dset.dump()  # write back to the same place we read

                val_fpath = ub.Path(self._validation_file)
                if val_fpath.exists():
                    print("[LitDetTrainer] Conforming validation dataset")
                    val_dset = kwcoco.CocoDataset(val_fpath)
                    val_dset.conform()
                    _align_kwcoco_categories(val_dset, class_list)
                    val_dset.dump()  # write back to the same place we read

    def check_configuration(self, cfg):
        if not cfg.has_value("identifier") or len(cfg.get_value("identifier")) == 0:
            print("A model identifier must be specified!")
            return False
        return True

    def _prepare_litdet_data_structure(self, train_coco_path, val_coco_path, output_dir):
        output_dir = ub.Path(output_dir)

        images_train_dir = output_dir / "COCO" / "images" / "train"
        images_valid_dir = output_dir / "COCO" / "images" / "valid"
        images_test_dir = output_dir / "COCO" / "images" / "test"
        labels_train_dir = output_dir / "COCO" / "labels" / "train"
        labels_valid_dir = output_dir / "COCO" / "labels" / "valid"

        # Staged names carry an index (see below), so links left by an earlier
        # run in the same training directory would point at the wrong images.
        (output_dir / "COCO").delete()

        images_train_dir.ensuredir()
        images_valid_dir.ensuredir()
        images_test_dir.ensuredir()
        labels_train_dir.ensuredir()
        labels_valid_dir.ensuredir()

        def process_split(coco_path, images_dir, labels_dir, split_name):
            coco_path = ub.Path(coco_path)
            if not coco_path.exists():
                print(f"[LitDetTrainer] Warning: {coco_path} does not exist")
                return 0, []

            with open(coco_path, 'r') as f:
                coco_data = json.load(f)

            new_images = []
            for index, img in enumerate(coco_data.get('images', [])):
                old_path = ub.Path(img['file_name'])
                if not old_path.is_absolute():
                    old_path = coco_path.parent / old_path

                if old_path.exists():
                    # All images of a split share one folder, and separate
                    # sequences commonly reuse frame names, so the staged name
                    # is made unique rather than taken from the basename alone.
                    staged_name = f"{index:07d}_{old_path.name}"
                    new_path = images_dir / staged_name
                    try:
                        new_path.symlink_to(old_path.resolve())
                    except OSError:
                        shutil.copy2(old_path, new_path)

                    img['file_name'] = staged_name
                    new_images.append(img)

            coco_data['images'] = new_images

            categories = []
            for cat in coco_data.get('categories', []):
                if 'supercategory' not in cat:
                    cat['supercategory'] = cat.get('name', 'object')
                categories.append(cat)
            coco_data['categories'] = categories

            annotations_path = labels_dir / f"instances_{split_name}.json"
            with open(annotations_path, 'w') as f:
                json.dump(coco_data, f)

            print(f"[LitDetTrainer] Prepared {len(new_images)} images for {split_name}")
            return len(new_images), categories

        num_train, categories = process_split(train_coco_path, images_train_dir, labels_train_dir, "train")
        num_valid, _ = process_split(val_coco_path, images_valid_dir, labels_valid_dir, "valid")

        if num_valid > 0:
            val_ann_path = labels_valid_dir / "instances_valid.json"
            if val_ann_path.exists():
                with open(val_ann_path, 'r') as f:
                    val_data = json.load(f)

                for img in val_data.get('images', []):
                    src = images_valid_dir / img['file_name']
                    dst = images_test_dir / img['file_name']
                    if src.exists() and not dst.exists():
                        try:
                            dst.symlink_to(src.resolve())
                        except OSError:
                            shutil.copy2(src, dst)

        self._class_names = self._label_names(categories)
        self._split_sizes = [n for n in (num_train, num_valid) if n > 0]

        return output_dir, len(categories)

    @staticmethod
    def _label_names(categories):
        """Class names indexed by the label the model predicts.

        Category ids are normalized to 1..N before training and LitDet uses
        them as labels directly, leaving 0 for the background.
        """
        if not categories:
            return []
        names = ["background"] * (max(cat['id'] for cat in categories) + 1)
        for cat in categories:
            names[cat['id']] = cat['name']
        return names

    @staticmethod
    def _hydra_str(value):
        """Quote a string for a Hydra override, so paths with spaces, '=' or
        other characters from its override grammar are passed through intact."""
        return "'" + str(value).replace("'", "\\'") + "'"

    def _recipe_batch_size(self):
        """Batch size the Hydra config file asks for (LitDet's default is 2)."""
        try:
            import yaml
            with open(self._config_file) as f:
                return int(yaml.safe_load(f)["data"]["batch_size"])
        except Exception:
            return 2

    def _batch_size_override(self):
        """Hydra override for the batch size, capped to the smaller data split.

        LitDet drops incomplete batches in validation as well as training. A
        validation split smaller than the batch size then yields no batches,
        no validation metric and so no best model, and the run ends with
        nothing to export.
        """
        value = str(self._batch_size).strip()
        try:
            requested = int(value) if value else None
        except ValueError:
            raise ValueError(f"Invalid LitDet batch_size: '{value}'") from None

        batch_size = requested or self._recipe_batch_size()
        # Not below 2: SSDLite's batch norm layers cannot train on one sample.
        # A single validation image is then skipped and the last checkpoint
        # is exported.
        limit = max(2, min(self._split_sizes, default=batch_size))
        if batch_size > limit:
            print(f"[LitDetTrainer] Reducing batch size from {batch_size} to "
                  f"{limit} to fit the smallest data split")
            return [f"data.batch_size={limit}"]
        return [f"data.batch_size={requested}"] if requested else []

    def _setting_overrides(self):
        """Hydra overrides for the training settings given in the VIAME config."""
        overrides = self._batch_size_override()
        for key, target, cast in (
                ("max_epochs", "trainer.max_epochs", int),
                ("learning_rate", "task.optimizer.lr", float)):
            value = str(getattr(self, "_" + key)).strip()
            if not value:
                continue
            try:
                overrides.append(f"{target}={cast(value)}")
            except ValueError:
                raise ValueError(f"Invalid LitDet {key}: '{value}'") from None
        return overrides

    def _seed_overrides(self):
        """Hydra override continuing training from `seed_model`, if one is set."""
        seed = str(self._seed_model).strip()
        if not seed:
            return []
        if not os.path.isfile(seed):
            raise ValueError(f"LitDet seed_model not found: '{seed}'")

        import torch
        checkpoint = torch.load(seed, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "optimizer_states" not in checkpoint:
            raise ValueError(
                f"LitDet seed_model '{seed}' holds model weights only. LitDet can "
                "only continue from a full Lightning checkpoint, such as "
                "litdet_output/checkpoints/last.ckpt in the training directory "
                "of an earlier run.")
        return [f"ckpt_path={self._hydra_str(os.path.abspath(seed))}"]

    def _device_overrides(self):
        """Hydra overrides selecting the Lightning accelerator for `device`."""
        device = resolve_device_str(str(self._device).strip() or "auto")
        if device == "cpu":
            return ["trainer.accelerator=cpu", "trainer.devices=1"]
        if device == "cuda":
            return ["trainer.accelerator=gpu", "trainer.devices=1"]
        if device.startswith("cuda:"):
            index = int(device.split(":", 1)[1])
            return ["trainer.accelerator=gpu", f"trainer.devices=[{index}]"]
        raise ValueError(f"Unsupported LitDet training device: {device}")

    @report_cuda_errors("LitDetTrainer training")
    def update_model(self):
        self._ensure_format_writers()
        print("[LitDetTrainer] Starting LitDet training via CLI")

        dataset_dir = ub.Path(self._train_directory) / "litdet_dataset"
        dataset_dir.ensuredir()
        output_dir = ub.Path(self._train_directory) / "litdet_output"
        output_dir.ensuredir()

        data_dir, num_classes = self._prepare_litdet_data_structure(
            self._training_file,
            self._validation_file,
            dataset_dir
        )
        print(f"[LitDetTrainer] Prepared data with {num_classes} classes")

        # sys.executable names the hosting program (viame or kwiver) when
        # python is embedded, so look for a real interpreter to run LitDet's CLI.
        python = find_python_interpreter()
        if python is None:
            raise RuntimeError(
                "LitDet training needs a standalone python interpreter to run "
                "its command line, and none was found in this install or on PATH.")

        cmd = [python, "-m", "litdet.train"]

        if self._config_file and os.path.exists(self._config_file):
            hydra_custom_dir = output_dir / "custom_hydra_config"
            exp_dir = hydra_custom_dir / "experiment"
            exp_dir.ensuredir()
            shutil.copy2(self._config_file, exp_dir / "viame_custom.yaml")
            cmd.append(f"--config-dir={hydra_custom_dir}")
            cmd.append("+experiment=viame_custom")
        else:
            raise ValueError(
                f"LitDet config_file not found: '{self._config_file}'")

        quote = self._hydra_str
        viame_overrides = [
            f"paths.data_dir={quote(data_dir)}",
            f"paths.output_dir={quote(output_dir)}",
            f"paths.log_dir={quote(output_dir / 'logs')}",
            f"task.model.num_classes={num_classes + 1}",
            f"callbacks.model_checkpoint.dirpath={quote(output_dir / 'checkpoints')}",
            f"callbacks.model_best.dirpath={quote(output_dir / 'saved_models')}",
            f"callbacks.model_best.filename=best",
        ]
        cmd.extend(viame_overrides)
        cmd.extend(self._device_overrides())
        cmd.extend(self._setting_overrides())

        env = None
        seed_overrides = self._seed_overrides()
        if seed_overrides:
            cmd.extend(seed_overrides)
            # LitDet checkpoints pickle their hyperparameters (functools.partial
            # among them), which torch's default weights-only loading refuses,
            # and LitDet does not ask Lightning for a full load when resuming.
            env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")

        print(f"\n[LitDetTrainer] Executing command:\n{' '.join(cmd)}\n")

        with TrainingInterruptHandler("LitDetTrainer") as handler:
            returncode = None
            try:
                returncode = subprocess.run(cmd, env=env).returncode
            except KeyboardInterrupt:
                print("[LitDetTrainer] Training interrupted by user")

            self._interrupted = handler.interrupted

        # A run the user stopped still exports the best weights saved so far
        if returncode and not self._interrupted:
            raise RuntimeError(
                f"LitDet training failed with exit code {returncode}. The "
                "trainer output above carries the reason.")

        output = self._get_output_map(output_dir)
        print("\n[LitDetTrainer] Model training complete!")

        return output

    def _get_output_map(self, output_dir):
        output = {}
        output_model_name = "model.pth"

        output_dir = ub.Path(output_dir)
        best_path = output_dir / "saved_models" / "best.pth"

        if not best_path.is_file():
            # The best model is chosen on a validation metric. A run with no
            # validation data, or stopped before its first validation pass,
            # has none, but Lightning still writes the latest weights.
            last_path = output_dir / "checkpoints" / "last.ckpt"
            if not last_path.is_file():
                raise RuntimeError(
                    "LitDet training produced no model weights. The trainer "
                    "output above carries the reason.")
            print("[LitDetTrainer] No best model was selected, exporting the "
                  "last checkpoint instead")
            best_path = last_path

        # LitDet only records the class count, so the names are stored with the
        # exported weights for the detector to report.
        import torch
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        checkpoint["class_names"] = list(self._class_names)
        weights_path = (output_dir / "saved_models").ensuredir() / output_model_name
        torch.save(checkpoint, weights_path)
        print(f"[LitDetTrainer] Embedded {len(self._class_names) - 1} class names into model")

        algo = "litdet"
        output["type"] = algo

        # Config key matching the litdet detector's inference config
        output[algo + ":checkpoint"] = output_model_name

        # File copy entries (key=destination filename, value=source path)
        output[output_model_name] = str(weights_path)
        output['config.yaml'] = str(self._config_file)

        print(f"\n[LitDetTrainer] Model found at: {weights_path}")
        print(f"\n[LitDetTrainer] The {self._train_directory} directory can now be deleted, "
              "unless you want to review training metrics first.")

        return output


def __vital_algorithm_register__():
    register_vital_algorithm(
        LitDetTrainer, "litdet", "PyTorch LitDet detection training routine"
    )