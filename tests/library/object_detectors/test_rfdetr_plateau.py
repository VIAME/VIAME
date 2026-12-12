# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""The RF-DETR trainer's plateau learning-rate schedule.

The trainer's settings are checked for the ReduceLROnPlateau they ask
rfdetr for, and the callbacks the trainer adds are run in a small
PyTorch-Lightning fit against a scripted validation mAP, without rfdetr, a
model or a dataset.
"""
import ast
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pl = pytest.importorskip('pytorch_lightning')

ROOT = Path(__file__).resolve().parents[3] / 'library' / 'object_detectors'
METRIC = 'val/mAP_50_95'


def load_functions(path, names, cls=None, namespace=None):
    """Load functions (or methods of cls) from a source file on their own."""
    tree = ast.parse(path.read_text())
    if cls is not None:
        tree = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.ClassDef) and node.name == cls)
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(namespace or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return {name: namespace[name] for name in names}


callbacks = load_functions(ROOT / 'base.py',
                           ['rfdetr_plateau_callback', 'rfdetr_resume_lr_callback'])


def parse_bool(value):
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def trainer_settings(**overrides):
    """An object with the trainer's schedule methods and its settings."""
    methods = load_functions(ROOT / 'rf_detr' / 'rf_detr_trainer.py',
                             ['_uses_plateau', '_selection_metric', '_lr_schedule_kwargs'],
                             cls='RFDETRTrainer', namespace={'parse_bool': parse_bool})
    settings = dict(lr_scheduler='plateau', lr_drop=100, lr_plateau_patience=2,
                    lr_plateau_cooldown=2, lr_plateau_factor=0.1,
                    early_stopping_min_delta=0.001, warmup_epochs=0.0,
                    segmentation=False, keypoints=False, min_class_support=0)
    settings.update(overrides)
    attrs = {'_' + key: value for key, value in settings.items()}
    return type('Trainer', (), {**methods, **attrs})()


def test_plateau_settings_become_a_reduce_on_plateau():
    kwargs = trainer_settings()._lr_schedule_kwargs()
    assert kwargs['lr_scheduler'] == 'torch.optim.lr_scheduler.ReduceLROnPlateau'
    assert kwargs['lr_scheduler_monitor'] == METRIC
    assert kwargs['lr_scheduler_interval'] == 'epoch'
    # rfdetr's warmup cannot precede a plateau; the callback runs it.
    assert kwargs['warmup_epochs'] == 0.0
    # lr_plateau_patience counts the evaluation that triggers the cut; torch does not.
    assert kwargs['lr_scheduler_kwargs'] == {
        'mode': 'max', 'factor': 0.1, 'patience': 1, 'cooldown': 2,
        'threshold': 0.001, 'threshold_mode': 'abs'}


def test_plateau_follows_the_metric_best_checkpoint_selection_uses():
    assert trainer_settings(segmentation=True)._selection_metric() == 'val/segm_mAP_50_95'
    assert trainer_settings(min_class_support=5)._selection_metric() == METRIC + '_gated'
    assert trainer_settings(keypoints=True)._selection_metric() == 'val/keypoint_map_50_95'


def test_other_schedules_are_passed_through():
    kwargs = trainer_settings(lr_scheduler='Cosine', warmup_epochs=0.25)._lr_schedule_kwargs()
    assert kwargs == {'lr_scheduler': 'cosine', 'lr_scheduler_kwargs': {'lr_drop': 100},
                      'warmup_epochs': 0.25}
    with pytest.raises(ValueError):
        trainer_settings(lr_plateau_patience=0)._lr_schedule_kwargs()


class Module(pl.LightningModule):
    """Reports the next scripted score as its validation metric."""

    def __init__(self, scores, settings):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.scores = iter(scores)
        self.settings = settings
        self.seen = []
        self.train_lrs = []

    def training_step(self, batch, index):
        self.train_lrs.append(self.optimizers().param_groups[0]['lr'])
        return self.layer(batch[0]).pow(2).mean()

    def validation_step(self, batch, index):
        pass

    def on_validation_epoch_end(self):
        lr = self.optimizers().param_groups[0]['lr']
        self.seen.append((self.current_epoch, lr))
        self.log(METRIC, next(self.scores))

    def configure_optimizers(self):
        kwargs = self.settings._lr_schedule_kwargs()
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, **kwargs['lr_scheduler_kwargs'])
        return {'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch',
                                 'monitor': kwargs['lr_scheduler_monitor']}}


def fit(module, epochs, every, extra, tmp_path, ckpt_path=None):
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(16, 2)), batch_size=4)
    trainer = pl.Trainer(
        max_epochs=epochs, check_val_every_n_epoch=every, callbacks=extra,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, accelerator='cpu',
        default_root_dir=tmp_path)
    trainer.fit(module, loader, loader, ckpt_path=ckpt_path)
    return trainer


def test_cuts_follow_validations_when_they_are_not_every_epoch(tmp_path):
    settings = trainer_settings(lr_plateau_cooldown=0)
    # A gain at the second validation, then none.
    module = Module([0.1, 0.2] + [0.2] * 5, settings)
    fit(module, 14, 2, [callbacks['rfdetr_plateau_callback']()], tmp_path)
    # Validations at epochs 1, 3, ...: the cut follows the second without a
    # gain (epoch 7), and the next follows two more (epoch 11).
    assert module.seen == [(1, 1e-3), (3, 1e-3), (5, 1e-3), (7, 1e-3),
                           (9, pytest.approx(1e-4)), (11, pytest.approx(1e-4)),
                           (13, pytest.approx(1e-5))]


def test_resume_restarts_the_plateau_at_the_new_settings(tmp_path):
    module = Module([0.3] * 4, trainer_settings(lr_plateau_cooldown=0))
    trainer = fit(module, 4, 1, [callbacks['rfdetr_plateau_callback']()], tmp_path)
    assert module.optimizers().param_groups[0]['lr'] == pytest.approx(1e-4)
    checkpoint = tmp_path / 'last.ckpt'
    trainer.save_checkpoint(checkpoint)

    module = Module([0.3] * 8, trainer_settings(lr_plateau_patience=4))
    trainer = fit(module, 7, 1, [callbacks['rfdetr_resume_lr_callback'](),
                                 callbacks['rfdetr_plateau_callback']()],
                  tmp_path, ckpt_path=str(checkpoint))
    scheduler = trainer.lr_scheduler_configs[0].scheduler
    # Back at the config's rate, with its patience, and three evaluations
    # without a gain are not yet enough for a cut.
    assert scheduler.patience == 3
    assert [lr for epoch, lr in module.seen if epoch >= 4] == [1e-3] * 3


def test_warmup_ramps_in_before_the_first_validation(tmp_path):
    settings = trainer_settings(lr_plateau_patience=1, lr_plateau_cooldown=0)
    module = Module([0.3] * 4, settings)
    # Four batches an epoch; asking for two epochs of warmup with validation
    # every epoch ramps over the first epoch only.
    fit(module, 3, 1, [callbacks['rfdetr_plateau_callback'](2.0)], tmp_path)
    assert module.train_lrs[:4] == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3])
    # The cut after the second validation without a gain is kept, not
    # overwritten by the ramp.
    assert module.train_lrs[4:8] == pytest.approx([1e-3] * 4)
    assert module.train_lrs[8:] == pytest.approx([1e-4] * 4)
