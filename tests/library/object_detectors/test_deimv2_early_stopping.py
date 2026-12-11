# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Early stopping in DetSolver.fit on VIAME's DEIMv2 fork (viame/main).

The solver is loaded from the submodule's source under stub parent modules,
so the real fit() loop runs against a scripted validation mAP without
DEIMv2's dependencies, a model or a dataset.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

SOLVER = (Path(__file__).resolve().parents[3] / 'packages' / 'pytorch-libs' /
          'deimv2' / 'engine' / 'solver' / 'det_solver.py')

if not SOLVER.is_file():
    pytest.skip('the deimv2 submodule is not checked out', allow_module_level=True)

STOP_EPOCH = 20     # augmented epochs
TOTAL_EPOCHS = 28   # plus 8 without augmentation
AUG_START = 4


def _load_solver_module():
    """Import det_solver.py with its relative imports satisfied by stubs."""
    root = 'viame_deimv2_stub'
    modules = {
        root: types.ModuleType(root),
        root + '.misc': types.ModuleType(root + '.misc'),
        root + '.solver': types.ModuleType(root + '.solver'),
        root + '.solver._solver': types.ModuleType(root + '.solver._solver'),
        root + '.solver.det_engine': types.ModuleType(root + '.solver.det_engine'),
        root + '.optim': types.ModuleType(root + '.optim'),
        root + '.optim.lr_scheduler': types.ModuleType(root + '.optim.lr_scheduler'),
    }
    for name, module in modules.items():
        module.__path__ = []
    misc = modules[root + '.misc']
    misc.dist_utils = types.SimpleNamespace(
        is_dist_available_and_initialized=lambda: False,
        is_main_process=lambda: True,
        save_on_master=lambda state, path: Path(path).write_text('checkpoint'))
    misc.stats = lambda cfg: (0, '')
    modules[root + '.solver._solver'].BaseSolver = object
    modules[root + '.solver.det_engine'].train_one_epoch = None
    modules[root + '.solver.det_engine'].evaluate = None
    modules[root + '.optim.lr_scheduler'].FlatCosineLRScheduler = None
    sys.modules.update(modules)

    spec = importlib.util.spec_from_file_location(
        root + '.solver.det_solver', SOLVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def det_solver():
    return _load_solver_module()


class _FakeModel:
    def named_parameters(self):
        return []

    def parameters(self):
        return []


def _run(det_solver, tmp_path, scores, early_stopping):
    """Run fit() with the mAP of epoch e given by scores(e).

    Returns (epochs trained, reloads of best_stg1.pth).
    """
    trained, reloads = [], []

    def train_one_epoch(*args, **kwargs):
        trained.append(args[7])  # train_one_epoch(..., device, epoch, ...)
        return {}

    def evaluate(*args, **kwargs):
        return {'coco_eval_bbox': [scores(trained[-1])]}, None

    det_solver.train_one_epoch = train_one_epoch
    det_solver.evaluate = evaluate

    solver = det_solver.DetSolver.__new__(det_solver.DetSolver)
    solver.cfg = types.SimpleNamespace(
        lrsheduler=None, epoches=TOTAL_EPOCHS, clip_max_norm=0.1,
        print_freq=100, checkpoint_freq=5,
        yaml_cfg={'early_stopping': early_stopping} if early_stopping else {})
    solver.train = lambda: None
    solver.model = _FakeModel()
    solver.criterion = solver.postprocessor = solver.evaluator = None
    solver.optimizer = solver.scaler = solver.writer = None
    solver.lr_scheduler = types.SimpleNamespace(step=lambda: None)
    solver.lr_warmup_scheduler = None
    solver.device = 'cpu'
    solver.ema = types.SimpleNamespace(module=None, decay=0.9999)
    solver.last_epoch = -1
    solver.output_dir = tmp_path
    solver.val_dataloader = None
    solver.train_dataloader = types.SimpleNamespace(
        set_epoch=lambda epoch: None,
        collate_fn=types.SimpleNamespace(stop_epoch=STOP_EPOCH,
                                         ema_restart_decay=0.9999))
    solver.state_dict = lambda: {}
    solver.load_resume_state = lambda path: reloads.append(Path(path).name)
    solver.fit()
    return trained, reloads


ENABLED = {'enabled': True, 'aug_patience': 4, 'no_aug_patience': 2,
           'min_delta': 0.001, 'ignore_before': AUG_START}


def test_disabled_runs_the_whole_schedule(det_solver, tmp_path):
    trained, _ = _run(det_solver, tmp_path, lambda e: 0.5, None)
    assert trained == list(range(TOTAL_EPOCHS))


def test_steady_gains_run_the_whole_schedule(det_solver, tmp_path):
    trained, _ = _run(det_solver, tmp_path, lambda e: 0.01 * e, ENABLED)
    assert trained == list(range(TOTAL_EPOCHS))


def test_augmented_plateau_skips_to_the_no_augmentation_stage(det_solver, tmp_path):
    # Gains until epoch 8, flat after: epochs 9-12 are the four without a
    # gain, so epoch 13 is replaced by the switch at STOP_EPOCH.
    def scores(epoch):
        return 0.01 * min(epoch, 8) if epoch < STOP_EPOCH else 0.2 + 0.01 * epoch

    trained, reloads = _run(det_solver, tmp_path, scores, ENABLED)
    assert trained == list(range(13)) + list(range(STOP_EPOCH, TOTAL_EPOCHS))
    # Upstream's own switch restarted from the best augmented checkpoint.
    assert reloads[0] == 'best_stg1.pth'


def test_dip_before_augmentation_starts_is_not_counted(det_solver, tmp_path):
    # Flat for the plain-augmentation epochs, then improving: nothing skips.
    def scores(epoch):
        return 0.1 if epoch < AUG_START else 0.1 + 0.01 * epoch

    trained, _ = _run(det_solver, tmp_path, scores, ENABLED)
    assert trained == list(range(TOTAL_EPOCHS))


def test_no_augmentation_plateau_ends_the_run(det_solver, tmp_path):
    # Improving throughout augmentation, flat once it is off: the first
    # no-augmentation epoch sets the bar and two more without a gain end it.
    def scores(epoch):
        return 0.01 * epoch if epoch < STOP_EPOCH else 0.5

    trained, _ = _run(det_solver, tmp_path, scores, ENABLED)
    assert trained == list(range(STOP_EPOCH + 3))


def test_gains_below_min_delta_count_as_a_plateau(det_solver, tmp_path):
    def scores(epoch):
        return 0.1 + 0.0001 * epoch if epoch < STOP_EPOCH else 0.5

    trained, _ = _run(det_solver, tmp_path, scores, ENABLED)
    # Epoch 4 sets the bar; 5-8 gain less than min_delta; skip after 8.
    assert trained[:10] == list(range(9)) + [STOP_EPOCH]


def test_zero_patience_disables_each_stage(det_solver, tmp_path):
    options = dict(ENABLED, aug_patience=0, no_aug_patience=0)
    trained, _ = _run(det_solver, tmp_path, lambda e: 0.5, options)
    assert trained == list(range(TOTAL_EPOCHS))
