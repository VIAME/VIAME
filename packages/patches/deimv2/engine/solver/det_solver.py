"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
VIAME: early stopping (see _EarlyStopping). Applied over upstream's file by
packages/patches/deimv2; the rest of fit() is upstream's, unchanged.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import time
import json
import datetime

import torch

from ..misc import dist_utils, stats

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate
from ..optim.lr_scheduler import FlatCosineLRScheduler


class _Epochs:
    """range(start, end) that can skip ahead, so fit()'s loop body stays upstream's."""

    def __init__(self, start, end):
        self.next_epoch, self.end = start, end

    def __iter__(self):
        while self.next_epoch < self.end:
            epoch = self.next_epoch
            self.next_epoch += 1
            yield epoch

    def jump_to(self, epoch):
        self.next_epoch = max(self.next_epoch, epoch)


class _EarlyStopping:
    """Plateau handling for both stages of DEIM's schedule.

    Configured by the training YAML's optional `early_stopping` mapping:

      enabled          off unless true
      aug_patience     augmented epochs without a gain before the run skips
                       to the no-augmentation stage; 0 never skips
      no_aug_patience  no-augmentation epochs without a gain before the run
                       ends; 0 runs the stage out
      min_delta        smallest gain in validation mAP that counts
      ignore_before    augmented epochs before this one are not counted

    Skipping is a jump of the epoch counter to stop_epoch, which is exactly
    the state the full schedule reaches there: the data pipeline and the
    iteration-based learning rate both key off the epoch, and upstream's
    switch reloads best_stg1.pth and restarts the EMA. Without a gain the
    no-augmentation stage otherwise reloads best_stg1.pth every epoch until
    the schedule ends.
    """

    def __init__(self, yaml_cfg, stop_epoch):
        options = dict(yaml_cfg.get('early_stopping') or {})
        self.enabled = bool(options.get('enabled', False))
        self.aug_patience = int(options.get('aug_patience', 0))
        self.no_aug_patience = int(options.get('no_aug_patience', 0))
        self.min_delta = float(options.get('min_delta', 0.0))
        self.ignore_before = int(options.get('ignore_before', 0))
        self.stop_epoch = stop_epoch
        self.best, self.bad = None, 0

    def _count(self, score):
        if self.best is None or score > self.best + self.min_delta:
            self.best, self.bad = score, 0
        else:
            self.bad += 1

    def update(self, epoch, test_stats, epochs, output_dir):
        """Returns True when the run should end after this epoch."""
        if not self.enabled or not test_stats:
            return False
        key = 'coco_eval_bbox' if 'coco_eval_bbox' in test_stats else next(iter(test_stats))
        score = float(test_stats[key][0])

        if epoch < self.stop_epoch:
            if epoch < self.ignore_before:
                return False
            self._count(score)
            if (self.aug_patience > 0 and self.bad >= self.aug_patience
                    and epoch + 1 < self.stop_epoch
                    and output_dir and (output_dir / 'best_stg1.pth').exists()):
                print(f'Early stopping: no gain in {self.bad} augmented epochs; '
                      f'skipping from epoch {epoch + 1} to {self.stop_epoch}, '
                      f'the no-augmentation stage')
                epochs.jump_to(self.stop_epoch)
            return False

        if epoch == self.stop_epoch:
            self.best, self.bad = None, 0
        self._count(score)
        if self.no_aug_patience > 0 and self.bad >= self.no_aug_patience:
            print(f'Early stopping: no gain in {self.bad} no-augmentation '
                  f'epochs; ending the run after epoch {epoch}')
            return True
        return False


class DetSolver(BaseSolver):

    def fit(self, ):
        self.train()
        args = self.cfg

        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-"*42 + "Start training" + "-"*43)

        for i, (name, param) in enumerate(self.model.named_parameters()):
            if i in [194, 195]:
                print(f"Index {i}: {name} - requires_grad: {param.requires_grad}")

        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            print("     ## Using Self-defined Scheduler-{} ## ".format(args.lrsheduler))
            self.lr_scheduler = FlatCosineLRScheduler(self.optimizer, args.lr_gamma, iter_per_epoch, total_epochs=args.epoches, 
                                                warmup_iter=args.warmup_iter, flat_epochs=args.flat_epoch, no_aug_epochs=args.no_aug_epoch)
            self.self_lr_scheduler = True
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        n_parameters = sum([p.numel() for p in self.model.parameters() if not p.requires_grad])
        print(f'number of non-trainable parameters: {n_parameters}')

        top1 = 0
        best_stat = {'epoch': -1, }
        # evaluate again before resume training
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            for k in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f'best_stat: {best_stat}')

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        epochs = _Epochs(start_epoch, args.epoches)
        early_stopping = _EarlyStopping(
            getattr(self.cfg, 'yaml_cfg', {}) or {},
            self.train_dataloader.collate_fn.stop_epoch)
        for epoch in epochs:

            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                if dist_utils.is_dist_available_and_initialized():
                    torch.distributed.barrier()
                self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')

            train_stats = train_one_epoch(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.model, 
                self.criterion, 
                self.train_dataloader, 
                self.optimizer, 
                self.device, 
                epoch, 
                max_norm=args.clip_max_norm, 
                print_freq=args.print_freq, 
                ema=self.ema, 
                scaler=self.scaler, 
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer
            )

            if not self.self_lr_scheduler:  # update by epoch 
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                checkpoint_paths = [self.output_dir / 'last.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )

            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}'.format(k), v, epoch)

                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print['epoch'] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                        else:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                best_stat_print[k] = max(best_stat[k], top1)
                print(f'best_stat: {best_stat_print}')  # global best

                if best_stat['epoch'] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[k][0] > top1:
                            top1 = test_stats[k][0]
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                    else:
                        top1 = max(test_stats[k][0], top1)
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    best_stat = {'epoch': -1, }
                    self.ema.decay -= 0.0001
                    self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                    print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')


            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

            # Every rank sees the same synchronised test_stats, so every rank
            # makes the same decision, as upstream's stage-2 reloads assume.
            if early_stopping.update(epoch, test_stats, epochs, self.output_dir):
                break

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def val(self, ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)

        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return
