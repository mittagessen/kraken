#
# Copyright 2015 Benjamin Kiessling
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing
# permissions and limitations under the License.
"""
Training loop interception helpers
"""
import math
import torch
import logging
import warnings
import lightning as L
from os import path
from pathlib import Path

from collections import Counter
from dataclasses import dataclass
from torch.optim import lr_scheduler
from typing import TYPE_CHECKING, Optional, Union
from lightning.pytorch.callbacks import Callback, LearningRateMonitor

from kraken.lib import progress
from kraken.lib.exceptions import KrakenInputException

if TYPE_CHECKING:
    from os import PathLike

logger = logging.getLogger(__name__)

__all__ = ['SegmentationTestMetrics',
           'RecognitionTestMetrics',
           'KrakenTrainer',
           'KrakenFreezeBackbone',
           'KrakenOnExceptionCheckpoint',
           'configure_optimizer_and_lr_scheduler',
           'configure_lr_scheduler',
           'worker_init_fn',
           'validation_worker_init_fn']


class TestMetrics:
    pass


@dataclass
class SegmentationTestMetrics(TestMetrics):
    """
    A container class of baseline and region segmentation metrics for a
    collection of pages.
    """
    class_pixel_accuracy: torch.FloatTensor
    mean_accuracy: torch.FloatTensor
    class_iu: torch.FloatTensor
    mean_iu: torch.FloatTensor
    freq_iu: torch.FloatTensor
    region_iu: torch.FloatTensor = None
    bl_precision: float = None
    bl_recall: float = None
    bl_f1: float = None
    bl_detection_per_class: dict = None


@dataclass
class RecognitionTestMetrics(TestMetrics):
    """
    A container class of text recognition test metrics for a collection of
    pages.
    """
    character_counts: Counter
    num_errors: int
    cer: float
    wer: float
    case_insensitive_cer: float
    confusions: Counter
    scripts: Counter
    insertions: int
    deletes: Counter
    substitutions: Counter


def _star_fun(fun, kwargs):
    try:
        return fun(**kwargs)
    except FileNotFoundError as e:
        logger.warning(f'{e.strerror}: {e.filename}. Skipping.')
    except KrakenInputException as e:
        logger.warning(str(e))
    return None


def worker_init_fn(worker_id):
    """ Decode AVIF images single-threaded in dataloader workers. The workers
        already provide the parallelism while Pillow would otherwise start
        one decoder thread per available CPU for each image. """
    try:
        from PIL import AvifImagePlugin
        AvifImagePlugin.DEFAULT_MAX_THREADS = 1
    except ImportError:
        pass


def validation_worker_init_fn(worker_id):
    """ Fix random seeds so that augmentation always produces the same
        results when validating. Temporarily increase the logging level
        for lightning because otherwise it will display a message
        at info level about the seed being changed. """
    worker_init_fn(worker_id)
    from lightning.pytorch import seed_everything
    seed_everything(42)


class KrakenTrainer(L.Trainer):
    def __init__(self,
                 enable_progress_bar: bool = True,
                 enable_summary: bool = True,
                 min_epochs: int = 5,
                 max_epochs: int = 100,
                 freeze_backbone=-1,
                 pl_logger: Union[L.pytorch.loggers.logger.Logger, str, None] = None,
                 log_dir: Optional['PathLike'] = None,
                 wandb_project: str = 'kraken',
                 *args,
                 **kwargs):
        kwargs['enable_progress_bar'] = enable_progress_bar
        kwargs['min_epochs'] = min_epochs
        kwargs['max_epochs'] = max_epochs
        kwargs['callbacks'] = ([] if 'callbacks' not in kwargs else kwargs['callbacks'])
        if not isinstance(kwargs['callbacks'], list):
            kwargs['callbacks'] = [kwargs['callbacks']]

        if pl_logger:
            if log_dir is None:
                log_dir = Path.cwd()
            if 'logger' in kwargs and isinstance(kwargs['logger'], L.pytorch.loggers.logger.Logger):
                logger.debug('Experiment logger has been provided outside KrakenTrainer as `logger`')
            elif isinstance(pl_logger, L.pytorch.loggers.logger.Logger):
                logger.debug('Experiment logger has been provided outside KrakenTrainer as `pl_logger`')
                kwargs['logger'] = pl_logger
            elif pl_logger == 'tensorboard':
                logger.debug('Creating default experiment logger')
                kwargs['logger'] = L.pytorch.loggers.TensorBoardLogger(log_dir)
            elif pl_logger == 'wandb':
                logger.debug('Creating wandb experiment logger')
                kwargs['logger'] = L.pytorch.loggers.WandbLogger(project=wandb_project,
                                                                  save_dir=log_dir,
                                                                  log_model=False)
            else:
                logger.error('`pl_logger` was set, but %s is not an accepted value', pl_logger)
                raise ValueError(f'{pl_logger} is not acceptable as logger')
            kwargs['callbacks'].append(LearningRateMonitor(logging_interval='step'))
        else:
            kwargs['logger'] = False

        if enable_progress_bar:
            progress_bar_cb = progress.KrakenTrainProgressBar(leave=True)
            kwargs['callbacks'].append(progress_bar_cb)

        if enable_summary:
            from lightning.pytorch.callbacks import RichModelSummary
            summary_cb = RichModelSummary(max_depth=2)
            kwargs['callbacks'].append(summary_cb)
            kwargs['enable_model_summary'] = False

        if freeze_backbone > 0:
            kwargs['callbacks'].append(KrakenFreezeBackbone(freeze_backbone))

        kwargs['callbacks'].extend([KrakenSetOneChannelMode()])
        super().__init__(*args, **kwargs)
        self.automatic_optimization = False

    def test(self, *args, **kwargs) -> TestMetrics:
        super().test(*args, **kwargs)
        return self.model.test_metrics

    def fit(self, *args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings(action='ignore', category=UserWarning,
                                    message='The dataloader,')
            super().fit(*args, **kwargs)


class KrakenOnExceptionCheckpoint(Callback):
    """
    Callback saving a checkpoint when training exits via exception.

    This intentionally does not inherit from Lightning's
    `OnExceptionCheckpoint` to avoid fit-time auto-resume selection of "last"
    checkpoints when no explicit resume path was provided.
    """
    FILE_EXTENSION = '.ckpt'

    def __init__(self, dirpath: 'PathLike', filename: str = 'checkpoint_abort'):
        if not filename:
            raise ValueError('The filename cannot be empty')
        self.dirpath = str(dirpath)
        self.filename = filename

    @property
    def ckpt_path(self) -> str:
        return path.join(self.dirpath, self.filename + self.FILE_EXTENSION)

    def on_exception(self, trainer: "L.Trainer", *_args, **_kwargs) -> None:
        trainer.save_checkpoint(self.ckpt_path)


class KrakenFreezeBackbone(Callback):
    """
    Callback freezing all but the last layer for fixed number of iterations.
    """
    def __init__(self, unfreeze_at_iterations: int = 10):
        super().__init__()
        self.unfreeze_at_iteration = unfreeze_at_iterations
        self._frozen = False

    @staticmethod
    def _get_backbone(pl_module: "L.LightningModule") -> torch.nn.Module:
        if hasattr(pl_module.net, 'nn') and isinstance(pl_module.net.nn, torch.nn.Sequential):
            return pl_module.net.nn[:-1]
        if isinstance(pl_module.net, torch.nn.Sequential):
            return pl_module.net[:-1]
        raise ValueError(f'Cannot determine backbone layers to freeze for {type(pl_module.net).__name__}.')

    @staticmethod
    def _freeze_module(module: torch.nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = False
            param.grad = None
        for sub in module.modules():
            if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                sub.eval()

    @staticmethod
    def _unfreeze_module(module: torch.nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = True
        module.train()

    def on_train_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        if trainer.global_step < self.unfreeze_at_iteration:
            self._freeze_module(self._get_backbone(pl_module))
            self._frozen = True
        else:
            self._frozen = False

    def on_train_epoch_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        if self._frozen and trainer.global_step < self.unfreeze_at_iteration:
            self._freeze_module(self._get_backbone(pl_module))

    def on_train_batch_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule", batch, batch_idx) -> None:
        if self._frozen and trainer.global_step >= self.unfreeze_at_iteration:
            self._unfreeze_module(self._get_backbone(pl_module))
            self._frozen = False


class KrakenSetOneChannelMode(Callback):
    """
    Callback that sets the one_channel_mode of the model after the first epoch.
    """
    def on_train_epoch_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        # fill one_channel_mode after 1 iteration over training data set
        if not trainer.sanity_checking and trainer.current_epoch == 0 and getattr(pl_module, 'net', None) is not None and pl_module.net.input[1] == 1:
            ds = trainer.datamodule.train_set
            im_mode = getattr(ds.dataset.transforms, 'im_mode', ds.dataset.im_mode)
            mode = '1' if im_mode == '1' else 'L'
            logger.info(f'Setting model one_channel_mode to {mode}.')
            pl_module.net.one_channel_mode = mode


def configure_optimizer_and_lr_scheduler(hparams, params, len_train_set=None, loss_tracking_mode='max', world_size=1):
    optimizer = hparams.optimizer
    lrate = hparams.lrate
    momentum = hparams.momentum
    weight_decay = hparams.weight_decay

    # XXX: Warmup is not configured here because it needs to be manually done in optimizer_step()
    logger.debug(f'Constructing {optimizer} optimizer (lr: {lrate}, momentum: {momentum})')
    optim_cls = getattr(torch.optim, optimizer, None)
    if optim_cls is None:
        raise ValueError(f'Unsupported optimizer {optimizer}.')
    if optimizer in ['Adam', 'AdamW']:
        optim = optim_cls(params, lr=lrate, weight_decay=weight_decay)
    else:
        optim = optim_cls(params,
                          lr=lrate,
                          momentum=momentum,
                          weight_decay=weight_decay)
    return configure_lr_scheduler(hparams,
                                  optim,
                                  len_train_set=len_train_set,
                                  loss_tracking_mode=loss_tracking_mode,
                                  world_size=world_size)


def configure_lr_scheduler(hparams, optim, len_train_set=None, loss_tracking_mode='max', world_size=1):
    lrate = hparams.lrate
    schedule = hparams.schedule
    gamma = hparams.gamma
    cos_t_max = hparams.cos_t_max
    cos_min_lr = hparams.cos_min_lr
    step_size = hparams.step_size
    rop_factor = hparams.rop_factor
    rop_patience = hparams.rop_patience
    epochs = hparams.epochs
    completed_epochs = hparams.completed_epochs

    lr_sched = {}
    if schedule == 'exponential':
        lr_sched = {'scheduler': lr_scheduler.ExponentialLR(optim, gamma, last_epoch=completed_epochs - 1),
                    'interval': 'step'}
    elif schedule == 'cosine':
        lr_sched = {'scheduler': lr_scheduler.CosineAnnealingLR(optim,
                                                                cos_t_max,
                                                                cos_min_lr,
                                                                last_epoch=completed_epochs - 1),
                    'interval': 'step'}
    elif schedule == 'step':
        lr_sched = {'scheduler': lr_scheduler.StepLR(optim, step_size, gamma, last_epoch=completed_epochs - 1),
                    'interval': 'step'}
    elif schedule == 'reduceonplateau':
        lr_sched = {'scheduler': lr_scheduler.ReduceLROnPlateau(optim,
                                                                mode=loss_tracking_mode,
                                                                factor=rop_factor,
                                                                patience=rop_patience),
                    'interval': 'step'}
    elif schedule == '1cycle':
        if epochs <= 0:
            raise ValueError('1cycle learning rate scheduler selected but '
                             'number of epochs is less than 0 '
                             f'({epochs}).')
        if not len_train_set:
            raise ValueError('Training set length must be positive for 1cycle learning rate scheduler.')
        batch_size = max(1, getattr(hparams, 'batch_size', 1))
        accum = max(1, getattr(hparams, 'accumulate_grad_batches', 1))
        num_samples = math.ceil(len_train_set / max(1, world_size))
        steps_per_epoch = max(1, math.ceil(math.ceil(num_samples / batch_size) / accum))
        last_epoch = completed_epochs * steps_per_epoch if completed_epochs else -1
        lr_sched = {'scheduler': lr_scheduler.OneCycleLR(optim,
                                                         max_lr=lrate,
                                                         epochs=epochs,
                                                         steps_per_epoch=steps_per_epoch,
                                                         last_epoch=last_epoch),
                    'interval': 'step'}
    elif schedule != 'constant':
        raise ValueError(f'Unsupported learning rate scheduler {schedule}.')

    ret = {'optimizer': optim}
    if lr_sched:
        ret['lr_scheduler'] = lr_sched

    if schedule == 'reduceonplateau':
        lr_sched['monitor'] = 'val_metric'
        lr_sched['strict'] = False
        lr_sched['reduce_on_plateau'] = True

    return ret
