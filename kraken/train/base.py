#
# Copyright 2026 Benjamin Kiessling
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
Common base class for kraken LightningModule trainers.
"""
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional, Union

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping
from torch.optim import lr_scheduler

if TYPE_CHECKING:
    from os import PathLike
    from torch.nn import Module

__all__ = ['KrakenTrainerModule']


class KrakenTrainerModule(L.LightningModule):

    _task: ClassVar[str]
    # name this trainer registers under in the `kraken.archs.<task>` entry
    # point group and selects with `--arch`; None for auxiliary modules that
    # are not user-selectable.
    _arch: ClassVar[Optional[str]] = None
    _model_class: ClassVar[type]
    _config_class: ClassVar[type]
    # data-side classes the ketos CLI instantiates for this trainer
    _data_config_class: ClassVar[Optional[type]] = None
    _data_module_class: ClassVar[Optional[type]] = None
    # validation metric used for early stopping with `quit == 'early'`; no
    # early stopping when None.
    _monitor: ClassVar[Optional[str]] = None
    _monitor_mode: ClassVar[Literal['min', 'max']] = 'max'

    def configure_callbacks(self):
        config = self.hparams.get('config')
        if self._monitor is None or getattr(config, 'quit', 'fixed') != 'early':
            return []
        return [EarlyStopping(monitor=self._monitor,
                              mode=self._monitor_mode,
                              patience=config.lag,
                              min_delta=getattr(config, 'min_delta', 0.0),
                              stopping_threshold=1.0 if self._monitor_mode == 'max' else 0.0)]

    # All schedulers created by `configure_optimizer_and_lr_scheduler()` step
    # with a frequency of step to enable batch-wise learning rate warmup.
    # lr_scheduler_step() then only steps OneCycleLR every batch and all other
    # schedulers at the end of the epoch.
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # linear warmup between 0 and the initial learning rate `lrate` in
        # `warmup` steps.
        warmup = getattr(self.hparams.get('config'), 'warmup', 0)
        if warmup and self.trainer.global_step < warmup:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / warmup)
            for pg in optimizer.param_groups:
                pg['lr'] = lr_scale * self.hparams.config.lrate
        optimizer.step(closure=optimizer_closure)

    def lr_scheduler_step(self, scheduler, metric):
        warmup = getattr(self.hparams.get('config'), 'warmup', 0)
        if warmup and self.trainer.global_step < warmup:
            return
        if isinstance(scheduler, lr_scheduler.OneCycleLR):
            if scheduler.last_epoch < scheduler.total_steps:
                scheduler.step()
        elif self.trainer.is_last_batch:
            if metric is None:
                scheduler.step()
            else:
                scheduler.step(metric)

    @classmethod
    def load_from_weights(cls,
                          path: Union[str, 'PathLike'],
                          config: Any) -> 'KrakenTrainerModule':
        """
        Initializes the module from a model weights file by selecting the first
        model in the file whose type and class matches the trainer's task.
        """
        from kraken.models import load_models
        models = load_models(path, tasks=[cls._task])
        for model in models:
            if isinstance(model, cls._model_class):
                cls._post_load_weights(model, config)
                return cls(config=config, model=model)
        raise ValueError(f'No {cls._model_class.__name__} of type `{cls._task}` found in {path}.')

    @classmethod
    def _post_load_weights(cls, model: 'Module', config: Any) -> None:
        """Hook to mutate config or the loaded model before construction."""
        return None

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        self._save_checkpoint_extras(checkpoint)
        checkpoint['_module_config'] = self.hparams.config
        self._append_validation_metrics(checkpoint)

    def _save_checkpoint_extras(self, checkpoint: dict) -> None:
        """Hook to write task-specific keys/state to the checkpoint."""
        return None

    def _append_validation_metrics(self, checkpoint: dict) -> None:
        metrics = {k: v.item() if hasattr(v, 'item') else v
                   for k, v in self.trainer.callback_metrics.items()
                   if k.startswith('val_')}
        hist = self.net.user_metadata.setdefault('metrics', [])
        if metrics:
            entry = (self.current_epoch, metrics)
            if not hist or hist[-1] != entry:
                hist.append(entry)
        checkpoint['_metrics'] = list(hist)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        config = checkpoint.get('_module_config')
        if config is None:
            config = checkpoint.get('hyper_parameters', {}).get('config')
        if not isinstance(config, self._config_class):
            raise ValueError(f'Checkpoint is not a {self._task} model.')
        self.net = self._build_net_from_checkpoint(checkpoint)
        if '_metrics' in checkpoint and hasattr(self.net, 'user_metadata'):
            self.net.user_metadata['metrics'] = list(checkpoint['_metrics'])
        self._post_load_checkpoint(checkpoint)

    def _build_net_from_checkpoint(self, checkpoint: dict) -> 'Module':
        """Reconstruct the underlying network from checkpoint state."""
        raise NotImplementedError

    def _post_load_checkpoint(self, checkpoint: dict) -> None:
        """Hook for additional state restoration after net reconstruction."""
        if hasattr(self.net, 'input'):
            self.batch, self.channels, self.height, self.width = self.net.input
