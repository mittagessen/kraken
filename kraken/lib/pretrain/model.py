#
# Copyright 2022 Benjamin Kiessling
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
Pytorch-lightning modules for recognition model pretraining.

Pretraining is based on an image inpainting surrogate task that aims to
reconstruct randomly sampled masked patches from the initial convolutional
feature maps that have been replaced with a learnable embedding. The model is
trained with a contrastive loss where negative samples are randomly generated
from the unmasked parts of the sequence.

Apart from an improved sampling method the implementation is mostly a faithful
adaptation of:

Vogler, Nikolai, et al. "Lacuna Reconstruction: Self-supervised Pre-training
for Low-Resource Historical Document Transcription." arXiv preprint
arXiv:2112.08692 (2021).
"""
import re
import logging
from itertools import chain
from typing import Optional

import lightning as L
import torch
import torch.nn.functional as F

from torchmetrics import MeanMetric

from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.utilities.memory import (garbage_collection_cuda,
                                                is_oom_error)
from torch.optim import lr_scheduler

from kraken.configs import VGSLPreTrainingConfig
from kraken.lib.vgsl import TorchVGSLModel, layers
from kraken.models import BaseModel
from kraken.lib.codec import PytorchCodec
from kraken.train import VGSLRecognitionDataModule
from kraken.train.base import KrakenTrainerModule
from kraken.train.utils import configure_optimizer_and_lr_scheduler
from kraken.lib.dataset import ImageInputTransforms

logger = logging.getLogger(__name__)


class PretrainDataModule(VGSLRecognitionDataModule):

    def _build_dataset(self,
                       DatasetClass,
                       training_data,
                       **kwargs):
        dataset = DatasetClass(normalization=self.hparams.data_config.normalization,
                               whitespace_normalization=self.hparams.data_config.normalize_whitespace,
                               reorder=self.hparams.data_config.bidi_reordering,
                               im_transforms=None,
                               skip_empty_lines=False,
                               **kwargs)

        for sample in training_data:
            try:
                dataset.add(**sample)
            except Exception as e:
                logger.warning(str(e))
        if self.hparams.data_config.format_type == 'binary' and (self.hparams.data_config.normalization or self.hparams.data_config.normalize_whitespace or self.hparams.data_config.bidi_reordering):
            logger.debug('Text transformations modifying alphabet selected. Rebuilding alphabet')
            dataset.rebuild_alphabet()

        return dataset

    def setup(self, stage: Optional[str] = None):
        if stage in ['fit', None]:
            if getattr(self, 'train_set', None) is None or len(self.train_set) == 0:
                raise ValueError('No training data in dataset. Please supply some.')
            if getattr(self, 'val_set', None) is None or len(self.val_set) == 0:
                raise ValueError('No training data in dataset. Please supply some.')

            seg_type = self.train_set.dataset.seg_type
            transforms = ImageInputTransforms(1,
                                              self.trainer.lightning_module.height,
                                              self.trainer.lightning_module.width,
                                              self.trainer.lightning_module.channels,
                                              (self.hparams.data_config.padding, 0),
                                              valid_norm=seg_type == 'bbox')

            self.train_set.dataset.transforms = transforms
            self.val_set.dataset.transforms = transforms

            self.train_set.dataset.no_encode()
            self.val_set.dataset.no_encode()

            self.hparams.data_config.codec = PytorchCodec(' ')


class RecognitionPretrainModel(KrakenTrainerModule):

    _task = 'recognition'
    _model_class = TorchVGSLModel
    _config_class = VGSLPreTrainingConfig

    def __init__(self,
                 config: VGSLPreTrainingConfig,
                 model: Optional[BaseModel] = None):
        """
        A LightningModule encapsulating the unsupervised pretraining setup for
        a text recognition model.
        """
        super().__init__()
        self.save_hyperparameters(ignore=['model'])

        if not isinstance(config, VGSLPreTrainingConfig):
            raise ValueError(f'config attribute is {type(config)} not VGSLPreTrainingConfig.')

        if model:
            self.net = model
            self.batch, self.channels, self.height, self.width = self.net.input
        else:
            self.net = None
            vgsl = config.spec.strip()
            if vgsl[0] != '[' or vgsl[-1] != ']':
                raise ValueError(f'VGSL spec "{vgsl}" not bracketed')
            blocks = vgsl[1:-1].split(' ')
            m = re.match(r'(\d+),(\d+),(\d+),(\d+)', blocks[0])
            if not m:
                raise ValueError(f'Invalid input spec {blocks[0]}')
            self.batch, self.height, self.width, self.channels = [int(x) for x in m.groups()]

        self.example_input_array = torch.Tensor(self.batch,
                                                self.channels,
                                                self.height if self.height else 32,
                                                self.width if self.width else 400)

    def forward(self, x, seq_lens=None):
        return self.net(x, seq_lens)

    def _step(self, batch, batch_idx):
        try:
            # sequence batch
            if 'seq_lens' in batch:
                output = self.features(batch['image'], batch['seq_lens'])
            else:
                output = self.features(batch['image'])

            mask_output = self.wav2vec2mask(*output)

            # run contextual encoder, i.e. recurrent layers
            output, seq_lens = self.encoder(mask_output['output'], mask_output['seq_len'])

            # unmasked features in encoder output domain
            y = mask_output['unmasked_samples']
            # negative samples
            negatives = mask_output['negative_samples']
            N, C, H, W = output.shape
            output = output.transpose(1, 3).reshape(-1, W, C)
            # masked features after encoder
            x = output[mask_output['mask']].reshape_as(y)
            mask_n_neg = torch.cat([y.unsqueeze(0), negatives], dim=0)
            logits = torch.cosine_similarity(x.float(), mask_n_neg.float(), dim=-1).type_as(x)

            targets = logits.new_zeros(logits.size(1) * logits.size(2), dtype=torch.long)

            logits = logits.transpose(0, 2)
            logits = logits.reshape(-1, logits.size(-1))
            logits /= self.hparams.config.logit_temp

            loss = F.cross_entropy(logits, targets)
            return logits, targets, loss
        except RuntimeError as e:
            if is_oom_error(e):
                logger.warning('Out of memory error in trainer. Skipping batch and freeing caches.')
                garbage_collection_cuda()
            else:
                raise

    def validation_step(self, batch, batch_idx):
        o = self._step(batch, batch_idx)
        if o is not None:
            _, _, loss = o
            self.val_ce.update(loss)

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            ce = self.val_ce.compute()
            logger.info(f'validation run: cross_entropy: {ce}')
            self.log('val_ce', ce, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
            self.log('val_metric', ce, on_step=False, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
        self.val_ce.reset()

    def training_step(self, batch, batch_idx):
        o = self._step(batch, batch_idx)
        if o is not None:
            _, _, loss = o
            self.log('CE',
                     loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)
            return loss

    def _build_net_from_checkpoint(self, checkpoint):
        from kraken.models import create_model
        data_config = checkpoint['datamodule_hyper_parameters']['data_config']
        # Handle both config objects and serialized dicts.
        if isinstance(data_config, dict):
            codec = data_config.get('codec')
        else:
            codec = getattr(data_config, 'codec', None)
        if codec is not None and hasattr(codec, 'c2l'):
            codec = codec.c2l
        return create_model('TorchVGSLModel',
                            model_type=['recognition'],
                            legacy_polygons=False,
                            seg_type=checkpoint['_seg_type'],
                            one_channel_mode=checkpoint['_one_channel_mode'],
                            vgsl=checkpoint['_module_config'].spec,
                            codec=codec)

    def _post_load_checkpoint(self, checkpoint):
        # _configure_net_components() handles batch/channels/height/width
        # via _init_pretrain_components, so the base default is bypassed.
        self._configure_net_components()

    def _configure_net_components(self) -> None:
        idx = self._init_pretrain_components()

        self.features = self.net.nn[:idx]

        self.encoder = self.net.nn[idx:-1]

        self.val_ce = MeanMetric()

    def _init_pretrain_components(self) -> int:
        from kraken.models import create_model

        self.batch, self.channels, self.height, self.width = self.net.input

        for idx, layer in enumerate(self.net.nn.children()):
            if isinstance(layer, layers.TransposedSummarizingRNN):
                break

        final_dim_layer = self.net.nn[-1]
        if isinstance(final_dim_layer, layers.LinSoftmax):
            final_dim_layer = self.net.nn[-2]

        # add dummy codec and output layer
        if not isinstance(self.net.nn[-1], layers.LinSoftmax):
            self.net.append(len(self.net.nn), "[O1c2]")

        if not hasattr(self, 'wav2vec2mask'):
            self.wav2vec2mask = create_model('Wav2Vec2Mask',
                                             context_encoder_input_dim=self.net.nn[idx - 1].output_shape[1],
                                             final_dim=final_dim_layer.output_shape[1],
                                             mask_width=self.hparams.config.mask_width,
                                             mask_prob=self.hparams.config.mask_prob,
                                             num_negatives=self.hparams.config.num_negatives)

        return idx

    def setup(self, stage: Optional[str] = None):
        if stage in [None, 'fit', 'validate', 'test', 'predict']:
            if self.net is None:
                from kraken.models import create_model
                self.net = create_model('TorchVGSLModel',
                                        vgsl=self.hparams.config.spec)
                self.net.init_weights()
            self._configure_net_components()

    def _save_checkpoint_extras(self, checkpoint):
        im_mode = self.trainer.datamodule.train_set.dataset.im_mode
        checkpoint['_one_channel_mode'] = ('1' if im_mode == '1' else 'L') if self.net.input[1] == 1 else self.net.one_channel_mode
        checkpoint['_seg_type'] = self.trainer.datamodule.train_set.dataset.seg_type

    def _append_validation_metrics(self, checkpoint):
        # Pretraining uses contrastive cross-entropy and does not log val_*
        # metrics in a form to persist on the model.
        return None

    @classmethod
    def _post_load_weights(cls, model, config):
        if hasattr(model, 'spec'):
            config.spec = model.spec

    def configure_optimizers(self):
        return configure_optimizer_and_lr_scheduler(self.hparams.config,
                                                    chain(self.features.parameters(),
                                                          self.wav2vec2mask.parameters(),
                                                          self.encoder.parameters()),
                                                    len_train_set=len(self.trainer.datamodule.train_set),
                                                    loss_tracking_mode='min',
                                                    world_size=self.trainer.world_size)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # linear warmup between 0 and the initial learning rate `lrate` in `warmup`
        # steps.
        if self.hparams.config.warmup and self.trainer.global_step < self.hparams.config.warmup:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / self.hparams.config.warmup)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams.config.lrate

        # update params
        optimizer.step(closure=optimizer_closure)

    def lr_scheduler_step(self, scheduler, metric):
        if not self.hparams.config.warmup or self.trainer.global_step >= self.hparams.config.warmup:
            # step OneCycleLR each batch if not in warmup phase
            if isinstance(scheduler, lr_scheduler.OneCycleLR):
                if scheduler.last_epoch < scheduler.total_steps:
                    scheduler.step()
            # step every other scheduler epoch-wise
            elif self.trainer.is_last_batch:
                if metric is None:
                    scheduler.step()
                else:
                    scheduler.step(metric)

    def configure_callbacks(self):
        callbacks = []
        if self.hparams.config.quit == 'early':
            callbacks.append(EarlyStopping(monitor='val_ce',
                                           mode='min',
                                           patience=self.hparams.config.lag,
                                           min_delta=self.hparams.config.min_delta,
                                           stopping_threshold=0.0))

        return callbacks
