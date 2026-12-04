"""
kraken.tasks.recognition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Wrappers around models for specific tasks.
"""
import torch
from torch import nn

from PIL import Image
from collections.abc import Generator
from typing import TYPE_CHECKING, Union
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig
from kraken.tasks.util import resolve_inference_config, validate_extra_options

if TYPE_CHECKING:
    from os import PathLike
    from kraken.containers import Segmentation, ocr_record

__all__ = ['RecognitionTaskModel']

import logging

logger = logging.getLogger(__name__)


class RecognitionTaskModel(nn.Module):
    """
    A wrapper for a model performing a recognition task.

    A recognition task is the process of transcribing a line of text from an
    image. This class provides a high-level interface for running a recognition
    model on an image, given a segmentation.

    Raises:
        ValueError: Is raised when the model type is not a sequence recognizer.
    """
    def __init__(self, models: list[nn.Module]):
        super().__init__()
        # only use recognition models.
        models = [net for net in models if 'recognition' in net.model_type]

        if not len(models):
            raise ValueError(f'No recognition model in model list {models}.')
        if len(models) > 1:
            logger.warning('More than one recognition model in model collection. Using first model.')

        self.net = models[0]
        self.one_channel_mode = self.net.one_channel_mode
        self.seg_type = self.net.seg_type

    @torch.inference_mode()
    def predict(self,
                im: 'Image.Image',
                segmentation: 'Segmentation',
                config: RecognitionInferenceConfig) -> Generator['ocr_record', None, None]:
        """
        Inference using a recognition model.

        Args:
            im: Input image
            segmentation: The segmentation corresponding to the input image.
            config: A configuration object containing inference parameters, such
                    as the batch size and the precision.

        Yields:
            One ocr_record for each line.

        Example:
            >>> from PIL import Image
            >>> from kraken.tasks import RecognitionTaskModel
            >>> from kraken.containers import Segmentation
            >>> from kraken.configs import RecognitionInferenceConfig

            >>> model = RecognitionTaskModel.load_model('model.mlmodel')
            >>> im = Image.open('image.png')
            >>> segmentation = Segmentation(...)
            >>> config = RecognitionInferenceConfig()

            >>> for record in model.predict(im, segmentation, config):
            ...     print(record.prediction)
        """
        if config.precision in ['bf16-true', '16-true']:
            logger.warning(f'Selected float precision {config.precision} is '
                           'fixed length 16 bit and likely to cause unstable '
                           'recogntion. Proceed with caution.')
        config = self.resolve_config(config)
        self.net.prepare_for_inference(config)
        return self.net.predict(im=im, segmentation=segmentation)

    def validate_extra_options(self, config_or_options) -> None:
        """
        Checks that all extra options are accepted by the wrapped model's
        configuration class.

        Args:
            config_or_options: A configuration object or a plain option dict.

        Raises:
            ValueError: When an option is not a field of the model's
            configuration class.
        """
        validate_extra_options([self.net], config_or_options, RecognitionInferenceConfig)

    def resolve_config(self, config: RecognitionInferenceConfig) -> RecognitionInferenceConfig:
        """
        Rebuilds a configuration into the class declared by the wrapped model
        (`inference_config_cls`), applying the values in the configuration's
        `extra_options` on top.

        Raises:
            ValueError: When an extra option is not a field of the model's
            configuration class.
        """
        self.validate_extra_options(config)
        return resolve_inference_config(self.net, config, RecognitionInferenceConfig)

    @classmethod
    def load_model(cls, path: Union[str, 'PathLike']):
        models = load_models(path)
        return cls(models)
