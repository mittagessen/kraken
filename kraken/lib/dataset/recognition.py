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
Utility functions for data loading and training of VGSL networks.
"""
import io
import warnings
import json
import torch
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import traceback
import dataclasses
import multiprocessing as mp

from collections import Counter
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from PIL import Image
from ctypes import c_char
from torchvision.transforms import v2
from torch.utils.data import Dataset

from kraken.containers import BaselineLine, BBoxLine, Segmentation
from kraken.lib import functional_im_transforms as F_t
from kraken.lib.codec import PytorchCodec
from kraken.lib.dataset.augment import DefaultAugmenter
from kraken.lib.exceptions import KrakenEncodeException
from kraken.lib.segmentation import extract_polygons
from kraken.lib.util import is_bitonal, open_image

if TYPE_CHECKING:
    from os import PathLike

__all__ = ['DefaultAugmenter',
           'ArrowIPCRecognitionDataset',
           'PolygonGTDataset',
           'GroundTruthDataset']

import logging

logger = logging.getLogger(__name__)


def _matches_split(line_split: Optional[str], split_filter: Optional[str]) -> bool:
    if not split_filter:
        return True
    if line_split in ('validation', 'test'):
        return split_filter == line_split
    if line_split not in (None, 'train'):
        if split_filter == 'train':
            logger.warning(f'Unknown split "{line_split}" encountered; assigning line to "train" split.')
        return split_filter == 'train'
    return split_filter == 'train'


def _pick_valid_index(total_len: int, failed_samples: set[int]) -> int:
    if len(failed_samples) >= total_len:
        raise ValueError(f'All {total_len} samples in dataset invalid.')
    idx = int(np.random.randint(0, total_len))
    if idx not in failed_samples:
        return idx
    valid = [i for i in range(total_len) if i not in failed_samples]
    return valid[int(np.random.randint(0, len(valid)))]


def _check_sample_fit(im, target, max_width: Optional[int], subsampling: Optional[int]):
    """
    Raises a ValueError if a transformed sample is wider than `max_width` or
    its minimal CTC alignment (all labels plus a blank between repeated
    labels) does not fit into the subsampled width.
    """
    if max_width and im.shape[-1] > max_width:
        raise ValueError(f'Sample width {im.shape[-1]} exceeds max_width {max_width}')
    if subsampling:
        if isinstance(target, str):
            repeats = sum(a == b for a, b in zip(target, target[1:]))
        else:
            repeats = int((target[1:] == target[:-1]).sum())
        if len(target) + repeats > im.shape[-1] // subsampling:
            raise ValueError(f'Minimal CTC alignment length {len(target) + repeats} exceeds '
                             f'output sequence length {im.shape[-1] // subsampling}')


class ArrowIPCRecognitionDataset(Dataset):
    """
    Dataset for training a recognition model from a precompiled dataset in
    Arrow IPC format.
    """
    def __init__(self,
                 normalization: Optional[str] = None,
                 whitespace_normalization: bool = True,
                 skip_empty_lines: bool = True,
                 reorder: Union[bool, Literal['L', 'R']] = True,
                 im_transforms: Callable[[Any], torch.Tensor] = v2.Identity(),
                 augmentation: bool = False,
                 split_filter: Optional[str] = None,
                 max_width: Optional[int] = None,
                 subsampling: Optional[int] = None) -> None:
        """
        Creates a dataset for a polygonal (baseline) transcription model.

        Args:
            normalization: Unicode normalization for gt
            whitespace_normalization: Normalizes unicode whitespace and strips
                                      whitespace.
            skip_empty_lines: Whether to return samples without text.
            reorder: Whether to rearrange code points in "display"/LTR order.
                     Set to L|R to change the default text direction.
            im_transforms: Function taking an PIL.Image and returning a tensor
                           suitable for forward passes.
            augmentation: Enables augmentation.
            split_filter: Enables filtering of the dataset according to mask
                          values in the set split. If set to `None` all rows
                          are sampled, if set to `train`, `validation`, or
                          `test` only rows with the appropriate flag set in the
                          file will be considered.
            max_width: Maximum sample width after transformation. Wider
                       samples are treated as invalid and resampled.
            subsampling: Width subsampling factor of the network. Samples
                         whose encoded target cannot be CTC-aligned within
                         the subsampled width are treated as invalid and
                         resampled.
        """
        self.alphabet: Counter = Counter()
        self.text_transforms: list[Callable[[str], str]] = []
        self.failed_samples = set()
        self.transforms = im_transforms
        self.aug = None
        self.max_width = max_width
        self.subsampling = subsampling
        if split_filter is not None:
            warnings.warn('The `split_filter` argument of `ArrowIPCRecognitionDataset` is deprecated, ignored, and will be removed with kraken 8.',
                          DeprecationWarning)
        self._num_lines = 0
        self._indices = np.empty(0, dtype=np.int64)
        self._transformed_alphabet: Counter = Counter()
        self.arrow_table = None
        self.codec = None
        self.skip_empty_lines = skip_empty_lines
        self.legacy_polygons_status = None

        self.seg_type = None
        # built text transformations
        if normalization:
            self.text_transforms.append(partial(F_t.text_normalize, normalization=normalization))
        if whitespace_normalization:
            self.text_transforms.append(F_t.text_whitespace_normalize)
        if reorder:
            if reorder in ('L', 'R'):
                self.text_transforms.append(partial(F_t.text_reorder, base_dir=reorder))
            else:
                self.text_transforms.append(F_t.text_reorder)
        if augmentation:
            self.aug = DefaultAugmenter()

        self._im_mode = mp.Value(c_char, b'1')

    def add(self, file: Union[str, 'PathLike']) -> None:
        """
        Adds an Arrow IPC file to the dataset.

        Args:
            file: Location of the precompiled dataset file.
        """
        # extract metadata and update alphabet
        with pa.memory_map(file, 'rb') as source:
            ds_table = pa.ipc.open_file(source).read_all()
            raw_metadata = ds_table.schema.metadata
            if not raw_metadata or b'lines' not in raw_metadata:
                raise ValueError(f'{file} does not contain a valid metadata record.')
            metadata = json.loads(raw_metadata[b'lines'])
        if metadata['type'] == 'kraken_recognition_baseline':
            if not self.seg_type:
                self.seg_type = 'baselines'
            if self.seg_type != 'baselines':
                raise ValueError(f'File {file} has incompatible type {metadata["type"]} for dataset with type {self.seg_type}.')
        elif metadata['type'] == 'kraken_recognition_bbox':
            if not self.seg_type:
                self.seg_type = 'bbox'
            if self.seg_type != 'bbox':
                raise ValueError(f'File {file} has incompatible type {metadata["type"]} for dataset with type {self.seg_type}.')
        else:
            raise ValueError(f'Unknown type {metadata["type"]} of dataset.')
        # centerline normalize raw bbox dataset (transforms may not be assigned yet)
        if self.seg_type == 'bbox' and metadata['image_type'] == 'raw' and self.transforms is not None:
            self.transforms.valid_norm = True

        legacy_polygons = metadata.get('legacy_polygons', True)
        if self.legacy_polygons_status is None:
            self.legacy_polygons_status = legacy_polygons
        elif self.legacy_polygons_status != legacy_polygons:
            self.legacy_polygons_status = "mixed"

        self.alphabet.update(metadata['alphabet'])
        # Rows excluded by the split filter or empty-line detection are only
        # masked out in `self._indices` rather than filtered from the table
        # itself since pa.Table.filter() copies all selected rows out of the
        # memory map.
        mask = np.ones(len(ds_table), dtype=bool)
        if self.skip_empty_lines:
            logger.debug('Getting indices of empty lines after text transformation.')
            self.skip_empty_lines = False
            candidates = np.flatnonzero(mask)
            texts = pc.struct_field(ds_table.column('lines'), 'text').cast(pa.large_string()).take(candidates)
            for index, text in zip(candidates, texts.to_pylist()):
                try:
                    self._transformed_alphabet.update(self._apply_text_transform(text))
                except ValueError:
                    mask[index] = False
            self.skip_empty_lines = True
            logger.debug(f'Filtering out {len(candidates) - np.count_nonzero(mask)} empty lines')
        indices = np.flatnonzero(mask)
        if not self.arrow_table:
            self.arrow_table = ds_table
        else:
            indices += len(self.arrow_table)
            self.arrow_table = pa.concat_tables([self.arrow_table, ds_table])
        self._indices = np.concatenate([self._indices, indices])
        self._num_lines += len(indices)

    def rebuild_alphabet(self):
        """
        Recomputes the alphabet depending on the given text transformation.

        When `skip_empty_lines` is enabled the alphabet of the transformed
        text has already been accumulated during empty-line detection in
        `add()` and is just swapped in here.
        """
        if self.skip_empty_lines:
            self.alphabet = self._transformed_alphabet.copy()
            return
        self.alphabet = Counter()
        # large_string as the concatenated text of big datasets overflows the
        # 32 bit offsets of string arrays
        texts = pc.struct_field(self.arrow_table.column('lines'), 'text').cast(pa.large_string()).take(self._indices)
        for text in texts.to_pylist():
            try:
                text = self._apply_text_transform(text)
                self.alphabet.update(text)
            except ValueError:
                continue

    def _apply_text_transform(self, text: str) -> str:
        """
        Applies text transform to a sample.
        """
        orig_text = text
        for func in self.text_transforms:
            text = func(text)
        if not text:
            logger.debug(f'Text line "{orig_text}" is empty after transformations')
            if not self.skip_empty_lines:
                raise ValueError('empty text line')
        return text

    def encode(self, codec: Optional[PytorchCodec] = None) -> None:
        """
        Adds a codec to the dataset.
        """
        if codec:
            self.codec = codec
            logger.info(f'Trying to encode dataset with codec {codec}')
            texts = pc.struct_field(self.arrow_table.column('lines'), 'text').cast(pa.large_string()).take(self._indices)
            for text in texts.to_pylist():
                try:
                    text = self._apply_text_transform(text)
                    self.codec.encode(text)
                except KrakenEncodeException as e:
                    raise e
                except ValueError:
                    pass
        else:
            self.codec = PytorchCodec(''.join(self.alphabet.keys()))

    def no_encode(self) -> None:
        """
        Creates an unencoded dataset.
        """
        pass

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < -len(self) or index >= len(self):
            raise IndexError(f'Index {index} out of range for dataset of length {len(self)}')
        if index < 0:
            index += len(self)
        while True:
            if len(self.failed_samples) >= len(self):
                raise ValueError(f'All {len(self)} samples in dataset invalid.')
            if index in self.failed_samples:
                index = _pick_valid_index(len(self), self.failed_samples)
            try:
                sample = self.arrow_table.column('lines')[int(self._indices[index])].as_py()
                logger.debug(f'Loading sample {index}')
                im = Image.open(io.BytesIO(sample['im']))
                im = self.transforms(im)
                if self.aug:
                    im = self.aug(image=im, index=index)
                if im.shape[0] == 3:
                    im_mode = b'R'
                elif im.shape[0] == 1:
                    im_mode = b'L'
                else:
                    im_mode = b'R'
                if is_bitonal(im):
                    im_mode = b'1'

                with self._im_mode.get_lock():
                    if im_mode > self._im_mode.value:
                        logger.info(f'Upgrading "im_mode" from {self._im_mode.value} to {im_mode}')
                        self._im_mode.value = im_mode

                text = self._apply_text_transform(sample['text'])
                target = self.codec.encode(text) if self.codec is not None else text
                _check_sample_fit(im, target, self.max_width, self.subsampling)
                return {'image': im, 'target': target}
            except Exception:
                self.failed_samples.add(index)
                logger.debug(traceback.format_exc())
                index = _pick_valid_index(len(self), self.failed_samples)
                logger.info(f'Failed. Replacing with sample {index}')

    def __len__(self) -> int:
        return self._num_lines

    @property
    def im_mode(self):
        return {b'1': '1',
                b'L': 'L',
                b'R': 'RGB'}[self._im_mode.value]


class PolygonGTDataset(Dataset):
    """
    Dataset for training a line recognition model from polygonal/baseline data.
    """
    def __init__(self,
                 normalization: Optional[str] = None,
                 whitespace_normalization: bool = True,
                 skip_empty_lines: bool = True,
                 reorder: Union[bool, Literal['L', 'R']] = True,
                 im_transforms: Callable[[Any], torch.Tensor] = v2.Identity(),
                 augmentation: bool = False,
                 split_filter: Optional[Literal['train', 'validation', 'test']] = None,
                 legacy_polygons: bool = False,
                 max_width: Optional[int] = None,
                 subsampling: Optional[int] = None) -> None:
        """
        Creates a dataset for a polygonal (baseline) transcription model.

        Args:
            normalization: Unicode normalization for gt
            whitespace_normalization: Normalizes unicode whitespace and strips
                                      whitespace.
            skip_empty_lines: Whether to return samples without text.
            reorder: Whether to rearrange code points in "display"/LTR order.
                     Set to L|R to change the default text direction.
            im_transforms: Function taking an PIL.Image and returning a tensor
                           suitable for forward passes.
            augmentation: Enables augmentation.
            legacy_polygons: Deprecated and ignored. The legacy polygon
                             extractor has been removed.
            max_width: Maximum sample width after transformation. Wider
                       samples are treated as invalid and resampled.
            subsampling: Width subsampling factor of the network. Samples
                         whose encoded target cannot be CTC-aligned within
                         the subsampled width are treated as invalid and
                         resampled.
        """
        self._images: Union[list[Image.Image], list[torch.Tensor]] = []
        self._gt: list[str] = []
        self.alphabet: Counter = Counter()
        self.text_transforms: list[Callable[[str], str]] = []
        self.transforms = im_transforms
        self.aug = None
        self.skip_empty_lines = skip_empty_lines
        self.split_filter = split_filter
        self.failed_samples = set()
        if legacy_polygons:
            warnings.warn('The `legacy_polygons` argument of `PolygonGTDataset` is deprecated, ignored, and will be removed with kraken 8.',
                          DeprecationWarning)
        self.max_width = max_width
        self.subsampling = subsampling

        self.seg_type = 'baselines'
        # built text transformations
        if normalization:
            self.text_transforms.append(partial(F_t.text_normalize, normalization=normalization))
        if whitespace_normalization:
            self.text_transforms.append(F_t.text_whitespace_normalize)
        if reorder:
            if reorder in ('L', 'R'):
                self.text_transforms.append(partial(F_t.text_reorder, base_dir=reorder))
            else:
                self.text_transforms.append(F_t.text_reorder)
        if augmentation:
            self.aug = DefaultAugmenter()

        self._im_mode = mp.Value(c_char, b'1')

    def add(self,
            line: Optional[BaselineLine] = None,
            page: Optional[Segmentation] = None):
        """
        Adds an individual line or all lines on a page to the dataset.

        Args:
            line: BaselineLine container object of a line.
            page: Segmentation container object for a page.
        """
        if line:
            self.add_line(line)
        if page:
            self.add_page(page)
        if not (line or page):
            raise ValueError('Neither line nor page data provided in dataset builder')

    def add_page(self, page: Segmentation):
        """
        Adds all lines on a page to the dataset.

        Invalid lines will be skipped and a warning will be printed.

        Args:
            page: Segmentation container object for a page.
        """
        if page.type != 'baselines':
            raise ValueError(f'Invalid segmentation of type {page.type} (expected "baselines")')
        for line in page.lines:
            try:
                self.add_line(dataclasses.replace(line, imagename=page.imagename))
            except ValueError as e:
                logger.warning(e)

    def add_line(self, line: BaselineLine):
        """
        Adds a line to the dataset.

        Args:
            line: BaselineLine container object for a line.

        Raises:
            ValueError if the transcription of the line is empty after
            transformation or either baseline or bounding polygon are missing.
        """
        if line.type != 'baselines':
            raise ValueError(f'Invalid line of type {line.type} (expected "baselines")')
        if not _matches_split(line.split, self.split_filter):
            return

        text = line.text or ''
        for func in self.text_transforms:
            text = func(text)
        if not text and self.skip_empty_lines:
            raise ValueError(f'Text line "{line.text}" is empty after transformations')
        if not line.baseline:
            raise ValueError('No baseline given for line')
        if not line.boundary:
            raise ValueError('No boundary given for line')

        self._images.append((line.imagename, line.baseline, line.boundary))
        self._gt.append(text)
        self.alphabet.update(text)

    def encode(self, codec: Optional[PytorchCodec] = None) -> None:
        """
        Adds a codec to the dataset and encodes all text lines.

        Has to be run before sampling from the dataset.
        """
        if codec:
            self.codec = codec
        else:
            self.codec = PytorchCodec(''.join(self.alphabet.keys()))
        self.training_set: list[tuple[Union[Image.Image, torch.Tensor], torch.Tensor]] = []
        for im, gt in zip(self._images, self._gt):
            self.training_set.append((im, self.codec.encode(gt)))

    def no_encode(self) -> None:
        """
        Creates an unencoded dataset.
        """
        self.training_set: list[tuple[Union[Image.Image, torch.Tensor], str]] = []
        for im, gt in zip(self._images, self._gt):
            self.training_set.append((im, gt))

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < -len(self) or index >= len(self):
            raise IndexError(f'Index {index} out of range for dataset of length {len(self)}')
        if index < 0:
            index += len(self)
        while True:
            if len(self.failed_samples) >= len(self):
                raise ValueError(f'All {len(self)} samples in dataset invalid.')
            if index in self.failed_samples:
                index = _pick_valid_index(len(self), self.failed_samples)
            item = self.training_set[index]
            try:
                logger.debug(f'Attempting to load {item[0]}')
                im = item[0][0]
                if not isinstance(im, Image.Image):
                    im = open_image(im)
                im, _ = next(extract_polygons(im,
                                              Segmentation(type='baselines',
                                                           imagename=item[0][0],
                                                           text_direction='horizontal-lr',
                                                           lines=[BaselineLine('id_0',
                                                                               baseline=item[0][1],
                                                                               boundary=item[0][2])],
                                                           script_detection=True,
                                                           regions={},
                                                           line_orders=[])))
                im = self.transforms(im)
                if im.shape[0] == 3:
                    im_mode = b'R'
                elif im.shape[0] == 1:
                    im_mode = b'L'
                else:
                    im_mode = b'R'
                if is_bitonal(im):
                    im_mode = b'1'

                with self._im_mode.get_lock():
                    if im_mode > self._im_mode.value:
                        logger.info(f'Upgrading "im_mode" from {self._im_mode.value} to {im_mode}')
                        self._im_mode.value = im_mode
                if self.aug:
                    im = self.aug(image=im, index=index)

                _check_sample_fit(im, item[1], self.max_width, self.subsampling)
                return {'image': im, 'target': item[1]}
            except Exception:
                self.failed_samples.add(index)
                logger.debug(traceback.format_exc())
                index = _pick_valid_index(len(self), self.failed_samples)
                logger.info(f'Failed. Replacing with sample {index}')

    def __len__(self) -> int:
        return len(self._images)

    @property
    def im_mode(self):
        return {b'1': '1',
                b'L': 'L',
                b'R': 'RGB'}[self._im_mode.value]


class GroundTruthDataset(Dataset):
    """
    Dataset for training a line recognition model.

    All data is cached in memory.
    """
    def __init__(self,
                 normalization: Optional[str] = None,
                 whitespace_normalization: bool = True,
                 skip_empty_lines: bool = True,
                 reorder: Union[bool, str] = True,
                 im_transforms: Callable[[Any], torch.Tensor] = v2.Identity(),
                 augmentation: bool = False,
                 split_filter: Optional[Literal['train', 'validation', 'test']] = None,
                 max_width: Optional[int] = None,
                 subsampling: Optional[int] = None) -> None:
        """
        Reads a list of image-text pairs and creates a ground truth set.

        Args:
            mode: Image color space. Either RGB (color) or L
                  (grayscale/bw). Only L is compatible with vertical
                  scaling/dewarping.
            scale: Target height or (width, height) of dewarped
                   line images. Vertical-only scaling is through
                   CenterLineNormalizer, resizing with Lanczos
                   interpolation. Set to 0 to disable.
            normalization: Unicode normalization for gt
            whitespace_normalization: Normalizes unicode whitespace and
                                      strips whitespace.
            skip_empty_lines: Whether to return samples without text.
            reorder: Whether to rearrange code points in "display"/LTR
                     order. Set to L|R to change the default text
                     direction.
            im_transforms: Function taking an PIL.Image and returning a
                           tensor suitable for forward passes.
            augmentation: Enables augmentation.
            max_width: Maximum sample width after transformation. Wider
                       samples are treated as invalid and resampled.
            subsampling: Width subsampling factor of the network. Samples
                         whose encoded target cannot be CTC-aligned within
                         the subsampled width are treated as invalid and
                         resampled.
        """
        self._images = []  # type:  Union[list[Image], list[torch.Tensor]]
        self._gt = []  # type:  list[str]
        self.alphabet = Counter()  # type: Counter
        self.text_transforms = []  # type: list[Callable[[str], str]]
        self.transforms = im_transforms
        self.skip_empty_lines = skip_empty_lines
        self.split_filter = split_filter
        self.aug = None
        self.failed_samples = set()
        self.max_width = max_width
        self.subsampling = subsampling

        self.seg_type = 'bbox'
        # built text transformations
        if normalization:
            self.text_transforms.append(partial(F_t.text_normalize, normalization=normalization))
        if whitespace_normalization:
            self.text_transforms.append(F_t.text_whitespace_normalize)
        if reorder:
            if reorder in ('L', 'R'):
                self.text_transforms.append(partial(F_t.text_reorder, base_dir=reorder))
            else:
                self.text_transforms.append(F_t.text_reorder)
        if augmentation:
            self.aug = DefaultAugmenter()

        self._im_mode = mp.Value(c_char, b'1')

    def add(self,
            line: Optional[BBoxLine] = None,
            page: Optional[Segmentation] = None):
        """
        Adds an individual line or all lines on a page to the dataset.

        Args:
            line: BBoxLine container object of a line.
            page: Segmentation container object for a page.
        """
        if line:
            self.add_line(line)
        if page:
            self.add_page(page)
        if not (line or page):
            raise ValueError('Neither line nor page data provided in dataset builder')

    def add_page(self, page: Segmentation):
        """
        Adds all lines on a page to the dataset.

        Invalid lines will be skipped and a warning will be printed.

        Args:
            page: Segmentation container object for a page.
        """
        if page.type != 'bbox':
            raise ValueError(f'Invalid segmentation of type {page.type} (expected "bbox")')
        for line in page.lines:
            try:
                self.add_line(dataclasses.replace(line, imagename=page.imagename))
            except ValueError as e:
                logger.warning(e)

    def add_line(self, line: BBoxLine):
        """
        Adds a line to the dataset.

        Args:
            line: BBoxLine container object for a line.

        Raises:
            ValueError if the transcription of the line is empty after
            transformation or either baseline or bounding polygon are missing.
        """
        if line.type != 'bbox':
            raise ValueError(f'Invalid line of type {line.type} (expected "bbox")')
        if not _matches_split(line.split, self.split_filter):
            return

        text = line.text or ''
        for func in self.text_transforms:
            text = func(text)
        if not text and self.skip_empty_lines:
            raise ValueError(f'Text line "{line.text}" is empty after transformations')
        if not line.bbox:
            raise ValueError('No bounding box given for line')

        self._images.append((line.imagename, line.bbox))
        self._gt.append(text)
        self.alphabet.update(text)

    def encode(self, codec: Optional[PytorchCodec] = None) -> None:
        """
        Adds a codec to the dataset and encodes all text lines.

        Has to be run before sampling from the dataset.
        """
        if codec:
            self.codec = codec
        else:
            self.codec = PytorchCodec(''.join(self.alphabet.keys()))
        self.training_set: list[tuple[Union[Image.Image, torch.Tensor], torch.Tensor]] = []
        for im, gt in zip(self._images, self._gt):
            self.training_set.append((im, self.codec.encode(gt)))

    def no_encode(self) -> None:
        """
        Creates an unencoded dataset.
        """
        self.training_set: list[tuple[Union[Image.Image, torch.Tensor], str]] = []
        for im, gt in zip(self._images, self._gt):
            self.training_set.append((im, gt))

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < -len(self) or index >= len(self):
            raise IndexError(f'Index {index} out of range for dataset of length {len(self)}')
        if index < 0:
            index += len(self)
        while True:
            if len(self.failed_samples) >= len(self):
                raise ValueError(f'All {len(self)} samples in dataset invalid.')
            if index in self.failed_samples:
                index = _pick_valid_index(len(self), self.failed_samples)
            item = self.training_set[index]
            try:
                logger.debug(f'Attempting to load {item[0]}')
                im, bbox = item[0]
                xmin, ymin, xmax, ymax = bbox
                im = open_image(im)
                im = im.crop((xmin, ymin, xmax, ymax))
                im = self.transforms(im)
                if im.shape[0] == 3:
                    im_mode = b'R'
                elif im.shape[0] == 1:
                    im_mode = b'L'
                else:
                    im_mode = b'R'
                if is_bitonal(im):
                    im_mode = b'1'
                with self._im_mode.get_lock():
                    if im_mode > self._im_mode.value:
                        logger.info(f'Upgrading "im_mode" from {self._im_mode.value} to {im_mode}')
                        self._im_mode.value = im_mode
                if self.aug:
                    im = self.aug(image=im, index=index)
                _check_sample_fit(im, item[1], self.max_width, self.subsampling)
                return {'image': im, 'target': item[1]}
            except Exception:
                self.failed_samples.add(index)
                logger.debug(traceback.format_exc())
                index = _pick_valid_index(len(self), self.failed_samples)
                logger.info(f'Failed. Replacing with sample {index}')

    def __len__(self) -> int:
        return len(self._images)

    @property
    def im_mode(self):
        return {b'1': '1',
                b'L': 'L',
                b'R': 'RGB'}[self._im_mode.value]
