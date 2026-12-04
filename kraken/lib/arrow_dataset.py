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
Arrow IPC format dataset builders.
"""
__all__ = ['build_binary_dataset']

import io
import json
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Callable, Optional, Union

import numpy as np
import pyarrow as pa
from PIL import Image, UnidentifiedImageError

from kraken.containers import Segmentation
from kraken.lib import functional_im_transforms as F_t
from kraken.lib.exceptions import KrakenInputException
from kraken.lib.segmentation import extract_polygons
from kraken.lib.util import is_bitonal, make_printable, open_image
from kraken.lib.xml import XMLPage

if TYPE_CHECKING:
    from os import PathLike

import logging

logger = logging.getLogger(__name__)


def _extract_line(xml_record, skip_empty_lines: bool = True):
    lines = []
    try:
        im = open_image(xml_record.imagename)
        if is_bitonal(im):
            im = im.convert('1')
    except (OSError, FileNotFoundError, UnidentifiedImageError) as err:
        logger.warning(f'Error loading image {xml_record.imagename}: {err}')
        return lines, None
    for idx, rec in enumerate(xml_record.lines):
        seg = Segmentation(text_direction='horizontal-lr',
                           imagename=xml_record.imagename,
                           type=xml_record.type,
                           lines=[rec],
                           regions=None,
                           script_detection=False,
                           line_orders=[])
        try:
            line_im, line = next(extract_polygons(im, seg))
        except KrakenInputException:
            logger.warning(f'Invalid line {idx} in {xml_record.imagename}')
            continue
        except Exception as e:
            logger.warning(f'Unexpected exception {e} from line {idx} in {xml_record.imagename}')
            continue
        if not line.text and skip_empty_lines:
            continue
        fp = io.BytesIO()
        line_im.save(fp, format='png')
        lines.append((line.split, {'text': line.text, 'im': fp.getvalue(), 'language': line.language}))
    return lines, im.mode


def _extract_path_line(xml_record, skip_empty_lines: bool = True):
    try:
        im = open_image(xml_record['image'])
    except (FileNotFoundError, UnidentifiedImageError) as err:
        logger.warning(f'Error loading image {xml_record["image"]}: {err}')
        return [], None
    if not xml_record['lines'][0]['text'] and skip_empty_lines:
        return [], None
    if is_bitonal(im):
        im = im.convert('1')
    fp = io.BytesIO()
    im.save(fp, format='png')
    line = {'text': xml_record['lines'][0]['text'], 'im': fp.getvalue(), 'language': None}
    return [(None, line)], im.mode


def parse_path(path: Union[str, 'PathLike'],
               suffix: str = '.gt.txt',
               split=F_t.default_split,
               skip_empty_lines: bool = True):
    with open(F_t.suffix_split(path, split=split, suffix=suffix), 'r', encoding='utf-8') as fp:
        gt = fp.read().strip('\n\r')
        if not gt and skip_empty_lines:
            raise KrakenInputException(f'No text for ground truth line {path}.')

    return {'image': path, 'lines': [{'text': gt}]}


class _SerialExecutor:
    """
    In-process stand-in for a ProcessPoolExecutor.
    """
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def map(fn, iterable):
        return map(fn, iterable)


def build_binary_dataset(files: Optional[list[Union[str, 'PathLike', 'Segmentation']]] = None,
                         output_file: Union[str, 'PathLike'] = None,
                         format_type: Literal['xml', 'alto', 'page', None] = 'xml',
                         num_workers: int = 0,
                         ignore_splits: Optional[bool] = None,
                         random_split: Optional[tuple[float, float, float]] = None,
                         xml_split: bool = False,
                         linetype: Optional[Literal['baselines', 'bbox']] = None,
                         force_type: Optional[Literal['kraken_recognition_bbox', 'kraken_recognition_baseline']] = None,
                         recordbatch_size: int = 100,
                         skip_empty_lines: bool = True,
                         callback: Callable[[int, int], None] = lambda chunk, lines: None,
                         legacy_polygons: bool = False) -> list[Path]:
    """
    Parses XML files and dumps the baseline-style line images and text into a
    binary dataset.

    Args:
        files: list of XML input files or Segmentation container objects.
        output_file: Path to the output file.
        format_type: One of `xml`, `alto`, `page`, `path`, or None. In `None`
                     mode, the files argument is expected to be a list of
                     `kraken.containers.Segmentation` objects.
        num_workers: Number of workers for parallelized extraction of line
                     images. Set to `0` to disable parallelism.
        ignore_splits: Switch to disable serialization of the explicit
                       train/validation/test splits contained in the source
                       files.
        random_split: Serializes a random split into the dataset with the
                       proportions (train, val, test).
        xml_split: Compiles explicit XML line splits into separate
                   `{stem}_{split}{suffix}` Arrow shard files (`train`,
                   `validation`, `test`). Untagged lines and lines with
                   unknown split values are placed into `train`.
        linetype: Type of line data to extract from `xml`, `alto`, or `page`
                  sources. `baselines` extracts polygon-dewarped line images
                  (the default), `bbox` extracts plain axis-aligned bounding
                  box crops. Has no effect on `path` (always `bbox`) or
                  pre-parsed `Segmentation` input.
        force_type: Forces the dataset type recorded in the output file's
                    metadata, without changing how lines are extracted. Can be
                    used e.g. to relabel a `path`-derived (line strip) dataset
                    as `kraken_recognition_baseline` to disable centerline
                    normalization during training. To change how lines are
                    actually extracted from `xml`/`alto`/`page` sources, use
                    `linetype` instead.
        recordbatch_size: Minimum number of records per RecordBatch written to
                          the output file. Larger batches require more
                          transient memory but slightly improve reading
                          performance.
        skip_empty_lines: Do not compile empty text lines into the dataset.
        callback: Function called every time a new recordbatch is flushed into
                  the Arrow IPC file.
        legacy_polygons: Deprecated and ignored. The legacy polygon
                         extractor has been removed.
    """
    if legacy_polygons:
        warnings.warn('The `legacy_polygons` argument of `build_binary_dataset` is deprecated, ignored, and will be removed with kraken 8.',
                      DeprecationWarning)
    if ignore_splits is not None:
        warnings.warn('The `ignore_splits` argument of `build_binary_dataset` is deprecated, ignored, and will be removed with kraken 8.',
                      DeprecationWarning)

    logger.info('Parsing XML files')
    extract_fn = partial(_extract_line, skip_empty_lines=skip_empty_lines)
    parse_fn = None
    effective_linetype = None
    if format_type in ['xml', 'alto', 'page']:
        effective_linetype = linetype or 'baselines'
        parse_fn = partial(XMLPage, linetype=effective_linetype)
    elif format_type == 'path':
        if xml_split:
            raise ValueError('`xml_split` cannot be used with `path` format_type.')
        if ignore_splits is False:
            logger.warning('ignore_splits is False and format_type is path. Will not serialize splits.')
        parse_fn = partial(parse_path, skip_empty_lines=skip_empty_lines)
        extract_fn = partial(_extract_path_line, skip_empty_lines=skip_empty_lines)
    elif format_type is None:
        pass
    else:
        raise ValueError(f'invalid format {format_type} for parse_(xml,alto,page,path)')

    if force_type and force_type not in ['kraken_recognition_baseline', 'kraken_recognition_bbox']:
        raise ValueError(f'force_type set to invalid value {force_type}')

    docs = []
    if parse_fn:
        for doc in files:
            try:
                data = parse_fn(doc)
                if format_type in ['xml', 'alto', 'page']:
                    data = data.to_container()
            except (FileNotFoundError, KrakenInputException, ValueError):
                logger.warning(f'Invalid input file {doc}')
                continue
            try:
                if format_type in ['xml', 'alto', 'page']:
                    imagename = data.imagename
                else:
                    imagename = data['image']
                with open(imagename, 'rb') as fp:
                    Image.open(fp)
            except (FileNotFoundError, UnidentifiedImageError) as e:
                logger.warning(f'Could not open file {e.filename} in {doc}')
                continue
            docs.append(data)
        logger.info(f'Parsed {len(docs)} files.')
    else:
        docs = files.copy()
        logger.info(f'Got {len(docs)} preparsed files.')

    num_lines = 0
    for doc in docs:
        if format_type in ['xml', 'alto', 'page', None]:
            lines = doc.lines
        elif format_type == 'path':
            lines = doc['lines']
        num_lines += len(lines)

    callback(0, num_lines)

    if format_type == 'path':
        natural_type = 'kraken_recognition_bbox'
    elif format_type in ['xml', 'alto', 'page']:
        natural_type = 'kraken_recognition_baseline' if effective_linetype == 'baselines' else 'kraken_recognition_bbox'
    else:
        natural_type = 'kraken_recognition_baseline'

    if force_type and force_type != natural_type:
        logger.warning(f'Forcing dataset type to {force_type} while the line data '
                       f'extracted is of type {natural_type}. The recorded metadata '
                       'will not match the actual line image content.')
    ds_type = force_type or natural_type

    def _new_metadata():
        return {'lines': {'type': ds_type,
                          'alphabet': Counter(),
                          'text_type': 'raw',
                          'image_type': 'raw',
                          'splits': ['train', 'eval', 'test'],
                          'im_mode': '1',
                          'legacy_polygons': False,
                          'languages': Counter(),
                          'counts': Counter({'all': 0,
                                             'train': 0,
                                             'validation': 0,
                                             'test': 0}),
                          }
                }

    ty = pa.struct([('text', pa.string()), ('im', pa.binary()), ('language', pa.list_(pa.string()))])
    schema = pa.schema([('lines', ty), ('train', pa.bool_()), ('validation', pa.bool_()), ('test', pa.bool_())])

    def _make_record_batch(line_cache, shard_meta):
        for line in line_cache:
            if line.get('language'):
                shard_meta['lines']['languages'].update(line['language'])
        ar = pa.array(line_cache, type=ty)
        if random_split and not xml_split:
            indices = np.random.choice(4, len(line_cache), p=(0.0,) + random_split)
        else:
            indices = np.zeros(len(line_cache))
        tr_ind = np.zeros(len(line_cache), dtype=bool)
        tr_ind[indices == 1] = True
        val_ind = np.zeros(len(line_cache), dtype=bool)
        val_ind[indices == 2] = True
        test_ind = np.zeros(len(line_cache), dtype=bool)
        test_ind[indices == 3] = True

        train_mask = pa.array(tr_ind)
        val_mask = pa.array(val_ind)
        test_mask = pa.array(test_ind)
        rbatch = pa.RecordBatch.from_arrays([ar, train_mask, val_mask, test_mask], schema=schema)
        return rbatch, (len(line_cache), int(sum(indices == 1)), int(sum(indices == 2)), int(sum(indices == 3)))

    out_path = Path(output_file)
    if xml_split:
        shard_targets = {s: out_path.with_name(f'{out_path.stem}_{s}{out_path.suffix}')
                         for s in ('train', 'validation', 'test')}
    else:
        shard_targets = {'all': out_path}

    shard_caches = {s: [] for s in shard_targets}
    shard_metas = {s: _new_metadata() for s in shard_targets}

    logger.info('Writing lines to temporary file.')
    if num_workers and num_workers > 1:
        logger.info(f'Spinning up processing pool with {num_workers} workers.')
        executor = ProcessPoolExecutor(num_workers)
    else:
        executor = _SerialExecutor()

    _mode_rank = {'1': 0, 'L': 1}
    written_paths: list[Path] = []

    with tempfile.TemporaryDirectory() as tmp_output_dir, executor:
        tmp_files = {s: f'{tmp_output_dir}/{s}.arrow' for s in shard_targets}
        sinks = {}
        writers = {}
        try:
            if not xml_split:
                sinks['all'] = pa.OSFile(tmp_files['all'], 'wb')
                writers['all'] = pa.ipc.new_file(sinks['all'], schema)

            def _flush_shard(shard_key):
                cache = shard_caches[shard_key]
                meta = shard_metas[shard_key]
                if shard_key not in writers:
                    sinks[shard_key] = pa.OSFile(tmp_files[shard_key], 'wb')
                    writers[shard_key] = pa.ipc.new_file(sinks[shard_key], schema)
                logger.info(f'Flushing {len(cache)} lines into {tmp_files[shard_key]}.')
                rbatch, counts = _make_record_batch(cache, meta)
                meta['lines']['counts'].update({'all': counts[0],
                                                'train': counts[1],
                                                'validation': counts[2],
                                                'test': counts[3]})
                writers[shard_key].write(rbatch)
                callback(len(cache), num_lines)
                cache.clear()

            for page_lines, im_mode in executor.map(extract_fn, docs):
                if not page_lines:
                    continue
                touched_shards = set()
                for line_split, line in page_lines:
                    if not xml_split:
                        shard_key = 'all'
                    elif line_split in ('validation', 'test'):
                        shard_key = line_split
                    else:
                        if line_split not in (None, 'train'):
                            logger.warning(f'Unknown split "{line_split}" encountered; assigning line to "train" split.')
                        shard_key = 'train'
                    if line['text']:
                        shard_metas[shard_key]['lines']['alphabet'].update(line['text'])
                    shard_caches[shard_key].append(line)
                    touched_shards.add(shard_key)

                for shard_key in touched_shards:
                    meta = shard_metas[shard_key]
                    if _mode_rank.get(im_mode, 2) > _mode_rank.get(meta['lines']['im_mode'], 2):
                        meta['lines']['im_mode'] = im_mode if im_mode in ('1', 'L') else 'RGB'
                    if len(shard_caches[shard_key]) >= recordbatch_size:
                        _flush_shard(shard_key)

            for shard_key in shard_targets:
                if shard_caches[shard_key]:
                    _flush_shard(shard_key)
        finally:
            for w in writers.values():
                w.close()
            for s in sinks.values():
                s.close()

        for shard_key, target_path in shard_targets.items():
            if shard_key not in writers:
                continue
            meta = shard_metas[shard_key]
            logger.info(f'Assembling dataset alphabet ({shard_key}).')
            for k, v in sorted(meta['lines']['alphabet'].items(), key=lambda x: x[1], reverse=True):
                char = make_printable(k)
                if char == k:
                    char = '\t' + char
                logger.info(f'{char}\t{v}')

            logger.info('Dataset metadata')
            logger.info(f"type: {meta['lines']['type']}\n"
                        f"text_type: {meta['lines']['text_type']}\n"
                        f"image_type: {meta['lines']['image_type']}\n"
                        f"splits: {meta['lines']['splits']}\n"
                        f"im_mode: {meta['lines']['im_mode']}\n"
                        f"legacy_polygons: {meta['lines']['legacy_polygons']}\n"
                        f"lines: {meta['lines']['counts']}\n")

            with pa.memory_map(tmp_files[shard_key], 'rb') as source:
                logger.info(f'Rewriting output ({target_path}) to update metadata.')
                ds = pa.ipc.open_file(source).read_all()
                meta['lines']['counts'] = dict(meta['lines']['counts'])
                meta['lines'] = json.dumps(meta['lines'])
                shard_schema = schema.with_metadata(meta)
                with pa.OSFile(str(target_path), 'wb') as sink:
                    with pa.ipc.new_file(sink, shard_schema) as writer:
                        writer.write(ds)
            written_paths.append(target_path)

    return written_paths
