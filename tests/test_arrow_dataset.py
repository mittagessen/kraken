# -*- coding: utf-8 -*-

import copy
import json
import warnings
import unittest
import tempfile
import pyarrow as pa

from pathlib import Path
from pytest import fixture, raises

from kraken.lib import xml
from kraken.lib.arrow_dataset import build_binary_dataset
from kraken.lib.dataset import ArrowIPCRecognitionDataset

thisfile = Path(__file__).resolve().parent
resources = thisfile / 'resources'


def _validate_ds(self, path, num_lines, num_empty_lines, ds_type):
    with pa.memory_map(str(path), 'rb') as source:
        ds_table = pa.ipc.open_file(source).read_all()
        raw_metadata = ds_table.schema.metadata
        if not raw_metadata or b'lines' not in raw_metadata:
            raise ValueError(f'{path} does not contain a valid metadata record.')
        metadata = json.loads(raw_metadata[b'lines'])
    self.assertEqual(metadata['type'],
                     ds_type,
                     f'Unexpected dataset type (expected: {ds_type}, found: {metadata["type"]}')
    self.assertEqual(metadata['counts']['all'],
                     num_lines,
                     'Unexpected number of lines in dataset metadata '
                     f'(expected: {num_lines}, found: {metadata["counts"]["all"]}')
    self.assertEqual(len(ds_table),
                     num_lines,
                     'Unexpected number of rows in arrow table '
                     f'(expected: {num_lines}, found: {metadata["counts"]["all"]}')

    real_empty_lines = len([line for line in ds_table.column('lines') if not str(line[0])])
    self.assertEqual(real_empty_lines,
                     num_empty_lines,
                     'Unexpected number of empty lines in dataset '
                     f'(expected: {num_empty_lines}, found: {real_empty_lines}')


class TestKrakenArrowCompilation(unittest.TestCase):
    """
    Tests for binary datasets
    """
    def setUp(self):
        self.xml = resources / '170025120000003,0074-lite.xml'
        self.seg = xml.XMLPage(self.xml).to_container()
        self.box_lines = [resources / '000236.png']

    def test_build_path_dataset(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=4 * self.box_lines,
                                 output_file=tmp_file.name,
                                 format_type='path')
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_bbox')

    def test_build_xml_dataset(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=[self.xml],
                                 output_file=tmp_file.name,
                                 format_type='xml')
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_baseline')

    def test_build_xml_bbox_dataset(self):
        """
        `--linetype bbox` actually extracts bounding-box crops from XML
        sources (not just relabeling baseline-extracted data).
        """
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=[self.xml],
                                 output_file=tmp_file.name,
                                 format_type='xml',
                                 linetype='bbox')
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_bbox')

    def test_build_seg_dataset(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=[self.seg],
                                 output_file=tmp_file.name,
                                 format_type=None)
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_baseline')

    def test_forced_type_dataset(self):
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=4 * self.box_lines,
                                 output_file=tmp_file.name,
                                 format_type='path',
                                 force_type='kraken_recognition_baseline')
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_baseline')

    def test_build_empty_dataset(self):
        """
        Test that empty lines are retained in compiled dataset.
        """
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=[self.xml],
                                 output_file=tmp_file.name,
                                 format_type='xml',
                                 skip_empty_lines=False)
            _validate_ds(self, tmp_file.name, 5, 1, 'kraken_recognition_baseline')

    def test_force_type_mismatch_warning(self):
        """
        Forcing a dataset type that contradicts the actually extracted line
        type logs a warning.
        """
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=[self.xml],
                                 output_file=tmp_file.name,
                                 format_type='xml',
                                 linetype='bbox',
                                 force_type='kraken_recognition_baseline')
            _validate_ds(self, tmp_file.name, 4, 0, 'kraken_recognition_baseline')
        mismatch_warnings = [r for r in self.caplog.records
                             if r.levelname == 'WARNING' and 'Forcing dataset type' in r.message]
        self.assertEqual(len(mismatch_warnings), 1)

    @fixture(autouse=True)
    def caplog_fixture(self, caplog):
        # make pytest caplog fixture available
        self.caplog = caplog

    def test_build_image_error(self):
        """
        Test that image load errors are handled.
        """
        # change resource path so it will not resolve
        bad_box_lines = [path.with_name(f"bogus_{path.stem}") for path in self.box_lines]
        with tempfile.NamedTemporaryFile() as tmp_file:
            build_binary_dataset(files=bad_box_lines,
                                 output_file=tmp_file.name,
                                 format_type='xml')
            # expect zero resulting lines due to image load error
            _validate_ds(self, tmp_file.name, 0, 0, 'kraken_recognition_baseline')
        # expect one warning naming the invalid input file
        invalid_warnings = [r for r in self.caplog.records
                            if r.levelname == 'WARNING'
                            and f'Invalid input file {bad_box_lines[0]}' in r.message]
        assert len(invalid_warnings) == 1

    def test_build_xml_split_shards(self):
        """
        Tests compiling XML/Segmentation splits into separate Arrow shard
        files, routing untagged and unknown-split lines (with a warning) into
        the train shard and omitting empty split shards.
        """
        seg = copy.deepcopy(self.seg)
        # 4 non-empty lines in 170025120000003,0074-lite.xml: assign splits
        non_empty = [ln for ln in seg.lines if ln.text]
        self.assertEqual(len(non_empty), 4)
        non_empty[0].split = 'train'
        non_empty[1].split = None
        non_empty[2].split = 'dev'
        non_empty[3].split = 'validation'

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / 'ds.arrow'
            written = build_binary_dataset(files=[seg],
                                           output_file=base,
                                           format_type=None,
                                           xml_split=True)
            train_shard = Path(tmpdir) / 'ds_train.arrow'
            val_shard = Path(tmpdir) / 'ds_validation.arrow'
            test_shard = Path(tmpdir) / 'ds_test.arrow'
            self.assertEqual(written, [train_shard, val_shard])
            self.assertFalse(test_shard.exists())
            _validate_ds(self, train_shard, 3, 0, 'kraken_recognition_baseline')
            _validate_ds(self, val_shard, 1, 0, 'kraken_recognition_baseline')
            unknown_warnings = [r for r in self.caplog.records
                                if r.levelname == 'WARNING' and 'Unknown split "dev"' in r.message]
            self.assertEqual(len(unknown_warnings), 1)
