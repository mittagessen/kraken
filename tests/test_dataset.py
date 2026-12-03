# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from PIL import Image
import torch
from pytest import raises

from kraken.containers import BaselineLine, BBoxLine, Segmentation
from kraken.lib import xml
from kraken.lib.dataset import BaselineSet, GroundTruthDataset, ImageInputTransforms, PolygonGTDataset
from kraken.lib.exceptions import KrakenInputException
from kraken.lib.util import is_bitonal

thisfile = Path(__file__).resolve().parent
resources = thisfile / 'resources'


def check_output(self, config, im, output_tensor):
    if config['height'] != 0:
        self.assertEqual(config['height'], output_tensor.shape[1])
    if config['width'] != 0:
        self.assertEqual(config['width'], output_tensor.shape[2])
    if config['force_binarization'] or is_bitonal(im):
        self.assertEqual(len(output_tensor.int().unique()), 2)
    if config['channels'] == 3:
        self.assertEqual(output_tensor.shape[0], 3)


class TestBaselineSet(unittest.TestCase):
    """
    Tests for the BaselineSet segmentation dataset class
    """
    @classmethod
    def setUpClass(cls):
        cls.doc = xml.XMLPage(resources / '170025120000003,0074.xml').to_container()
        cls.transforms = ImageInputTransforms(batch=1,
                                              height=200,
                                              width=100,
                                              channels=1,
                                              pad=0)

    def test_baselineset_simple_xml(self):
        """
        Tests simple BaselineSet instantiation with all baseline and region types.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$tip': 4, '$par': 5},
            'regions': {'$pag': 6, '$pac': 7, '$tip': 8, '$par': 9},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 10)
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_filter_baselines(self):
        """
        Test that only baselines present in class_mapping are included.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$tip': 2, '$par': 3},
            'regions': {'$pag': 4, '$pac': 5, '$tip': 6, '$par': 7},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 8)
        self.assertEqual(set(ds.class_mapping['baselines'].keys()), {'$tip', '$par'})
        self.assertNotIn('$pac', ds.class_mapping['baselines'])
        self.assertNotIn('$pag', ds.class_mapping['baselines'])
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_filter_regions(self):
        """
        Test that only regions present in class_mapping are included.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$tip': 4, '$par': 5},
            'regions': {'$pag': 6, '$pac': 7},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 8)
        self.assertEqual(set(ds.class_mapping['regions'].keys()), {'$pag', '$pac'})
        self.assertNotIn('$par', ds.class_mapping['regions'])
        self.assertNotIn('$tip', ds.class_mapping['regions'])
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_merge_baselines(self):
        """
        Test baseline merging via duplicate index values in class_mapping.
        """
        # $par and $tip share index 4 (merged), $pag=2, $pac=3
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$par': 4, '$tip': 4},
            'regions': {'$pag': 5, '$pac': 6, '$tip': 7, '$par': 8},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 9)
        # merged baselines should have 17 ($par) + 1 ($tip) = 18 lines at index 4
        self.assertEqual(len(sample['baselines'][4]), 18)
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_merge_and_filter_baselines(self):
        """
        Test merging and filtering baselines simultaneously.
        """
        # only $tip and $pac in mapping, both merged to index 2
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$tip': 2, '$pac': 2},
            'regions': {'$pag': 3, '$pac': 4, '$tip': 5, '$par': 6},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 7)
        # merged baselines: $tip (1) + $pac (25) = 26 lines at index 2
        self.assertEqual(len(sample['baselines'][2]), 26)
        self.assertNotIn('$par', ds.class_mapping['baselines'])
        self.assertNotIn('$pag', ds.class_mapping['baselines'])
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_replace_class_mapping(self):
        """
        Test that targets follow a class mapping replaced after adding pages
        (as done when fine-tuning a model with a different label numbering).
        """
        ds = BaselineSet(class_mapping={'aux': {'_start_separator': 0, '_end_separator': 1},
                                        'baselines': {'$par': 2, '$tip': 3},
                                        'regions': {'$par': 4, '$tip': 5}},
                         im_transforms=self.transforms)
        ds.add(self.doc)
        ds.class_mapping = {'aux': {'_start_separator': 0, '_end_separator': 1},
                            'baselines': {'$tip': 2, '$par': 3},
                            'regions': {'$tip': 4, '$par': 5}}
        sample = ds[0]
        self.assertEqual(len(sample['baselines'][3]), 17)
        self.assertEqual(len(sample['baselines'][2]), 1)
        self.assertGreater(sample['target'][3].sum(), sample['target'][2].sum())
        self.assertGreater(sample['target'][5].sum(), sample['target'][4].sum())

    def test_baselineset_merge_and_filter_regions(self):
        """
        Test merging and filtering regions simultaneously.
        """
        # only $tip and $pac in region mapping, both merged to index 6
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$tip': 4, '$par': 5},
            'regions': {'$tip': 6, '$pac': 6},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)
        ds.add(self.doc)

        sample = ds[0]
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.num_classes, 7)
        # merged regions: $tip (1) + $pac (1) = 2 regions at index 6
        self.assertEqual(len(ds.targets[0]['regions']['$tip']) + len(ds.targets[0]['regions']['$pac']), 2)
        self.assertNotIn('$par', ds.class_mapping['regions'])
        self.assertNotIn('$pag', ds.class_mapping['regions'])
        self.assertEqual(sample['image'].shape, (1, 200, 100))
        self.assertEqual(sample['target'].shape, (ds.num_classes, 200, 100))

    def test_baselineset_canonical_class_mapping_no_merging(self):
        """
        When no classes are merged, canonical_class_mapping equals class_mapping.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$tip': 4, '$par': 5},
            'regions': {'$pag': 6, '$pac': 7, '$tip': 8, '$par': 9},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        self.assertEqual(ds.canonical_class_mapping, class_mapping)

    def test_baselineset_canonical_class_mapping_with_merging(self):
        """
        When classes are merged, canonical mapping keeps only the first by insertion order.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$par': 4, '$tip': 4},
            'regions': {'$pag': 5, '$pac': 6, '$tip': 7, '$par': 7},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        canonical = ds.canonical_class_mapping
        # $par is first at index 4, $tip should be dropped
        self.assertEqual(canonical['baselines'], {'$pag': 2, '$pac': 3, '$par': 4})
        # $tip is first at index 7, $par should be dropped
        self.assertEqual(canonical['regions'], {'$pag': 5, '$pac': 6, '$tip': 7})
        # aux unchanged
        self.assertEqual(canonical['aux'], {'_start_separator': 0, '_end_separator': 1})

    def test_baselineset_merged_classes_empty(self):
        """
        When no merging, merged_classes sections are all empty dicts.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$tip': 4, '$par': 5},
            'regions': {'$pag': 6, '$pac': 7, '$tip': 8, '$par': 9},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        merged = ds.merged_classes
        self.assertEqual(merged['aux'], {})
        self.assertEqual(merged['baselines'], {})
        self.assertEqual(merged['regions'], {})

    def test_baselineset_merged_classes_with_merging(self):
        """
        Reports correct aliases when classes are merged.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$pag': 2, '$pac': 3, '$par': 4, '$tip': 4},
            'regions': {'$pag': 5, '$pac': 6, '$tip': 7, '$par': 7},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        merged = ds.merged_classes
        # $par is canonical for index 4, $tip is the alias
        self.assertEqual(merged['baselines'], {'$par': ['$tip']})
        # $tip is canonical for index 7, $par is the alias
        self.assertEqual(merged['regions'], {'$tip': ['$par']})
        self.assertEqual(merged['aux'], {})

    def test_baselineset_empty_baselines_and_regions(self):
        """
        Test aux-only class_mapping with empty baselines and regions.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {},
            'regions': {},
        }
        ds = BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)
        ds.add(self.doc)

        self.assertEqual(len(ds), 1)
        self.assertEqual(ds.num_classes, 2)
        self.assertEqual(ds.targets[0]['baselines'], {})
        self.assertEqual(ds.targets[0]['regions'], {})

    def test_baselineset_invalid_class_mapping(self):
        """
        Test that malformed class mappings raise ValueError.
        """
        aux = {'_start_separator': 0, '_end_separator': 1}
        cases = [('missing_aux',
                  {'baselines': {'$par': 2}, 'regions': {'$par': 3}}),
                 ('missing_baselines',
                  {'aux': aux, 'regions': {'$par': 2}}),
                 ('missing_regions',
                  {'aux': aux, 'baselines': {'$par': 2}}),
                 ('missing_start_separator',
                  {'aux': {'_end_separator': 1}, 'baselines': {'$par': 2}, 'regions': {'$par': 3}}),
                 ('missing_end_separator',
                  {'aux': {'_start_separator': 0}, 'baselines': {'$par': 2}, 'regions': {'$par': 3}}),
                 ('negative_value',
                  {'aux': aux, 'baselines': {'$par': -1}, 'regions': {'$par': 2}}),
                 ('non_integer_value',
                  {'aux': aux, 'baselines': {'$par': 2.5}, 'regions': {'$par': 3}})]
        for desc, class_mapping in cases:
            with self.subTest(desc):
                with raises(ValueError):
                    BaselineSet(class_mapping=class_mapping, im_transforms=self.transforms)

    def test_baselineset_nonzero_padding(self):
        """
        Test that BaselineSet.transform produces matching image and target
        shapes when non-zero 2-tuple padding is configured.
        """
        pad_tf = ImageInputTransforms(batch=1, height=200, width=0, channels=1, pad=(12, 8), valid_norm=False)
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$par': 2},
            'regions': {'$par': 3},
        }
        ds = BaselineSet(class_mapping=class_mapping, padding=(12, 8), im_transforms=pad_tf)
        ds.add(self.doc)
        sample = ds[0]
        self.assertEqual(sample['image'].shape[1:], sample['target'].shape[1:])

    def test_baselineset_4tuple_padding(self):
        """
        Test that a (left, top, right, bottom) padding places the target at
        the same offset as the image padding.
        """
        class_mapping = {
            'aux': {'_start_separator': 0, '_end_separator': 1},
            'baselines': {'$par': 2},
            'regions': {'$par': 3},
        }
        pad = (16, 8, 4, 2)
        samples = []
        for padding in (0, pad):
            tf = ImageInputTransforms(batch=1, height=200, width=0, channels=1, pad=padding, valid_norm=False)
            ds = BaselineSet(class_mapping=class_mapping, padding=padding, im_transforms=tf)
            ds.add(self.doc)
            samples.append(ds[0])
        unpadded, padded = samples
        self.assertEqual(padded['image'].shape[1:], padded['target'].shape[1:])
        h, w = padded['target'].shape[1:]
        cropped = padded['target'][:, pad[1]:h - pad[3], pad[0]:w - pad[2]]
        self.assertTrue(torch.equal(cropped, unpadded['target']))


class TestInputTransforms(unittest.TestCase):
    """
    Tests for ImageInputTransforms class
    """

    def setUp(self):
        self.im = Image.open(resources / '000236.png')

        self.simple_inst = {'batch': 1,
                            'height': 48,
                            'width': 0,
                            'channels': 1,
                            'pad': (16, 0),
                            'valid_norm': False,
                            'force_binarization': False}

        self.simple_inst_norm = {'batch': 1,
                                 'height': 48,
                                 'width': 0,
                                 'channels': 1,
                                 'pad': (16, 0),
                                 'valid_norm': True,
                                 'force_binarization': False}

        self.simple_inst_rgb = {'batch': 1,
                                'height': 48,
                                'width': 0,
                                'channels': 3,
                                'pad': (16, 0),
                                'valid_norm': False,
                                'force_binarization': False}

        self.simple_inst_norm_rgb = {'batch': 1,
                                     'height': 48,
                                     'width': 0,
                                     'channels': 3,
                                     'pad': (16, 0),
                                     'valid_norm': True,
                                     'force_binarization': False}

        self.channel_height_inst = {'batch': 1,
                                    'height': 1,
                                    'width': 0,
                                    'channels': 72,
                                    'pad': (16, 0),
                                    'valid_norm': False,
                                    'force_binarization': False}

        self.invalid_channels = {'batch': 1,
                                 'height': 48,
                                 'width': 0,
                                 'channels': 4,
                                 'pad': (16, 0),
                                 'valid_norm': False,
                                 'force_binarization': False}

    def test_imageinputtransforms(self):
        """
        ImageInputTransforms instantiation over channel/centerline
        normalization configurations.
        """
        cases = [('simple', self.simple_inst, False),
                 ('simple_rgb', self.simple_inst_rgb, False),
                 ('norm_rgb', self.simple_inst_norm_rgb, False),
                 ('simple_norm', self.simple_inst_norm, True)]
        for desc, config, centerline_norm in cases:
            with self.subTest(desc):
                tf = ImageInputTransforms(**config)
                for k, v in config.items():
                    self.assertEqual(getattr(tf, k), v)
                self.assertEqual(tf.centerline_norm, centerline_norm)
                check_output(self, config, self.im, tf(self.im))

    def test_imageinputtransforms_channel_height(self):
        """
        ImageInputTransforms with height in channel dimension
        """
        tf = ImageInputTransforms(**self.channel_height_inst)
        for k, v in self.channel_height_inst.items():
            if k == 'channels':
                self.assertEqual(1, tf.channels)
            elif k == 'height':
                self.assertEqual(self.channel_height_inst['channels'], tf.height)
            else:
                self.assertEqual(getattr(tf, k), v)
        self.assertFalse(tf.centerline_norm)
        out = tf(self.im)
        # In channel-height mode the target height is moved into the channel
        # dimension, resulting in a Cx1xW tensor.
        self.assertEqual(self.channel_height_inst['channels'], out.shape[0])
        self.assertEqual(self.channel_height_inst['height'], out.shape[1])
        check_output(self, self.channel_height_inst, self.im, out)

        # Updating valid_norm or force_binarization must keep Cx1xW channel-height layout
        tf.valid_norm = True
        out_rebuilt = tf(self.im)
        self.assertEqual(self.channel_height_inst['channels'], out_rebuilt.shape[0])
        self.assertEqual(self.channel_height_inst['height'], out_rebuilt.shape[1])

    def test_xml_split_filter_recognition_datasets(self):
        """
        Tests split_filter on PolygonGTDataset and GroundTruthDataset,
        including untagged and unknown-split lines falling back to train.
        """
        bl_page = Segmentation(type='baselines',
                               imagename='foo.png',
                               text_direction='horizontal-lr',
                               script_detection=False,
                               lines=[BaselineLine(id='1', baseline=[(0, 10), (50, 10)],
                                                   boundary=[(0, 0), (50, 0), (50, 20), (0, 20)],
                                                   text='train_txt', split='train'),
                                      BaselineLine(id='2', baseline=[(0, 30), (50, 30)],
                                                   boundary=[(0, 20), (50, 20), (50, 40), (0, 40)],
                                                   text='val_txt', split='validation'),
                                      BaselineLine(id='3', baseline=[(0, 50), (50, 50)],
                                                   boundary=[(0, 40), (50, 40), (50, 60), (0, 60)],
                                                   text='unsplit', split=None),
                                      BaselineLine(id='4', baseline=[(0, 70), (50, 70)],
                                                   boundary=[(0, 60), (50, 60), (50, 80), (0, 80)],
                                                   text='unknown_split', split='dev')])
        bl_train = PolygonGTDataset(split_filter='train')
        with self.assertLogs('kraken.lib.dataset.recognition', level='WARNING') as cm:
            bl_train.add(page=bl_page)
        self.assertTrue(any('Unknown split "dev"' in msg for msg in cm.output))
        self.assertEqual(bl_train._gt, ['train_txt', 'unsplit', 'unknown_split'])

        bl_val = PolygonGTDataset(split_filter='validation')
        bl_val.add(page=bl_page)
        self.assertEqual(bl_val._gt, ['val_txt'])

        box_page = Segmentation(type='bbox',
                                imagename='foo.png',
                                text_direction='horizontal-lr',
                                script_detection=False,
                                lines=[BBoxLine(id='1', bbox=(0, 0, 50, 20), text='train_box', split='train'),
                                       BBoxLine(id='2', bbox=(0, 20, 50, 40), text='test_box', split='test')])
        box_test = GroundTruthDataset(split_filter='test')
        box_test.add(page=box_page)
        self.assertEqual(len(box_test), 1)
        self.assertEqual(box_test._gt, ['test_box'])

    def test_imageinputtransforms_invalid_channels(self):
        """
        ImageInputTransforms instantiation with invalid number of channels
        """
        with raises(KrakenInputException):
            ImageInputTransforms(**self.invalid_channels)
