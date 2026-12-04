# -*- coding: utf-8 -*-
"""
Tests for the new task-based inference API (kraken.tasks).

These tests cover RecognitionTaskModel, SegmentationTaskModel, and
ForcedAlignmentTaskModel which are the replacements for the deprecated
rpred/mm_rpred, blla.segment, and forced_align APIs respectively.
"""
import dataclasses
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import torch
from PIL import Image
from pytest import raises
from difflib import SequenceMatcher

from helpers import (ARABIC_LINE_LOGICAL, load_segmentation,
                     make_baseline_segmentation)

from kraken.containers import (BaselineLine, BaselineOCRRecord, BBoxLine,
                               BBoxOCRRecord, Segmentation)
from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
from kraken.models import load_models
from kraken.models.ctc import CTCRecognitionInferenceMixin
from kraken.tasks import (RecognitionTaskModel,
                          SegmentationTaskModel,
                          ForcedAlignmentTaskModel)

thisfile = Path(__file__).resolve().parent
resources = thisfile / 'resources'


class TestRecognitionTaskModel(unittest.TestCase):
    """
    Tests for RecognitionTaskModel which wraps recognition models for
    line-level text recognition.
    """
    @classmethod
    def setUpClass(cls):
        cls.models = load_models(resources / 'Gallicorpora+_best.safetensors')
        cls.im = Image.open(resources / 'input.webp')

        cls.bl_expected = load_segmentation('bl_rec.json')
        cls.box_expected = load_segmentation('box_rec.json')

        cls.bl_seg = Segmentation(type='baselines',
                                  imagename=cls.bl_expected.imagename,
                                  lines=[BaselineLine(id=r.id,
                                                      baseline=r.baseline,
                                                      boundary=r.boundary,
                                                      tags=r.tags)
                                         for r in cls.bl_expected.lines],
                                  text_direction=cls.bl_expected.text_direction,
                                  script_detection=cls.bl_expected.script_detection)
        cls.box_seg = Segmentation(type='bbox',
                                   imagename=cls.box_expected.imagename,
                                   lines=[BBoxLine(id=r.id,
                                                   bbox=r.bbox,
                                                   tags=r.tags)
                                          for r in cls.box_expected.lines],
                                   text_direction=cls.box_expected.text_direction,
                                   script_detection=cls.box_expected.script_detection)

    def test_load_model_from_path(self):
        """
        Tests loading a RecognitionTaskModel from a model file path.
        """
        task = RecognitionTaskModel.load_model(resources / 'Gallicorpora+_best.safetensors')
        self.assertIsInstance(task, RecognitionTaskModel)

    def test_instantiation_from_model_list(self):
        """
        Tests instantiating RecognitionTaskModel from a list of loaded models.
        """
        task = RecognitionTaskModel(self.models)
        self.assertIsInstance(task, RecognitionTaskModel)

    def test_reject_non_recognition_models(self):
        """
        Tests that RecognitionTaskModel raises ValueError when given models
        that don't include a recognition model.
        """
        mock_model = MagicMock()
        mock_model.model_type = ['segmentation']
        with raises(ValueError, match='No recognition model'):
            RecognitionTaskModel([mock_model])

    def test_one_channel_mode_attribute(self):
        """
        Tests that the one_channel_mode attribute is correctly propagated
        from the underlying model.
        """
        task = RecognitionTaskModel(self.models)
        self.assertEqual(task.one_channel_mode, 'L')

    def test_seg_type_attribute(self):
        """
        Tests that the seg_type attribute is correctly propagated from
        the underlying model.
        """
        task = RecognitionTaskModel(self.models)
        self.assertEqual(task.seg_type, 'baselines')

    def test_predict_baseline(self):
        """
        Tests recognition prediction with baseline segmentation.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig()
        records = list(task.predict(self.im, self.bl_seg, config))
        self.assertEqual(len(records), 33)
        for rec in records:
            self.assertIsInstance(rec, BaselineOCRRecord)
        expected_by_id = {r.id: r.prediction for r in self.bl_expected.lines}
        for rec in records:
            self.assertTrue(SequenceMatcher(isjunk=None, a=rec.prediction, b=expected_by_id[rec.id]).ratio() > 0.9,
                            msg=f'Prediction for line {rec.id!r} differs by more than one character')

    def test_predict_bbox(self):
        """
        Tests recognition prediction with bounding box segmentation.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig()
        records = list(task.predict(self.im, self.box_seg, config))
        self.assertEqual(len(records), 29)
        for rec in records:
            self.assertIsInstance(rec, BBoxOCRRecord)
        expected_by_id = {r.id: r.prediction for r in self.box_expected.lines}
        for rec in records:
            self.assertTrue(SequenceMatcher(isjunk=None, a=rec.prediction, b=expected_by_id[rec.id]).ratio() > 0.9,
                            msg=f'Prediction for line {rec.id!r} differs by more than one character')

    def test_predict_empty_segmentation(self):
        """
        Tests that prediction on an empty segmentation yields no records.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig()
        empty_seg = Segmentation(type='baselines',
                                 imagename=resources / 'bw.png',
                                 lines=[],
                                 text_direction='horizontal-lr',
                                 script_detection=False)
        records = list(task.predict(self.im, empty_seg, config))
        self.assertEqual(len(records), 0)

    def test_predict_config_precision(self):
        """
        Tests that different precision settings are accepted.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig(precision='32-true')
        records = list(task.predict(self.im, self.bl_seg, config))
        self.assertEqual(len(records), 33)

    def test_predict_invalid_line_coords(self):
        """
        Tests that invalid line coordinates produce empty records gracefully.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig()
        invalid_seg = Segmentation(type='baselines',
                                   imagename=resources / 'bw.png',
                                   lines=[BaselineLine(id='bar',
                                                       baseline=[[0, 0], [1, 0]],
                                                       boundary=[[0, 0], [1, 0], [1, 1], [0, 1]])],
                                   text_direction='horizontal-lr',
                                   script_detection=False)
        records = list(task.predict(self.im, invalid_seg, config))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].prediction, '')

    def test_predict_batched_empty_last_line(self):
        """
        Tests that a partial batch is not dropped when the last extracted line
        produces an empty record.
        """
        # fresh model as the line extraction pool is cached on the model
        task = RecognitionTaskModel.load_model(resources / 'Gallicorpora+_best.safetensors')
        config = RecognitionInferenceConfig(batch_size=16, num_line_workers=0)
        invalid_line = BaselineLine(id='invalid',
                                    baseline=[[0, 0], [1, 0]],
                                    boundary=[[0, 0], [1, 0], [1, 1], [0, 1]])
        seg = dataclasses.replace(self.bl_seg, lines=self.bl_seg.lines + [invalid_line])
        records = list(task.predict(self.im, seg, config))
        self.assertEqual([r.id for r in records], [line.id for line in seg.lines])
        self.assertEqual(records[-1].prediction, '')


class TestRTLRecognitionTaskModel(unittest.TestCase):
    """
    Tests for RecognitionTaskModel with RTL (Arabic) text, verifying correct
    bidi reordering and display_order/logical_order switching.
    """

    @classmethod
    def setUpClass(cls):
        cls.models = load_models(resources / 'all_arabic_scripts.safetensors')
        cls.im = Image.open(resources / 'arabic.webp')
        full_seg = load_segmentation('arabic_seg.json')
        cls.arabic_seg = Segmentation(type='baselines',
                                      imagename=full_seg.imagename,
                                      lines=[full_seg.lines[0]],
                                      text_direction='horizontal-lr',
                                      script_detection=False)

    def test_predict_rtl_baseline(self):
        """
        Tests that RTL baseline recognition produces a non-empty prediction.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig()
        records = list(task.predict(self.im, self.arabic_seg, config))
        self.assertEqual(len(records), 1)
        self.assertIsInstance(records[0], BaselineOCRRecord)
        self.assertGreater(len(records[0].prediction), 0)

    def test_predict_rtl_baseline_bidi(self):
        """
        Tests that recognition with bidi_reordering=True returns logical
        (reading) order for Arabic text.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig(bidi_reordering=True)
        records = list(task.predict(self.im, self.arabic_seg, config))
        record = records[0]
        self.assertFalse(record._display_order)
        expected = ARABIC_LINE_LOGICAL
        self.assertTrue(SequenceMatcher(isjunk=None, a=record.prediction, b=expected).ratio() > 0.9,
                        msg='RTL bidi prediction differs from expected by more than one character')

    def test_predict_rtl_baseline_nobidi(self):
        """
        Tests that recognition with bidi_reordering=False returns display
        (visual left-to-right) order.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig(bidi_reordering=False)
        records = list(task.predict(self.im, self.arabic_seg, config))
        record = records[0]
        self.assertTrue(record._display_order)
        expected = ('\u0645\u0653\u0627\u0644\u0627 \u0646\u0627 \u0644\u0648\u0642\u0646 '
                    '\u0646\u0654\u0627 \u0627\u0646\u0644\u0648 . .\u0631\u0643 '
                    '\u0630\u0627\u0645\u0644 \u064b\u0627\u0636\u064a\u0654\u0627 '
                    '\u0645\u0654\u0627 \u0629\u0631\u064a\u063a\u0635\u0644\u0644 '
                    '\u0646\u0643\u064a \u0645\u0644 \u0627\u0630\u0627 '
                    '\u062a\u0627\u0628\u0635\u0639\u0644\u0627 \u0645\u062f\u0639 \u062f\u0646\u0639')
        self.assertTrue(SequenceMatcher(isjunk=None, a=record.prediction, b=expected).ratio() > 0.9,
                        msg='RTL non-bidi prediction differs from expected by more than one character')

    def test_predict_rtl_display_logical_switch(self):
        """
        Tests that the record returned by predict with bidi supports
        display_order()/logical_order() conversion roundtrip.
        """
        task = RecognitionTaskModel(self.models)
        config = RecognitionInferenceConfig(bidi_reordering=True)
        records = list(task.predict(self.im, self.arabic_seg, config))
        record = records[0]
        # record is in logical order
        do = record.display_order()
        self.assertNotEqual(do.prediction, record.prediction)
        # roundtrip back to logical
        lo = do.logical_order()
        self.assertEqual(lo.prediction, record.prediction)

    def test_predict_rtl_bidi_nobidi_differ(self):
        """
        Tests that bidi and non-bidi predictions differ for RTL text.
        """
        task = RecognitionTaskModel(self.models)
        config_bidi = RecognitionInferenceConfig(bidi_reordering=True)
        config_nobidi = RecognitionInferenceConfig(bidi_reordering=False)
        rec_bidi = list(task.predict(self.im, self.arabic_seg, config_bidi))[0]
        rec_nobidi = list(task.predict(self.im, self.arabic_seg, config_nobidi))[0]
        self.assertNotEqual(rec_bidi.prediction, rec_nobidi.prediction)


class TestSegmentationTaskModel(unittest.TestCase):
    """
    Tests for SegmentationTaskModel which wraps segmentation models for
    layout analysis and reading order determination.
    """

    @classmethod
    def setUpClass(cls):
        cls.task = SegmentationTaskModel.load_model()
        cls.im = Image.open(resources / 'input.webp')
        cls.result = cls.task.predict(cls.im, SegmentationInferenceConfig())

    def test_load_default_model(self):
        """
        Tests loading the default BLLA segmentation model.
        """
        self.assertIsInstance(self.task, SegmentationTaskModel)

    def test_reject_non_segmentation_models(self):
        """
        Tests that SegmentationTaskModel raises ValueError when given models
        that don't include a segmentation model.
        """
        mock_model = MagicMock()
        mock_model.model_type = ['recognition']
        with raises(ValueError, match='No segmentation models'):
            SegmentationTaskModel([mock_model])

    def test_predict_returns_segmentation(self):
        """
        Tests that predict returns a Segmentation container.
        """
        self.assertIsInstance(self.result, Segmentation)

    def test_predict_produces_lines(self):
        """
        Tests that segmentation prediction produces lines.
        """
        self.assertGreater(len(self.result.lines), 0)

    def test_predict_baseline_type(self):
        """
        Tests that the default segmentation model produces baseline-type
        output.
        """
        self.assertEqual(self.result.type, 'baselines')
        for line in self.result.lines:
            self.assertIsInstance(line, BaselineLine)

    def test_merge_segmentations_single(self):
        """
        Tests that _merge_segmentations with a single segmentation returns
        it unchanged.
        """
        seg = Segmentation(type='baselines',
                           imagename='test.png',
                           text_direction='horizontal-lr',
                           script_detection=False,
                           lines=[BaselineLine(id='l1',
                                               baseline=[[0, 10], [100, 10]],
                                               boundary=[[0, 0], [100, 0], [100, 20], [0, 20]])])
        config = SegmentationInferenceConfig()
        result = SegmentationTaskModel._merge_segmentations([seg], config)
        self.assertIs(result, seg)

    def test_merge_segmentations_region_only(self):
        """
        Tests that region-only segmentations can be merged without crashing.
        """
        model = load_models(resources / 'CapricciosaK.mlmodel')[0]
        config = SegmentationInferenceConfig()
        model.prepare_for_inference(config)
        im = Image.open(resources / 'input.webp')
        seg = model.predict(im=im)
        self.assertEqual(len(seg.lines), 0)
        result = SegmentationTaskModel._merge_segmentations([seg, seg], config)
        self.assertEqual(result.type, seg.type)
        self.assertEqual(result.lines, [])
        self.assertGreater(sum(len(v) for v in result.regions.values()), 0)


class TestForcedAlignmentTaskModel(unittest.TestCase):
    """
    Tests for ForcedAlignmentTaskModel which performs forced alignment of
    transcriptions with recognition model output.
    """

    @classmethod
    def setUpClass(cls):
        cls.models = load_models(resources / 'overfit.mlmodel')
        cls.im = Image.open(resources / '000236.png')
        cls.seg = make_baseline_segmentation(imagename=resources / '000236.png',
                                             text='\u0721')

    def test_load_model_from_path(self):
        """
        Tests loading a ForcedAlignmentTaskModel from a model file path.
        """
        task = ForcedAlignmentTaskModel.load_model(resources / 'overfit.mlmodel')
        self.assertIsInstance(task, ForcedAlignmentTaskModel)

    def test_instantiation_from_model_list(self):
        """
        Tests instantiating ForcedAlignmentTaskModel from a list of loaded
        models.
        """
        task = ForcedAlignmentTaskModel(self.models)
        self.assertIsInstance(task, ForcedAlignmentTaskModel)

    def test_reject_non_recognition_models(self):
        """
        Tests that ForcedAlignmentTaskModel raises ValueError when given
        models that don't include a recognition model.
        """
        mock_model = MagicMock()
        mock_model.model_type = ['segmentation']
        with raises(ValueError, match='No recognition model'):
            ForcedAlignmentTaskModel([mock_model])

    def test_reject_non_ctc_models(self):
        """
        Tests that ForcedAlignmentTaskModel raises ValueError when given
        recognition models that do not implement the CTC recognition
        inference mixin.
        """
        mock_model = MagicMock()
        mock_model.model_type = ['recognition']
        with raises(ValueError, match='only supported by CTC sequence recognizers'):
            ForcedAlignmentTaskModel([mock_model])

    def test_predict_enables_logits(self):
        """
        Tests that predict automatically enables return_logits in the config.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        self.assertFalse(config.return_logits)
        task.predict(self.im, self.seg, config)
        self.assertTrue(config.return_logits)
        self.assertTrue(config.return_line_image)

    def test_predict_returns_segmentation(self):
        """
        Tests that predict returns a Segmentation with aligned records.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        result = task.predict(self.im, self.seg, config)
        self.assertIsInstance(result, Segmentation)
        self.assertEqual(len(result.lines), 1)

    def test_predict_record_type(self):
        """
        Tests that alignment produces BaselineOCRRecord instances.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        result = task.predict(self.im, self.seg, config)
        self.assertIsInstance(result.lines[0], BaselineOCRRecord)

    def test_predict_produces_cuts_and_confidences(self):
        """
        Tests that alignment produces character-level positions and
        confidences.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        result = task.predict(self.im, self.seg, config)
        record = result.lines[0]
        self.assertGreater(len(record.prediction), 0)
        self.assertGreater(len(record.cuts), 0)
        self.assertGreater(len(record.confidences), 0)

    def test_predict_aligns_with_recognition(self):
        """
        Tests that aligning the model's own transcription places the
        characters where recognition placed them.
        """
        config = RecognitionInferenceConfig()
        seg = make_baseline_segmentation(imagename=resources / '000236.png')
        rec = list(RecognitionTaskModel(self.models).predict(self.im, seg, config))[0]
        seg = make_baseline_segmentation(imagename=resources / '000236.png', text=rec.prediction)
        aligned = ForcedAlignmentTaskModel(self.models).predict(self.im, seg, RecognitionInferenceConfig()).lines[0]
        rec_x = sorted(min(x for x, _ in cut) for cut in rec.cuts)
        aligned_x = sorted(min(x for x, _ in cut) for cut in aligned.cuts)
        self.assertEqual(len(rec_x), len(aligned_x))
        self.assertLess(sum(abs(a - b) for a, b in zip(rec_x, aligned_x)) / len(rec_x), 100)

    def test_predict_record_count(self):
        """
        Tests that the number of output records matches the number of input
        lines.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        seg = make_baseline_segmentation(imagename=resources / '000236.png',
                                         text='\u0721')
        seg = dataclasses.replace(seg, lines=seg.lines + [dataclasses.replace(seg.lines[0], id='l2')])
        result = task.predict(self.im, seg, config)
        self.assertEqual(len(result.lines), 2)

    def test_predict_display_order(self):
        """
        Tests that aligned records respect bidi_reordering for logical vs
        display order and emit string predictions.
        """
        task = ForcedAlignmentTaskModel(self.models)
        res_logical = task.predict(self.im, self.seg, RecognitionInferenceConfig(bidi_reordering=True))
        self.assertIsInstance(res_logical.lines[0].prediction, str)
        self.assertFalse(res_logical.lines[0]._display_order)

        res_display = task.predict(self.im, self.seg, RecognitionInferenceConfig(bidi_reordering=False))
        self.assertIsInstance(res_display.lines[0].prediction, str)
        self.assertTrue(res_display.lines[0]._display_order)

    def test_predict_partial_unencodable_and_empty_lines(self):
        """
        Tests that unencodable characters mixed with encodable text are
        ignored without shifting token labels, and untranscribed/invalid lines
        yield empty records.
        """
        task = ForcedAlignmentTaskModel(self.models)
        seg = make_baseline_segmentation(imagename=resources / '000236.png',
                                         text='Z\u0721')
        empty_line = BaselineLine(id='empty', baseline=[[0, 10], [100, 10]],
                                  boundary=[[0, 0], [100, 0], [100, 20], [0, 20]], text='')
        invalid_line = BaselineLine(id='bad', baseline=[[0, 0], [1, 0]],
                                    boundary=[[0, 0], [1, 0], [1, 1], [0, 1]], text='\u0721')
        seg = dataclasses.replace(seg, lines=seg.lines + [empty_line, invalid_line])
        result = task.predict(self.im, seg, RecognitionInferenceConfig())
        self.assertEqual(len(result.lines), 3)
        self.assertEqual(result.lines[0].prediction, '\u0721')
        self.assertEqual(result.lines[1].prediction, '')
        self.assertEqual(result.lines[2].prediction, '')

    def test_predict_bbox_horizontal_and_vertical(self):
        """
        Tests forced alignment on horizontal and vertical BBoxLine
        segmentations.
        """
        task = ForcedAlignmentTaskModel(self.models)
        hbox_seg = Segmentation(type='bbox',
                                imagename=resources / '000236.png',
                                lines=[BBoxLine(id='b1', bbox=(0, 0, self.im.width, self.im.height), text='\u0721')],
                                text_direction='horizontal-lr',
                                script_detection=False)
        h_res = task.predict(self.im, hbox_seg, RecognitionInferenceConfig())
        self.assertIsInstance(h_res.lines[0], BBoxOCRRecord)
        self.assertEqual(h_res.lines[0].prediction, '\u0721')
        self.assertEqual(len(h_res.lines[0].cuts), 1)

        rot_im = self.im.rotate(270, expand=True)
        vbox_seg = Segmentation(type='bbox',
                                imagename=resources / '000236.png',
                                lines=[BBoxLine(id='b2', bbox=(0, 0, rot_im.width, rot_im.height), text='\u0721')],
                                text_direction='vertical-lr',
                                script_detection=False)
        v_res = task.predict(rot_im, vbox_seg, RecognitionInferenceConfig())
        self.assertIsInstance(v_res.lines[0], BBoxOCRRecord)
        self.assertEqual(v_res.lines[0].prediction, '\u0721')

    def test_predict_unencodable_text(self):
        """
        Tests that lines with text the model cannot encode at all produce
        empty records, or raise ValueError with raise_on_error.
        """
        task = ForcedAlignmentTaskModel(self.models)
        seg = make_baseline_segmentation(imagename=resources / '000236.png',
                                         text='ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ')
        result = task.predict(self.im, seg, RecognitionInferenceConfig())
        self.assertEqual(len(result.lines), 1)
        self.assertEqual(result.lines[0].prediction, '')
        self.assertEqual(len(result.lines[0].cuts), 0)
        with raises(ValueError):
            task.predict(self.im, seg, RecognitionInferenceConfig(raise_on_error=True))

    def test_predict_empty_segmentation(self):
        """
        Tests that alignment on a segmentation with no lines returns an
        empty result.
        """
        task = ForcedAlignmentTaskModel(self.models)
        config = RecognitionInferenceConfig()
        seg = Segmentation(type='baselines',
                           imagename=resources / '000236.png',
                           lines=[],
                           text_direction='horizontal-lr',
                           script_detection=False)
        result = task.predict(self.im, seg, config)
        self.assertIsInstance(result, Segmentation)
        self.assertEqual(len(result.lines), 0)


class _StubRecognitionConfig(RecognitionInferenceConfig):
    """Plugin-style recognition config with one extra field."""
    def __init__(self, **kwargs):
        self.beam_width = kwargs.pop('beam_width', 4)
        super().__init__(**kwargs)


class _StubRecognitionModel:
    """Plugin-style recognition model recording the config it receives."""
    model_type = ['recognition']
    one_channel_mode = None
    seg_type = 'baselines'
    inference_config_cls = _StubRecognitionConfig

    def __init__(self):
        self.received_config = None

    def prepare_for_inference(self, config):
        self.received_config = config

    def predict(self, im, segmentation):
        return iter(())


class _StubSegmentationConfig(SegmentationInferenceConfig):
    """Plugin-style segmentation config with one extra field."""
    def __init__(self, **kwargs):
        self.score_threshold = kwargs.pop('score_threshold', 0.5)
        super().__init__(**kwargs)


class _StubSegmentationModel:
    """Segmentation model stub using the base inference config."""
    model_type = ['segmentation']
    user_metadata = {}
    inference_config_cls = None

    def __init__(self):
        self.received_config = None

    def prepare_for_inference(self, config):
        self.received_config = config

    def predict(self, im):
        return Segmentation(type='bbox',
                            imagename='stub.png',
                            text_direction='horizontal-lr',
                            script_detection=False,
                            lines=[],
                            regions={})


class _StubPluginSegmentationModel(_StubSegmentationModel):
    """Segmentation model stub declaring a plugin inference config."""
    inference_config_cls = _StubSegmentationConfig


class TestExtraOptions(unittest.TestCase):
    """
    Tests for model-specific inference options (Config.extra_options and
    per-model configuration resolution in the task models).
    """
    def test_recognition_config_upgrade(self):
        """
        Tests that the recognition task rebuilds a base config into the class
        declared by the wrapped model.
        """
        task = RecognitionTaskModel([_StubRecognitionModel()])
        config = task.resolve_config(RecognitionInferenceConfig(padding=32))
        self.assertIsInstance(config, _StubRecognitionConfig)
        self.assertEqual(config.beam_width, 4)
        self.assertEqual(config.padding, 32)

    def test_recognition_extra_options_applied(self):
        """
        Tests that extra options override both plugin and base fields.
        """
        task = RecognitionTaskModel([_StubRecognitionModel()])
        config = task.resolve_config(RecognitionInferenceConfig(extra_options={'beam_width': 8,
                                                                               'padding': 0}))
        self.assertEqual(config.beam_width, 8)
        self.assertEqual(config.padding, 0)

    def test_recognition_unknown_extra_option(self):
        """
        Tests that unknown extra options raise a ValueError with a suggestion.
        """
        task = RecognitionTaskModel([_StubRecognitionModel()])
        with raises(ValueError, match='beam_width'):
            task.resolve_config(RecognitionInferenceConfig(extra_options={'beam_widht': 8}))

    def test_recognition_predict_receives_upgraded_config(self):
        """
        Tests that prepare_for_inference receives the model-specific config
        during prediction.
        """
        net = _StubRecognitionModel()
        task = RecognitionTaskModel([net])
        seg = Segmentation(type='baselines',
                           imagename='stub.png',
                           text_direction='horizontal-lr',
                           script_detection=False,
                           lines=[])
        task.predict(None, seg, RecognitionInferenceConfig(extra_options={'beam_width': 2}))
        self.assertIsInstance(net.received_config, _StubRecognitionConfig)
        self.assertEqual(net.received_config.beam_width, 2)

    def test_recognition_base_model_passthrough(self):
        """
        Tests that models without a declared config class receive the base
        config with extra options applied to base fields.
        """
        net = _StubRecognitionModel()
        net.inference_config_cls = None
        task = RecognitionTaskModel([net])
        config = task.resolve_config(RecognitionInferenceConfig(extra_options={'padding': 48}))
        self.assertIs(type(config), RecognitionInferenceConfig)
        self.assertEqual(config.padding, 48)

    def test_segmentation_per_model_configs(self):
        """
        Tests that each wrapped segmentation model receives an instance of its
        own config class with broadcast extra options applied.
        """
        plugin_net = _StubPluginSegmentationModel()
        base_net = _StubSegmentationModel()
        task = SegmentationTaskModel([plugin_net, base_net])
        config = SegmentationInferenceConfig(extra_options={'score_threshold': 0.3})
        task.predict(Image.new('L', (10, 10)), config)
        self.assertIsInstance(plugin_net.received_config, _StubSegmentationConfig)
        self.assertEqual(plugin_net.received_config.score_threshold, 0.3)
        self.assertIs(type(base_net.received_config), SegmentationInferenceConfig)

    def test_segmentation_unknown_extra_option(self):
        """
        Tests that options unknown to all wrapped models raise a ValueError.
        """
        task = SegmentationTaskModel([_StubPluginSegmentationModel(), _StubSegmentationModel()])
        with raises(ValueError, match='Unknown option'):
            task.validate_extra_options({'bogus_option': 1})

    def test_segmentation_partial_broadcast(self):
        """
        Tests that options known to only one wrapped model validate.
        """
        task = SegmentationTaskModel([_StubPluginSegmentationModel(), _StubSegmentationModel()])
        task.validate_extra_options({'score_threshold': 0.9})

    def test_compile_config_survives_rebuild(self):
        """
        Tests that attributes whose name differs from their keyword argument
        are not lost when a config is rebuilt into a model-specific class.
        """
        task = RecognitionTaskModel([_StubRecognitionModel()])
        config = task.resolve_config(RecognitionInferenceConfig(compile_config={'mode': 'max-autotune'},
                                                                extra_options={'beam_width': 8}))
        self.assertEqual(config.compile_config, {'mode': 'max-autotune'})
        self.assertEqual(config.beam_width, 8)

    def test_config_subclass_not_downgraded(self):
        """
        Tests that a config more specific than the class declared by the model
        keeps its own class and fields when extra options are applied.
        """
        class _DerivedConfig(_StubRecognitionConfig):
            def __init__(self, **kwargs):
                self.extra_field = kwargs.pop('extra_field', 'keep me')
                super().__init__(**kwargs)

        task = RecognitionTaskModel([_StubRecognitionModel()])
        config = task.resolve_config(_DerivedConfig(extra_options={'beam_width': 8}))
        self.assertIsInstance(config, _DerivedConfig)
        self.assertEqual(config.extra_field, 'keep me')
        self.assertEqual(config.beam_width, 8)

    def test_invalid_inference_config_cls(self):
        """
        Tests that a model declaring a config class outside the task's config
        hierarchy is rejected.
        """
        net = _StubRecognitionModel()
        net.inference_config_cls = SegmentationInferenceConfig
        task = RecognitionTaskModel([net])
        with raises(ValueError, match='does not subclass'):
            task.resolve_config(RecognitionInferenceConfig())

    def test_segmentation_options_not_broadcast(self):
        """
        Tests that options are only passed to the models whose config class
        accepts them rather than relying on constructors dropping them.
        """
        plugin_net = _StubPluginSegmentationModel()
        base_net = _StubSegmentationModel()
        task = SegmentationTaskModel([plugin_net, base_net])
        config = SegmentationInferenceConfig(extra_options={'score_threshold': 0.3,
                                                            'input_padding': 12})
        task.predict(Image.new('L', (10, 10)), config)
        self.assertEqual(plugin_net.received_config.score_threshold, 0.3)
        self.assertEqual(plugin_net.received_config.input_padding, 12)
        self.assertEqual(base_net.received_config.input_padding, 12)
        self.assertFalse(hasattr(base_net.received_config, 'score_threshold'))
