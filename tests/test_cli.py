# -*- coding: utf-8 -*-
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from PIL import Image

from helpers import temp_output

from kraken.kraken import cli

thisfile = Path(__file__).resolve().parent
resources = thisfile / 'resources'


class TestCLI(unittest.TestCase):
    """
    Testing the kraken CLI (binarization subcommand).
    """

    def setUp(self):
        self.runner = CliRunner()
        self.color_img = resources / 'input.webp'
        self.bw_img = resources / 'input_bw.png'

    def test_binarize_color(self):
        """
        Tests binarization of color images.
        """
        with tempfile.NamedTemporaryFile() as fp:
            result = self.runner.invoke(cli, ['-i', self.color_img, fp.name, 'binarize'])
            self.assertEqual(result.exit_code, 0)
            self.assertEqual(tuple(map(lambda x: x[1], Image.open(fp).getcolors())), (0, 255))

    def test_binarize_bw(self):
        """
        Tests binarization of b/w images.
        """
        with tempfile.NamedTemporaryFile() as fp:
            result = self.runner.invoke(cli, ['-i', self.bw_img, fp.name, 'binarize'])
            self.assertEqual(result.exit_code, 0)
            bw = np.array(Image.open(self.bw_img))
            new = np.array(Image.open(fp.name))
            self.assertTrue(np.all(bw == new))

    def test_segment_color(self):
        """
        Tests that segmentation is aborted when given color image.
        """
        with tempfile.NamedTemporaryFile() as fp:
            result = self.runner.invoke(cli, ['-r', '-i', self.color_img, fp.name, 'segment'])
            self.assertEqual(result.exit_code, 1)


class TestCLISegmentation(unittest.TestCase):
    """
    Integration tests for the kraken CLI segment subcommand (neural baseline
    segmentation).
    """

    def setUp(self):
        self.runner = CliRunner()
        self.bw_img = resources / 'input.webp'

    def test_segment_baseline_native_output(self):
        """
        Tests baseline segmentation with native JSON output.
        """
        with temp_output(suffix='.json') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname, 'segment', '-bl'])
            self.assertEqual(result.exit_code, 0, msg=result.output)
            with open(fname, 'r') as f:
                data = json.load(f)
            self.assertIn('type', data)
            self.assertEqual(data['type'], 'baselines')
            self.assertIn('lines', data)
            self.assertGreater(len(data['lines']), 0)

    def test_segment_baseline_alto_output(self):
        """
        Tests baseline segmentation with ALTO XML serialization.
        """
        with temp_output(suffix='.xml') as fname:
            result = self.runner.invoke(cli, ['-a', '-i', str(self.bw_img), fname, 'segment', '-bl'])
            self.assertEqual(result.exit_code, 0, msg=result.output)
            with open(fname, 'r') as f:
                content = f.read()
            self.assertIn('alto', content.lower())
            self.assertNotIn('<fileName>None</fileName>', content)
            self.assertIn(self.bw_img.name, content)

    def test_segment_baseline_text_direction(self):
        """
        Tests that the text direction option is accepted.
        """
        with temp_output(suffix='.json') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'segment', '-bl', '-d', 'horizontal-rl'])
            self.assertEqual(result.exit_code, 0, msg=result.output)
            with open(fname, 'r') as f:
                data = json.load(f)
            self.assertEqual(data['text_direction'], 'horizontal-rl')


class TestCLIRecognition(unittest.TestCase):
    """
    Integration tests for the kraken CLI ocr subcommand.
    """

    def setUp(self):
        self.runner = CliRunner()
        self.bw_img = resources / 'bw.png'
        self.model = resources / 'overfit.mlmodel'

    def test_ocr_no_segmentation_mode(self):
        """
        Tests recognition in no-segmentation mode (whole image as one line).
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'ocr', '-m', str(self.model), '-s'])
            self.assertEqual(result.exit_code, 0, msg=result.output)
            with open(fname, 'r') as f:
                content = f.read()
            self.assertGreater(len(content.strip()), 0)

    def test_ocr_pipeline_segment_then_ocr(self):
        """
        Tests the chained segment -> ocr pipeline.
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'segment', '-bl',
                                              'ocr', '-m', str(self.model)])
            self.assertEqual(result.exit_code, 0, msg=result.output)
            with open(fname, 'r') as f:
                content = f.read()
            self.assertGreater(len(content.strip()), 0)

    def test_ocr_output_formats(self):
        """
        Tests recognition output serialization for each format flag.
        """
        cases = [('alto', '-a', '.xml', lambda c: 'alto' in c.lower()),
                 ('hocr', '-h', '.html', lambda c: 'ocr_page' in c),
                 ('pagexml', '-x', '.xml', lambda c: 'PcGts' in c)]
        for name, flag, suffix, marker in cases:
            with self.subTest(name):
                with temp_output(suffix=suffix) as fname:
                    result = self.runner.invoke(cli, [flag, '-i', str(self.bw_img), fname,
                                                      'segment', '-bl',
                                                      'ocr', '-m', str(self.model)])
                    self.assertEqual(result.exit_code, 0, msg=result.output)
                    with open(fname, 'r') as f:
                        content = f.read()
                    self.assertTrue(marker(content), msg=f'format marker missing in {name} output')

    def test_ocr_xml_input_linetype(self):
        """
        Tests recognition on XML input with the linetype derived from the
        model and with an explicit override.
        """
        xml = resources / '170025120000003,0074-lite.xml'
        for name, extra in (('auto', []), ('explicit', ['--linetype', 'baselines'])):
            with self.subTest(name):
                with temp_output(suffix='.txt') as fname:
                    result = self.runner.invoke(cli, ['-f', 'xml', '-i', str(xml), fname,
                                                      'ocr', '-m', str(self.model)] + extra)
                    self.assertEqual(result.exit_code, 0, msg=result.output)
                    with open(fname, 'r') as f:
                        content = f.read()
                    self.assertGreater(len(content.strip()), 0)

    def test_ocr_missing_model_fails(self):
        """
        Tests that ocr fails gracefully when model file doesn't exist.
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'ocr', '-m', 'nonexistent_model.mlmodel', '-s'])
            self.assertNotEqual(result.exit_code, 0)


class TestCLIExtraOptions(unittest.TestCase):
    """
    Tests for the -O extra option channel and the options command.
    """

    def setUp(self):
        self.runner = CliRunner()
        self.bw_img = resources / 'bw.png'
        self.model = resources / 'overfit.mlmodel'

    def test_parse_extra_options(self):
        """
        Tests parsing of -O values into JSON literals with string fallback.
        """
        from kraken.ketos.util import parse_extra_options
        parsed = parse_extra_options(('flag=false', 'num=3', 'f=0.25', 'lst=[1, 2]', 'raw=curves'))
        self.assertEqual(parsed, {'flag': False, 'num': 3, 'f': 0.25, 'lst': [1, 2], 'raw': 'curves'})

    def test_parse_extra_options_invalid(self):
        """
        Tests that malformed -O values raise an error.
        """
        import click
        from kraken.ketos.util import parse_extra_options
        with self.assertRaises(click.BadParameter):
            parse_extra_options(('no_separator',))

    def test_ocr_extra_option_base_field(self):
        """
        Tests that a -O option addressing a base config field is accepted.
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'ocr', '-m', str(self.model), '-s',
                                              '-O', 'padding=32'])
            self.assertEqual(result.exit_code, 0, msg=result.output)

    def test_ocr_extra_option_unknown(self):
        """
        Tests that an unknown -O option aborts with an error.
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'ocr', '-m', str(self.model), '-s',
                                              '-O', 'bogus_option=1'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Unknown option', result.output)

    def test_segment_extra_option_unknown(self):
        """
        Tests that an unknown -O option on the baseline segmenter aborts.
        """
        with temp_output(suffix='.json') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'segment', '-bl', '-O', 'bogus_option=1'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Unknown option', result.output)

    def test_options_command_with_model(self):
        """
        Tests listing options for a specific model file.
        """
        from kraken.kraken import options_cmd
        result = self.runner.invoke(options_cmd, [str(self.model)])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn('common recognition options', result.output)

    def test_options_command_without_model(self):
        """
        Tests the installed-configuration listing of the options command.
        """
        from kraken.kraken import options_cmd
        result = self.runner.invoke(options_cmd, [])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn('common segmentation options', result.output)
        self.assertIn('common recognition options', result.output)

    def test_ocr_extra_options_field_rejected(self):
        """
        Tests that `-O extra_options=...` is not accepted as a config field.
        """
        with temp_output(suffix='.txt') as fname:
            result = self.runner.invoke(cli, ['-i', str(self.bw_img), fname,
                                              'ocr', '-m', str(self.model), '-s',
                                              '-O', 'extra_options=1'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn('Unknown option', result.output)
