# -*- coding: utf-8 -*-
import os
import tempfile
import unittest

from pytest import raises

from kraken.lib import vgsl
from kraken.lib.codec import PytorchCodec
from kraken.lib.vgsl import layers


class TestVGSL(unittest.TestCase):
    """
    Testing VGSL module
    """
    def test_save_model(self):
        """
        Test model serialization.
        """
        rnn = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do O1c57]')
        with tempfile.TemporaryDirectory() as dir:
            rnn.save_model(dir + '/foo.mlmodel')
            self.assertTrue(os.path.exists(dir + '/foo.mlmodel'))

    def test_model_roundtrip(self):
        """
        Tests model round-tripping through CoreML serialization.
        """
        from kraken.models import load_models

        rnn = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do O1c57]')
        rnn.add_codec(PytorchCodec('abc'))
        rnn.model_type = 'recognition'
        with tempfile.TemporaryDirectory() as dir:
            path = dir + '/foo.mlmodel'
            rnn.save_model(path)
            loaded = load_models(path, tasks=['recognition'])[0]
            self.assertIsInstance(loaded, vgsl.TorchVGSLModel)
            self.assertEqual(loaded.user_metadata['vgsl'], rnn.user_metadata['vgsl'])
            self.assertEqual(loaded.codec.c2l, rnn.codec.c2l)

    def test_append(self):
        """
        Test appending one VGSL spec to another, including idx=None.
        """
        rnn = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do O1c57]')
        rnn.append(1, '[Cr1,1,2 Gn2 Cr3,3,4]')
        self.assertEqual(rnn.spec, '[1,1,0,48 Lbx{L_0}10 Cr{C_1}1,1,2 Gn{Gn_2}2 Cr{C_3}3,3,4]')

        rnn_full = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do]')
        rnn_full.append(None, '[O1c57]')
        self.assertEqual(rnn_full.spec, '[1,1,0,48 Lbx{L_0}10 Do{Do_1} O{O_2}1c57]')
        self.assertEqual(rnn_full.nn[-1].lin.bias.abs().sum().item(), 0.0)

    def test_resize(self):
        """
        Tests resizing of output layers.
        """
        rnn = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do O1c57]')
        rnn.resize_output(80)
        self.assertEqual(rnn.nn[-1].lin.out_features, 80)
        self.assertEqual(rnn.output[1], 80)

    def test_del_resize(self):
        """
        Tests resizing of output layers with entry deletion.
        """
        rnn = vgsl.TorchVGSLModel(vgsl='[1,1,0,48 Lbx10 Do O1c57]')
        rnn.resize_output(80, [2, 4, 5, 6, 7, 12, 25])
        self.assertEqual(rnn.nn[-1].lin.out_features, 80)

    def test_nested_serial_model(self):
        """
        Test the creation of a nested serial model.
        """
        net = vgsl.TorchVGSLModel(vgsl='[1,48,0,1 Cr4,2,1,4,2 ([Cr4,2,1,1,1 Do Cr3,3,2,1,1] [Cr4,2,1,1,1 Cr3,3,2,1,1 Do]) S1(1x0)1,3 Lbx2 Do0.5 Lbx2]')
        self.assertIsInstance(net.nn[1], layers.MultiParamParallel)
        for x in net.nn[1].children():
            self.assertIsInstance(x, layers.MultiParamSequential)
            self.assertEqual(len(x), 3)

    def test_parallel_model_inequal(self):
        """
        Test proper raising of ValueError when parallel layers do not have the same output shape.
        """
        with raises(ValueError):
            vgsl.TorchVGSLModel(vgsl='[1,48,0,1 Cr4,2,1,4,2 [Cr4,2,1,1,1 (Cr4,2,1,4,2 Cr3,3,2,1,1) S1(1x0)1,3 Lbx2 Do0.5] Lbx2]')

    def test_invalid_block_rejected_by_fullmatch(self):
        """
        Tests that malformed blocks with valid prefixes (e.g. starting with I
        or trailing garbage) raise ValueError instead of prefix-matching.
        """
        for bad_spec in ('[1,48,0,1 InvalidOp O1c10]',
                         '[1,48,0,1 Cr3,3,8xyz O1c10]',
                         '[1,48,0,1 Cr3,3,8 O1c10foo]'):
            with self.subTest(bad_spec=bad_spec):
                with raises(ValueError):
                    vgsl.TorchVGSLModel(vgsl=bad_spec)

    def test_coreml_roundtrip_nested_and_clstm(self):
        """
        Tests CoreML load_models on nested/parallel VGSL blocks and legacy
        biasless clstm RNNs.
        """
        from kraken.models import load_models

        net = vgsl.TorchVGSLModel(vgsl='[1,48,0,1 ([Cr3,3,4 Do] I) S1(1x0)1,3 Lbxc8 O1c10]')
        net.add_codec(PytorchCodec('abc'))
        net.model_type = 'recognition'
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'nested.mlmodel')
            net.save_model(path)
            loaded = load_models(path, tasks=['recognition'])[0]
            self.assertEqual(loaded.codec.c2l, net.codec.c2l)

    def test_dropout_leading_dot_and_legacy_spec(self):
        """
        Tests that leading-dot dropout specs serialize cleanly and legacy
        Do.{name}<digits> specs still deserialize.
        """
        net = vgsl.TorchVGSLModel(vgsl='[1,48,0,1 Cr3,3,4 Do.1,2 S1(1x0)1,3 O1c10]')
        self.assertIn('Do{Do_1}.1,2', net.user_metadata['vgsl'])
        self.assertAlmostEqual(net.nn[1].p, 0.1)
        self.assertEqual(net.nn[1].dim, 2)

        legacy = vgsl.TorchVGSLModel(vgsl='[1,48,0,1 Cr{C_0}3,3,4 Do.{Do_1}1,2 S{S_2}1(1x0)1,3 O{O_3}1c10]')
        self.assertIn('Do{Do_1}.1,2', legacy.user_metadata['vgsl'])
        self.assertAlmostEqual(legacy.nn[1].p, 0.1)
        self.assertEqual(legacy.nn[1].dim, 2)

        with raises(ValueError):
            vgsl.TorchVGSLModel(vgsl='[1,48,0,1 Cr3,3,4 Do..5 S1(1x0)1,3 O1c10]')
