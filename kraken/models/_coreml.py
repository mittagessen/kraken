"""
kraken.models._coreml
~~~~~~~~~~~~~~~~~~~~~~~~~

Implementation for weight loading from a CoreML NeuralNetwork object.
"""
import torch


def _collect_vgsl_leaves(net, prefix='nn'):
    from kraken.lib.vgsl import layers
    leaves = {}
    for name, mod in net.named_children():
        path = f'{prefix}.{name}'
        if type(mod) in (layers.MultiParamParallel, layers.MultiParamSequential):
            leaves.update(_collect_vgsl_leaves(mod, path))
        else:
            leaves[name] = (path, mod)
    return leaves


def _coreml_lin(spec, leaves=None):
    weights = {}
    for layer in spec:
        if layer.WhichOneof('layer') == 'innerProduct':
            if not layer.name.endswith('_lin') or layer.name.endswith('_wave2vec2_lin'):
                continue
            name = layer.name.removesuffix('_lin')
            if leaves is not None:
                if name not in leaves:
                    continue
                prefix, _ = leaves[name]
            else:
                prefix = f'nn.{name}'
            lin = layer.innerProduct
            weights[f'{prefix}.lin.weight'] = torch.Tensor(lin.weights.floatValue).view(lin.outputChannels, lin.inputChannels)
            weights[f'{prefix}.lin.bias'] = torch.Tensor(lin.bias.floatValue)
    return weights


def _coreml_rnn(spec, leaves=None):
    weights = {}
    for layer in spec:
        if (arch := layer.WhichOneof('layer')) in ['uniDirectionalLSTM', 'biDirectionalLSTM']:
            rnn = getattr(layer, arch)
            output_size = rnn.outputVectorSize
            input_size = rnn.inputVectorSize
            name = layer.name.removesuffix('_transposed')
            if leaves is not None:
                if name not in leaves:
                    continue
                prefix, mod = leaves[name]
                legacy = getattr(mod, 'legacy', None)
            else:
                prefix = f'nn.{name}'
                legacy = None

            def _deserialize_weights(params, direction):
                suffix = '_reverse' if direction == 'bwd' else ''
                # ih_matrix
                weight_ih = torch.Tensor([params.inputGateWeightMatrix.floatValue,  # wi
                                          params.forgetGateWeightMatrix.floatValue,  # wf
                                          params.blockInputWeightMatrix.floatValue,  # wz/wg
                                          params.outputGateWeightMatrix.floatValue])  # wo
                # hh_matrix
                weight_hh = torch.Tensor([params.inputGateRecursionMatrix.floatValue,  # wi
                                          params.forgetGateRecursionMatrix.floatValue,  # wf
                                          params.blockInputRecursionMatrix.floatValue,  # wz/wg
                                          params.outputGateRecursionMatrix.floatValue])  # wo
                weights[f'{prefix}.layer.weight_ih_l0{suffix}'] = weight_ih.view(-1, input_size)
                weights[f'{prefix}.layer.weight_hh_l0{suffix}'] = weight_hh.view(-1, output_size)
                if not legacy:
                    biases = torch.Tensor([params.inputGateBiasVector.floatValue,  # bi
                                           params.forgetGateBiasVector.floatValue,  # bf
                                           params.blockInputBiasVector.floatValue,  # bz/bg
                                           params.outputGateBiasVector.floatValue]).view(-1)  # bo
                    weights[f'{prefix}.layer.bias_hh_l0{suffix}'] = biases
                    # no ih_biases
                    weights[f'{prefix}.layer.bias_ih_l0{suffix}'] = torch.zeros_like(biases)
                elif legacy == 'ocropy' and hasattr(params, 'peepVector') and len(params.peepVector.floatValue) == 3 * output_size:
                    peep = torch.Tensor(params.peepVector.floatValue).chunk(3)
                    weights[f'{prefix}.layer.weight_ip_l0{suffix}'] = peep[0]
                    weights[f'{prefix}.layer.weight_fp_l0{suffix}'] = peep[1]
                    weights[f'{prefix}.layer.weight_op_l0{suffix}'] = peep[2]

            fwd_params = rnn.weightParams if arch == 'uniDirectionalLSTM' else rnn.weightParams[0]
            _deserialize_weights(fwd_params, 'fwd')

            # get backward weights
            if arch == 'biDirectionalLSTM':
                _deserialize_weights(rnn.weightParams[1], 'bwd')
    return weights


def _coreml_conv(spec, leaves=None):
    weights = {}
    for layer in spec:
        if layer.WhichOneof('layer') == 'convolution':
            name = layer.name.removesuffix('_conv')
            if leaves is not None:
                if name not in leaves:
                    continue
                prefix, _ = leaves[name]
            else:
                prefix = f'nn.{name}'
            conv = layer.convolution
            in_channels = conv.kernelChannels
            out_channels = conv.outputChannels
            kernel_size = conv.kernelSize
            if conv.isDeconvolution:
                weights[f'{prefix}.co.weight'] = torch.Tensor(conv.weights.floatValue).view(in_channels, out_channels, *kernel_size)
            else:
                weights[f'{prefix}.co.weight'] = torch.Tensor(conv.weights.floatValue).view(out_channels, in_channels, *kernel_size)
            weights[f'{prefix}.co.bias'] = torch.Tensor(conv.bias.floatValue)
    return weights


def _coreml_groupnorm(spec, leaves=None):
    weights = {}
    for layer in spec:
        if layer.WhichOneof('layer') == 'custom' and layer.custom.className == 'groupnorm':
            if leaves is not None:
                if layer.name not in leaves:
                    continue
                prefix, _ = leaves[layer.name]
            else:
                prefix = f'nn.{layer.name}'
            gn = layer.custom
            in_channels = gn.parameters['in_channels'].intValue
            weights[f'{prefix}.layer.weight'] = torch.Tensor(gn.weights[0].floatValue).view(in_channels)
            weights[f'{prefix}.layer.bias'] = torch.Tensor(gn.weights[1].floatValue).view(in_channels)
    return weights


def _coreml_romlp(spec, leaves=None):
    weights = {}
    return weights


def _coreml_wav2vec2mask(spec, leaves=None):
    weights = {}
    for emb_layer in (x for x in spec if x.name.endswith('_wave2vec2_emb')):
        name = emb_layer.name.removesuffix('_wave2vec2_emb')
        emb = emb_layer.embedding
        w = torch.Tensor(emb.weights.floatValue)
        if leaves is not None and name in leaves:
            prefix, mod = leaves[name]
            w = w.view_as(mod.mask_emb.weight)
        else:
            prefix = f'nn.{name}'
        weights[f'{prefix}.mask_emb.weight'] = w
    for lin_layer in (x for x in spec if x.name.endswith('_wave2vec2_lin')):
        name = lin_layer.name.removesuffix('_wave2vec2_lin')
        prefix = leaves[name][0] if leaves is not None and name in leaves else f'nn.{name}'
        lin = lin_layer.innerProduct
        weights[f'{prefix}.project_q.weight'] = torch.Tensor(lin.weights.floatValue).view(lin.outputChannels, lin.inputChannels)
        weights[f'{prefix}.project_q.bias'] = torch.Tensor(lin.bias.floatValue)
    return weights


_coreml_parsers = [_coreml_conv, _coreml_rnn, _coreml_lin, _coreml_groupnorm,
                   _coreml_wav2vec2mask, _coreml_romlp]
