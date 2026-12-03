# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Union
from collections.abc import Sequence

import numpy as np
import torch


def buffered_arange(max):
    if not hasattr(buffered_arange, "buf"):
        buffered_arange.buf = torch.LongTensor()
    if max > buffered_arange.buf.numel():
        buffered_arange.buf.resize_(max)
        torch.arange(max, out=buffered_arange.buf)
    return buffered_arange.buf[:max]


def sample_negatives(y, num_samples, num_neg_samples: int):
    B, W, C = y.shape
    y = y.view(-1, C)  # BTC => (BxT)C

    with torch.no_grad():
        if W <= 1:
            neg_idxs = torch.zeros((B, num_neg_samples * num_samples), dtype=torch.long, device=y.device)
        else:
            tszs = torch.arange(num_samples, device=y.device).unsqueeze(-1).expand(-1, num_neg_samples).flatten()
            neg_idxs = torch.randint(low=0, high=W - 1, size=(B, num_neg_samples * num_samples), device=y.device)
            neg_idxs[neg_idxs >= tszs] += 1

    for i in range(1, B):
        neg_idxs[i] += i * W

    negs = y[neg_idxs.view(-1)]
    negs = negs.view(B, num_samples, num_neg_samples, C).permute(2, 0, 1, 3)  # to NxBxTxC
    return negs


def compute_mask_indices(shape: tuple[int, int],
                         mask_prob: float,
                         mask_length: int = 4,
                         mask_min_space: int = 2,
                         seq_len: Union[torch.Tensor, Sequence[int], None] = None) -> np.ndarray:
    """
    Computes random mask spans for a given shape

    Args:
        shape: the shape for which to compute masks.
            should be of size 2 where first element is batch size and 2nd is timesteps
        mask_prob: probability for each token to be chosen as start of the span to be masked. this will be multiplied by
            number of timesteps divided by length of mask span to mask approximately this percentage of all elements.
            however due to overlaps, the actual number will be smaller.
        seq_len: optional per-sample valid sequence lengths so padded tail
            timesteps are never masked.
    """

    bsz, all_sz = shape
    mask = np.full((bsz, all_sz), False)

    if seq_len is not None:
        if isinstance(seq_len, torch.Tensor):
            seq_lens = [max(1, min(int(s), all_sz)) for s in seq_len.tolist()]
        else:
            seq_lens = [max(1, min(int(s), all_sz)) for s in seq_len]
    else:
        seq_lens = [all_sz] * bsz

    mask_idcs = []
    for i in range(bsz):
        sz = seq_lens[i]
        eff_mask_len = min(mask_length, sz)
        num_mask = max(1, int(mask_prob * sz / float(eff_mask_len) + np.random.rand()))
        lengths = np.full(num_mask, eff_mask_len)

        mask_idc = []

        def arrange(s, e, length, keep_length):
            span_start = np.random.randint(s, e - length + 1)
            mask_idc.extend(span_start + k for k in range(length))

            new_parts = []
            if span_start - s - mask_min_space >= keep_length:
                new_parts.append((s, span_start - mask_min_space + 1))
            if e - span_start - length - mask_min_space >= keep_length:
                new_parts.append((span_start + length + mask_min_space, e))
            return new_parts

        parts = [(0, sz)]
        min_length = int(min(lengths))
        for length in sorted(lengths, reverse=True):
            lens = np.fromiter(
                (e - s if e - s >= length + mask_min_space else 0 for s, e in parts),
                int,
            )
            l_sum = np.sum(lens)
            if l_sum == 0:
                break
            probs = lens / l_sum
            c = np.random.choice(len(parts), p=probs)
            s, e = parts.pop(c)
            parts.extend(arrange(s, e, int(length), min_length))

        if len(mask_idc) == 0:
            # Sequence shorter than mask_length + mask_min_space: mask a valid prefix/span within sz
            fallback_len = min(sz, max(1, eff_mask_len))
            span_start = np.random.randint(0, sz - fallback_len + 1)
            mask_idc = list(range(span_start, span_start + fallback_len))

        mask_idc = np.asarray(mask_idc, dtype=int)
        mask_idcs.append(np.unique(mask_idc[mask_idc < sz]))

    # make sure all masks are the same length in the batch by removing masks
    # if they are greater than the min length mask
    min_len = min([len(m) for m in mask_idcs])

    for i, mask_idc in enumerate(mask_idcs):
        if len(mask_idc) > min_len:
            mask_idc = np.random.choice(mask_idc, min_len, replace=False)
        assert len(mask_idc) == min_len
        mask[i, mask_idc] = True

    return mask
