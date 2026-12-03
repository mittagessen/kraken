#
# Copyright 2021 Teklia
# Copyright 2021 Benjamin Kiessling
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
align
~~~~~

Legacy API for forced alignment using the network output lattice. New
applications should use the ForcedAlignmentTaskModel from kraken.tasks.
"""
import logging
import warnings

from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Optional

from kraken import rpred
from kraken.lib.bidi import get_display
from kraken.lib.util import open_image
from kraken.containers import BaselineOCRRecord, Segmentation
from kraken.tasks.align import Point, Segment, backtrack, get_trellis, merge_repeats  # NOQA

if TYPE_CHECKING:
    from kraken.lib.models import TorchSeqRecognizer

logger = logging.getLogger('kraken')


def forced_align(doc: Segmentation, model: 'TorchSeqRecognizer', base_dir: Optional[Literal['L', 'R']] = None) -> Segmentation:
    """
    Performs a forced character alignment of text with recognition model
    output activations.

    Argument:
        doc: Parsed document.
        model: Recognition model to use for alignment.

    Returns:
        A Segmentation object where the record's contain the aligned text.
    """
    warnings.warn('`forced_align` is deprecated and will be removed with kraken 8. Use `ForcedAlignmentTaskModel` instead.',
                  DeprecationWarning)
    im = open_image(doc.imagename)
    predictor = rpred.rpred(model, im, doc)

    records = []

    for idx, line in enumerate(doc.lines):
        # convert text to display order
        do_text = get_display(line.text, base_dir=base_dir)
        # encode into labels, ignoring unencodable sequences
        labels = model.codec.encode(do_text).long()
        next(predictor)
        if model.outputs.shape[2] < 2 * len(labels):
            logger.warning(f'Could not align line {idx}. Output sequence length {model.outputs.shape[2]} < '
                           f'{2 * len(labels)} (length of "{line.text}" after encoding).')
            records.append(BaselineOCRRecord('', [], [], line))
            continue
        emission = (model.logits.squeeze(0) / model.temperature).log_softmax(0).T
        trellis = get_trellis(emission, labels)
        path = backtrack(trellis, emission, labels)
        decoded = model.codec.decode(merge_repeats(path, labels))
        pos = [(predictor._scale_val(start, 0, predictor.box.size[0]),
                predictor._scale_val(end, 0, predictor.box.size[0])) for _, start, end, _ in decoded]
        conf = [c for _, _, _, c in decoded]
        records.append(BaselineOCRRecord(''.join(x[0] for x in decoded), pos, conf, line, display_order=True))
    return replace(doc, lines=records)
