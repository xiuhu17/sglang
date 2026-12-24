"""Let image requests share the text radix namespace.

The radix tree grants KV only for whole pages that match token by token from
position 0 within one (extra_key, cache_salt) namespace. An image span is padded
with four 62-bit sentinels derived from its 32-byte identity, so a matched page
that holds a span's first four tokens has compared 248 bits of that identity.
Spans whose first four tokens cross a page boundary are not identified by any
single page; the caller binds those into the request's cache salt instead.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    _compute_pad_values,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat

MM_LEGACY_NAMESPACE = "sglang-mm-v1:"
MM_PAGE_NAMESPACE = "sglang-mm-page-v1:"
_PAD_CYCLE = 4  # sentinels per identity


def has_mm_pad_ids(ids) -> bool:
    """Whether any token lies in the range reserved for pad sentinels."""
    tokens = np.asarray(ids)
    return tokens.size > 0 and bool(tokens.max() >= MM_PAD_SHIFT_VALUE)


def cross_page_image_spans(
    ids, items: Sequence[MultimodalDataItem], page_size: int
) -> Optional[List[Tuple[int, bytes]]]:
    """(start, identity) of every image span whose first pad cycle crosses a page.

    Checks the padded tokens themselves, not the offsets alone. None means the
    tokens do not identify the images and the request must keep a namespace of
    its own: an item that is not one plain image span of at least four
    canonical sentinels, spans out of order or touching, or a sentinel-range
    token outside every span.
    """
    tokens = np.asarray(ids)
    if page_size < _PAD_CYCLE or tokens.ndim != 1 or tokens.dtype.kind not in "iu":
        return None
    crossing = []
    cursor, gap = 0, 0
    for item in items:
        if (
            item.modality != Modality.IMAGE
            or item.format != MultimodalInputFormat.NORMAL
            or not item.offsets
            or len(item.offsets) != 1
            or not isinstance(item.identity, bytes)
            or len(item.identity) != 32
        ):
            return None
        offset = item.offsets[0]
        if not isinstance(offset, (tuple, list)) or len(offset) != 2:
            return None
        start, end = offset
        if type(start) is not int or type(end) is not int:
            return None
        if (
            # a text token between two spans marks where the next one starts
            start < cursor + gap
            or end >= len(tokens)
            or end - start + 1 < _PAD_CYCLE
            or (tokens[cursor:start] >= MM_PAD_SHIFT_VALUE).any()
        ):
            return None
        canonical = _compute_pad_values(item.identity)
        span = tokens[start : end + 1]
        if not all(
            (span[i::_PAD_CYCLE] == pad).all() for i, pad in enumerate(canonical)
        ):
            return None
        if start % page_size + _PAD_CYCLE > page_size:
            crossing.append((start, item.identity))
        cursor, gap = end + 1, 1
    if (tokens[cursor:] >= MM_PAD_SHIFT_VALUE).any():
        return None
    return crossing
