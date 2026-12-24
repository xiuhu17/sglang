"""Image requests share radix pages only where the padded tokens identify them."""

import hashlib
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.embed_types import PositionalEmbeds
from sglang.srt.managers.mm_page_identity import (
    MM_LEGACY_NAMESPACE,
    MM_PAGE_NAMESPACE,
    cross_page_image_spans,
    has_mm_pad_ids,
)
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
    _compute_pad_values,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
from sglang.srt.mem_cache.rust_tree_core.extension import bindings as rust_bindings
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

IMAGE_TOKEN = 9
BACKENDS = ["python", "rust"]
# both bindings: None is the namespace every image request had before
LEGACY, SHARED = None, "shared"


def _identity(name: str) -> bytes:
    return hashlib.sha256(name.encode()).digest()


def _image(name: str, start: int, length: int) -> MultimodalDataItem:
    item = MultimodalDataItem(modality=Modality.IMAGE)
    item.set_identity(_identity(name))
    item.offsets = [(start, start + length - 1)]
    return item


def _request(parts, *, page_size=None, causal=True, **req_kwargs) -> Req:
    """A padded request: an int is that many text tokens, a pair an image span.

    Text depends only on its position, so two requests agree wherever their
    layouts do. page_size binds as the scheduler does; None as it used to.
    """
    tokens, items = array("q"), []
    for part in parts:
        start = len(tokens)
        if isinstance(part, int):
            tokens.extend(100 + i % 50 for i in range(start, start + part))
        else:
            name, length = part
            items.append(_image(name, start, length))
            tokens.extend([IMAGE_TOKEN] * length)
    req = Req(
        rid="r",
        origin_input_text=None,
        origin_input_ids=tokens,
        sampling_params=SamplingParams(),
        **req_kwargs,
    )
    if items:
        mm_inputs = MultimodalInputs(
            mm_items=items, im_token_id=IMAGE_TOKEN, has_causal_image_positions=causal
        )
        req.origin_input_ids = pad_mm_tokens(tokens, mm_inputs)
        req.extend_image_inputs(mm_inputs)
    if page_size is not None:
        req.bind_multimodal_cache_namespace(page_size)
    return req


def _legacy_salt(user_salt, *names) -> str:
    identities = tuple(_identity(name) for name in names)
    return "sglang-mm-v1:" + structured_digest((user_salt, identities)).hex()


def _key(req: Req, length=None) -> RadixKey:
    return RadixKey(
        req.origin_input_ids[:length],
        extra_key=req.extra_key,
        cache_salt=req.cache_salt,
    )


def _cache(backend, page_size, swa=False):
    cfg = CacheConfig(
        page_size=page_size,
        components=(
            (ComponentType.FULL, ComponentType.SWA) if swa else (ComponentType.FULL,)
        ),
        sliding_window_size=page_size if swa else None,
        num_layers=2,
        full_attention_layer_ids=(1,),
        head_num=1,
        head_dim=8,
        kv_size=64 * page_size,
        max_context_len=64 * page_size,
    )
    # build_fixture defaults to an accelerator; these trees hold CPU tensors
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, allocator, _ = build_fixture(cfg, tree_core_backend=backend)
    assert isinstance(cache.tree_core, RustUnifiedTreeCore) == (backend == "rust")
    return cache, allocator


def _alloc(allocator, size):
    """Page-aligned KV slots; a windowed pool pairs each with a window slot."""
    if not hasattr(allocator, "full_attn_allocator"):
        return allocator.alloc(size)
    slots = allocator.full_attn_allocator.alloc(size)
    window_slots = allocator.swa_attn_allocator.alloc(size)
    allocator.full_to_swa_index_mapping[slots] = window_slots
    return slots


def _hits(backend, page_size, turns, binding, swa=False, **req_kwargs):
    """Prefix-hit length of each turn against a real tree holding those before."""
    cache, allocator = _cache(backend, page_size, swa)
    hits = []
    for parts in turns:
        req = _request(
            parts, page_size=page_size if binding is SHARED else None, **req_kwargs
        )
        hit = cache.match_prefix(MatchPrefixParams(key=_key(req))).device_prefix_len
        hits.append(hit)
        cached = len(req.origin_input_ids) // page_size * page_size
        if cached > hit:
            cache.insert(
                InsertParams(key=_key(req, cached), value=_alloc(allocator, cached))
            )
    return hits


def _both(backend, page_size, turns, **kwargs):
    return tuple(
        _hits(backend, page_size, turns, binding, **kwargs)
        for binding in (SHARED, LEGACY)
    )


tree = pytest.mark.parametrize(
    "backend,page_size,swa",
    [
        (backend, page_size, swa)
        for backend in BACKENDS
        for page_size, swa in ((16, False), (16, True), (256, False))
    ],
)


@tree
def test_same_images_keep_hitting_as_before(backend, page_size, swa):
    p = page_size
    turn = [2 * p + 5, ("A", p + 9), 7]
    turns = [turn, turn + [3 * p]]
    cached = (3 * p + 21) // p * p
    assert _both(backend, p, turns, swa=swa) == ([0, cached], [0, cached])


@tree
def test_appended_image_hits_the_pages_before_it(backend, page_size, swa):
    p = page_size
    text = 2 * p + 5
    turns = [
        [text],
        [text, ("A", p + 9), 7],  # the conversation's first image
        [text, ("A", p + 9), 7, p, ("B", 2 * p), 7],
    ]
    with_a = (3 * p + 21) // p * p
    assert _both(backend, p, turns, swa=swa) == ([0, 2 * p, with_a], [0, 0, 0])


@tree
@pytest.mark.parametrize("offset", [0, 1, -4])
def test_different_image_misses_from_its_page(backend, page_size, swa, offset):
    p = page_size
    text = 2 * p + offset % p
    turns = [[text, ("A", p + 9), 2 * p], [text, ("B", p + 9), 2 * p]]
    assert _both(backend, p, turns, swa=swa) == ([0, 2 * p], [0, 0])


@tree
@pytest.mark.parametrize("length", [1, 2, 3])
def test_span_too_short_to_identify_keeps_its_own_namespace(
    backend, page_size, swa, length
):
    p = page_size
    turns = [
        [2 * p],
        [2 * p, ("A", length), 2 * p],
        [2 * p, ("B", length), 2 * p],
        [2 * p, ("A", length), 3 * p],
    ]
    hits = [0, 0, 0, (4 * p + length) // p * p]
    assert _both(backend, p, turns, swa=swa) == (hits, hits)


@tree
def test_image_inserted_between_images(backend, page_size, swa):
    p = page_size
    head = [p + 3, ("A", p + 9), p]
    turns = [
        head + [("B", p + 9), p],
        head + [("X", p + 9), p, ("B", p + 9), p],
        [p + 3, ("X", p + 9), p, ("A", p + 9), p],
    ]
    assert _both(backend, p, turns, swa=swa) == ([0, 3 * p, p], [0, 0, 0])


@tree
def test_swapped_images_miss_from_the_first(backend, page_size, swa):
    p = page_size
    turns = [
        [p + 3, ("A", p + 9), p, ("B", p + 9), p],
        [p + 3, ("B", p + 9), p, ("A", p + 9), p],
    ]
    assert _both(backend, p, turns, swa=swa) == ([0, p], [0, 0])


@tree
def test_repeated_image(backend, page_size, swa):
    p = page_size
    twice = [p + 3, ("A", p + 9), p, ("A", p + 9), p]
    turns = [
        twice,
        twice + [2 * p],
        [p + 3, ("A", p + 9), p, ("B", p + 9), p],
    ]
    cached = (5 * p + 21) // p * p
    assert _both(backend, p, turns, swa=swa) == ([0, cached, 3 * p], [0, cached, 0])


@tree
@pytest.mark.parametrize("offset", [-3, -2, -1])
def test_image_crossing_a_page_is_bound_into_the_salt(backend, page_size, swa, offset):
    """No page holds such an image's four sentinels, so the salt names it."""
    p = page_size
    text = 2 * p + offset % p
    crossing = [text, ("A", p + 9), 7]
    turns = [
        [text],
        crossing,  # leaves the text namespace: nothing to hit yet
        crossing + [p],
        crossing + [p, 5, ("B", p + 9), 7],  # B fits a page: same namespace
        [text, ("C", p + 9), 7],  # another image at the crossing start
    ]
    with_a = (3 * p + offset % p + 16) // p * p
    hits = [0, 0, with_a, with_a + p, 0]
    assert _both(backend, p, turns, swa=swa) == (hits, [0, 0, with_a, 0, 0])


class _HostTier:
    """A real tree whose one cached request was backed up and evicted to host.

    The tree backs up, evicts, matches and plans every load itself. Only the
    copier is a stand-in, since a real one needs CUDA: it hands out device
    slots and records the host slots it was asked to bring back.
    """

    def __init__(self, backend, page_size, parts, binding, swa=False):
        self.page_size = page_size if binding is SHARED else None
        self.cache, self.allocator = _cache(backend, page_size, swa)
        self.loaded = [], []
        core = self.cache.tree_core
        core.set_hicache_enabled()
        core.has_swa_host_pool = swa
        self.cache.cache_controller = SimpleNamespace(
            load=self._load, write_policy="write_through"
        )
        self.cache.load_back_threshold = 0

        req = _request(parts, page_size=self.page_size)
        cached = len(req.origin_input_ids) // page_size * page_size
        self.cache.insert(
            InsertParams(key=_key(req, cached), value=_alloc(self.allocator, cached))
        )
        path = []
        node = self.cache.match_prefix(MatchPrefixParams(key=_key(req))).best_match_node
        while node != self.cache.root_node_handle():
            path.insert(0, node)
            node = core.get_parent_node_id(node)
        # host slot of every cached token, in token order; a window row is
        # named by its token's slot
        self.host_slots = []
        for node in path:
            slots, window_transfers = core.build_backup_spec(node)
            host_slots = slots + 10_000
            for transfers in window_transfers.values():
                for transfer in transfers:
                    transfer.host_indices = transfer.device_indices + 10_000
            core.commit_backup(node, host_slots, window_transfers)
            core.mark_write_through_pending([node], node)
            core.finish_write_through([node], node)
            self.host_slots += host_slots.tolist()
        evicted = self.cache.evict(EvictParams(num_tokens=cached))
        assert evicted.num_tokens_evicted == cached
        assert all(core.is_full_device_evicted(node) for node in path)

    def _load(self, host_indices, node_id, extra_pools, on_allocated):
        full = getattr(self.allocator, "full_attn_allocator", self.allocator)
        device = full.alloc(host_indices.numel())
        on_allocated(device)
        window_slots = []
        for transfer in extra_pools or ():
            transfer.device_indices = self.allocator.swa_attn_allocator.alloc(
                transfer.host_indices.numel()
            )
            window_slots += transfer.host_indices.tolist()
        self.loaded = host_indices.tolist(), window_slots
        return device

    def hits(self, parts):
        """(device, host) prefix-hit lengths of a request."""
        req = _request(parts, page_size=self.page_size)
        matched = self.cache.match_prefix(MatchPrefixParams(key=_key(req)))
        return matched.device_prefix_len, matched.host_hit_length

    def load_back(self, parts):
        """Load a request's host hit as admission does: (KV, window) slots read."""
        req = _request(parts, page_size=self.page_size)
        matched = self.cache.match_prefix(MatchPrefixParams(key=_key(req)))
        self.loaded = [], []
        if matched.host_hit_length > 0:
            assert self.cache.load_back(matched.best_match_node)
        return self.loaded


@tree
@pytest.mark.parametrize(
    "pages,offset,shared_pages",
    [
        (0, 0, 0),  # the image opens the prompt: another image shares nothing
        (2, 0, 2),
        (2, 5, 2),
        (2, -2, 0),  # crosses a page: the salt names it, even the text is apart
    ],
)
def test_host_tier_returns_an_image_page_only_to_its_image(
    backend, page_size, swa, pages, offset, shared_pages
):
    """Pages evicted to host and loaded back hit like pages on the device."""
    p = page_size
    text = pages * p + offset
    cached = (text + 3 * p + 9) // p * p
    first = [text, ("A", p + 9), 2 * p]
    same = first + [p]
    other = [text, ("B", p + 9), 2 * p, p]
    for binding, shared in ((SHARED, shared_pages * p), (LEGACY, 0)):
        # another image comes first: it loads the pages before the image only
        tier = _HostTier(backend, p, first, binding, swa)
        before = tier.host_slots[:shared]
        assert tier.hits(same) == (0, cached)
        assert tier.hits(other) == (0, shared)
        kv, window = tier.load_back(other)
        assert kv == before and set(window) <= set(before)
        assert tier.hits(other) == (shared, 0)
        assert tier.hits(same) == (shared, cached - shared)
        assert tier.load_back(same)[0] == tier.host_slots[shared:]
        assert tier.hits(same) == (cached, 0)
        assert tier.hits(other) == (shared, 0)

        # the image comes back first: another image still misses from its page
        tier = _HostTier(backend, p, first, binding, swa)
        assert tier.load_back(same)[0] == tier.host_slots
        assert tier.hits(same) == (cached, 0)
        # under SWA the pages before it still have window rows on host
        assert sum(tier.hits(other)) == shared
        kv, window = tier.load_back(other)
        assert kv == [] and set(window) <= set(before)
        assert tier.hits(other) == (shared, 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sentinels_equal_in_the_low_32_bits_do_not_alias(backend):
    """Trees and page hashes read all 62 bits of a sentinel, not a narrowed copy."""
    p = 16
    low = MM_PAD_SHIFT_VALUE + 0x1234_5678
    first, second = (
        array("q", [low + (high << 32) + i for i in range(4)] * 4 + [7] * p)
        for high in (1, 2)
    )
    assert all(a & 0xFFFF_FFFF == b & 0xFFFF_FFFF for a, b in zip(first, second))

    cache, allocator = _cache(backend, p)
    cache.insert(InsertParams(key=RadixKey(first), value=allocator.alloc(2 * p)))
    for tokens, hit in ((first, 2 * p), (second, 0)):
        matched = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))
        assert matched.device_prefix_len == hit
    for hash_pages in (
        lambda tokens: get_hash_str(RadixKey(tokens), page_size=p),
        lambda tokens: rust_bindings.get_hash_str(tokens, None, p, False),
    ):
        assert hash_pages(first)[0] != hash_pages(second)[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_text_spelling_pad_sentinels_never_meets_an_image(backend):
    p = 16
    image = _request([p, ("A", p), p], page_size=p)
    spelled = Req(
        rid="text",
        origin_input_text=None,
        origin_input_ids=array("q", image.origin_input_ids),
        sampling_params=SamplingParams(),
    )
    spelled.bind_multimodal_cache_namespace(p)
    assert image.cache_salt is None
    assert spelled.cache_salt == MM_PAGE_NAMESPACE + "raw:"

    for cached, new in ((image, spelled), (spelled, image)):
        cache, allocator = _cache(backend, p)
        cache.insert(InsertParams(key=_key(cached), value=allocator.alloc(3 * p)))
        assert (
            cache.match_prefix(MatchPrefixParams(key=_key(new))).device_prefix_len == 0
        )


def test_cross_page_spans_are_those_whose_first_cycle_crosses():
    p = 16
    for start in range(2 * p, 3 * p):
        req = _request([start, ("A", 8), 3], page_size=p)
        spans = cross_page_image_spans(
            req.origin_input_ids, req.multimodal_inputs.mm_items, p
        )
        crosses = start % p > p - 4
        assert spans == ([(start, _identity("A"))] if crosses else [])
        assert (req.cache_salt is not None) == crosses

    def bound(name, start, salt=None):
        req = _request([start, (name, 8), 3], page_size=p, cache_salt=salt)
        assert req.cache_salt.startswith(MM_PAGE_NAMESPACE + "bound:")
        return req.cache_salt

    # the salt holds what the pages cannot: the user's salt, where, and which
    assert bound("A", 2 * p - 1) == bound("A", 2 * p - 1)
    salts = {
        bound("A", 2 * p - 1),
        bound("B", 2 * p - 1),
        bound("A", 2 * p - 2),
        bound("A", 3 * p - 1),
        bound("A", 2 * p - 1, salt="tenant"),
    }
    assert len(salts) == 5
    # spans a page identifies stay out of it: B starts 4 before a page end
    plain = _request([2 * p - 1, ("A", 8), 3], page_size=p)
    later = _request([2 * p - 1, ("A", 8), 3, 2, ("B", 8), 3], page_size=p)
    assert plain.cache_salt == later.cache_salt


def _edited(edit, parts=(32, ("A", 8), 3)):
    def build():
        req = _request(list(parts))
        edit(req, req.multimodal_inputs.mm_items)
        return req

    return build


def _offsets(offsets):
    return lambda req, items: setattr(items[0], "offsets", offsets)


def _token(position, value):
    return lambda req, items: req.origin_input_ids.__setitem__(position, value)


# requests whose tokens do not prove which image sits where; the image is at 32
UNQUALIFIED = {
    "not declared causal": lambda: _request([32, ("A", 8), 3], causal=False),
    "session": lambda: _request([32, ("A", 8), 3], session_id="s"),
    # a session's later turns carry the session itself and no id
    "session turn": lambda: _request([32, ("A", 8), 3], session=object()),
    "input embeds": lambda: _request([32, ("A", 8), 3], input_embeds=[[0.0]]),
    "positional overrides": lambda: _request(
        [32, ("A", 8), 3],
        positional_embed_overrides=PositionalEmbeds(
            embeds=torch.zeros(1, 1), positions=[0]
        ),
    ),
    "touching spans": lambda: _request([32, ("A", 8), ("B", 8), 3]),
    "offsets one late": _edited(_offsets([(33, 40)])),
    "offsets one early": _edited(_offsets([(31, 38)])),
    "offsets too short": _edited(_offsets([(32, 38)])),
    "offsets past the end": _edited(_offsets([(32, 99)])),
    "offsets one past the last token": _edited(_offsets([(32, 40)]), (32, ("A", 8))),
    "two offsets": _edited(_offsets([(32, 39), (32, 39)])),
    "no offsets": _edited(_offsets(None)),
    "spans out of order": _edited(
        lambda req, items: items.reverse(), (32, ("A", 8), 3, ("B", 8), 3)
    ),
    "another image's sentinels": _edited(
        lambda req, items: items[0].set_identity(_identity("B"))
    ),
    # each of the four sentinels, in the span's second cycle
    **{
        f"sentinel {i} of a cycle off": _edited(_token(36 + i, MM_PAD_SHIFT_VALUE + 5))
        for i in range(4)
    },
    "text inside the span": _edited(_token(37, 7)),
    "sentinel before the span": _edited(_token(3, MM_PAD_SHIFT_VALUE + 5)),
    "smallest pad id before the span": _edited(_token(3, MM_PAD_SHIFT_VALUE)),
    "sentinel after the span": _edited(_token(41, MM_PAD_SHIFT_VALUE)),
    "truncated span": _edited(
        lambda req, items: setattr(req, "origin_input_ids", req.origin_input_ids[:38])
    ),
    "video": _edited(lambda req, items: setattr(items[0], "modality", Modality.VIDEO)),
    "precomputed embedding": _edited(
        lambda req, items: setattr(
            items[0], "format", MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        )
    ),
}


@pytest.mark.parametrize("case", sorted(UNQUALIFIED))
def test_unqualified_request_keeps_its_own_namespace(case):
    req = UNQUALIFIED[case]()
    req.bind_multimodal_cache_namespace()
    own = req.cache_salt
    assert own.startswith(MM_LEGACY_NAMESPACE)
    req.bind_multimodal_cache_namespace(16)
    assert req.cache_salt == own


def test_page_too_small_for_a_pad_cycle_shares_nothing():
    for page_size in (2, 3):
        req = _request([12, ("A", 8), 3], page_size=page_size)
        assert req.cache_salt == _legacy_salt(None, "A")
    # a page of one cycle identifies the span that starts on it
    assert _request([12, ("A", 8), 3], page_size=4).cache_salt is None


def test_smallest_span_and_gap_share():
    # a span of exactly one pad cycle
    assert _request([32, ("A", 4), 3], page_size=16).cache_salt is None
    # a span at position 0, and one text token between two spans
    assert _request([("A", 8), 3], page_size=16).cache_salt is None
    assert _request([32, ("A", 8), 1, ("B", 8), 3], page_size=16).cache_salt is None


def _padded(parts=(32, ("A", 8), 3)):
    req = _request(list(parts))
    return req.origin_input_ids, req.multimodal_inputs.mm_items


def test_spans_need_a_flat_integer_token_array():
    tokens, items = _padded()
    flat = np.asarray(tokens)
    assert cross_page_image_spans(flat, items, 16) == []
    assert cross_page_image_spans(flat.reshape(-1, 1), items, 16) is None
    # float64 cannot tell two 62-bit sentinels apart
    assert cross_page_image_spans(flat.astype(np.float64), items, 16) is None


def test_spans_need_32_byte_identities():
    tokens, items = _padded()
    short = _identity("A")[:16]
    # padded as the sentinels of the 16 bytes would be
    tokens[32:40] = array("q", _compute_pad_values(short) * 2)
    items[0].identity = short
    assert cross_page_image_spans(tokens, items, 16) is None
    items[0].identity = None
    assert cross_page_image_spans(tokens, items, 16) is None


@pytest.mark.parametrize(
    "offset",
    [
        (32, 39, 0),
        pytest.param(bytes([32, 39]), id="bytes"),
        (np.int64(32), 39),
        (32, np.int64(39)),
        (32.0, 39),
        (32, 39.0),
    ],
)
def test_spans_need_offsets_that_are_a_pair_of_ints(offset):
    tokens, items = _padded()
    # msgpack IPC turns the tuple into a list
    items[0].offsets = [[32, 39]]
    assert cross_page_image_spans(tokens, items, 16) == []
    items[0].offsets = [offset]
    assert cross_page_image_spans(tokens, items, 16) is None


def test_no_tokens_hold_no_pad_ids():
    assert not has_mm_pad_ids(array("q"))
    assert not has_mm_pad_ids(array("q", [0, MM_PAD_SHIFT_VALUE - 1]))
    assert has_mm_pad_ids(array("q", [0, MM_PAD_SHIFT_VALUE]))
    assert has_mm_pad_ids(array("q", [MM_PAD_SHIFT_VALUE]))
    assert _request([0], page_size=16).cache_salt is None


@pytest.mark.parametrize("causal", [True, False])
def test_empty_media_list_binds_like_text(causal):
    p = 16
    req = _request([3 * p], cache_salt="tenant")
    req.multimodal_inputs = MultimodalInputs(
        mm_items=[], has_causal_image_positions=causal
    )
    req.bind_multimodal_cache_namespace(p)
    assert req.cache_salt == "tenant"
    req.origin_input_ids[5] = MM_PAD_SHIFT_VALUE
    req.bind_multimodal_cache_namespace(p)
    assert req.cache_salt == MM_PAGE_NAMESPACE + "raw:tenant"


@pytest.mark.parametrize(
    "user_salt",
    [
        MM_LEGACY_NAMESPACE + "0" * 64,
        MM_PAGE_NAMESPACE + "bound:" + "0" * 64,
        MM_PAGE_NAMESPACE + "raw:",
        MM_PAGE_NAMESPACE + "user:" + MM_LEGACY_NAMESPACE,
        MM_PAGE_NAMESPACE,
    ],
)
def test_user_salt_cannot_name_a_reserved_namespace(user_salt):
    p = 16
    text = _request([3 * p], page_size=p, cache_salt=user_salt)
    image = _request([p, ("A", 8), 3], page_size=p, cache_salt=user_salt)
    escaped = MM_PAGE_NAMESPACE + "user:" + user_salt
    assert text.cache_salt == image.cache_salt == escaped
    # escaping an escaped salt gives yet another one
    again = _request([3 * p], page_size=p, cache_salt=escaped)
    assert again.cache_salt == MM_PAGE_NAMESPACE + "user:" + escaped


def test_ordinary_salts_are_kept_and_empty_means_none():
    p = 16
    for user_salt, expected in ((None, None), ("", None), ("tenant", "tenant")):
        text = _request([3 * p], page_size=p, cache_salt=user_salt)
        image = _request([p, ("A", 8), 3], page_size=p, cache_salt=user_salt)
        assert text.cache_salt == image.cache_salt == expected
        spelled = _request([3 * p], cache_salt=user_salt)
        spelled.origin_input_ids[5] = MM_PAD_SHIFT_VALUE
        spelled.bind_multimodal_cache_namespace(p)
        assert spelled.cache_salt == MM_PAGE_NAMESPACE + "raw:" + (expected or "")


def test_binding_depends_only_on_the_request():
    p = 16
    parts = [2 * p - 1, ("A", 8), 3, 4, ("B", 8), 3]
    first, second = (_request(parts, page_size=p) for _ in range(2))
    assert first.cache_salt == second.cache_salt
    for _ in range(2):
        first.bind_multimodal_cache_namespace(p)
        assert first.cache_salt == second.cache_salt
    # falling back and binding again are stable too
    first.bind_multimodal_cache_namespace()
    assert first.cache_salt == _legacy_salt(None, "A", "B")
    first.bind_multimodal_cache_namespace(p)
    assert first.cache_salt == second.cache_salt


class _OtherRadixCache(UnifiedRadixCache):
    pass


# a host tier is a launch flag and the controller it attaches to the tree
_HOST_TIER = dict(cache_controller=object(), enable_hierarchical_cache=True)


def _scheduler(
    page_size=16, tree_page_size=None, tree_type=UnifiedRadixCache, **overrides
):
    tree = object.__new__(tree_type)
    tree.tree_core = SimpleNamespace(page_size=tree_page_size or page_size)
    tree.cache_controller = None
    tree.uocr_doc_reuse = None
    fields = dict(
        tree_cache=tree,
        page_size=page_size,
        disable_radix_cache=False,
        enable_hierarchical_cache=False,
        enable_hicache_storage=False,
        enable_unified_cache_external_linker=False,
        enable_session_radix_cache=False,
        is_hybrid_ssm=False,
        dllm_config=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        uocr_runtime=None,
        waiting_queue=IndexedReqList(ListKind.WAITING),
        processed_tokens_counter=0,
        invariant_checker=MagicMock(),
        _set_or_validate_priority=MagicMock(return_value=True),
        _abort_on_queued_limit=MagicMock(return_value=False),
        _prefetch_kvcache=MagicMock(),
    )
    for name, value in overrides.items():
        if name in ("cache_controller", "uocr_doc_reuse"):
            setattr(tree, name, value)
        else:
            fields[name] = value
    scheduler = SimpleNamespace(**fields)
    scheduler._mm_shared_cache_page_size = lambda: Scheduler._mm_shared_cache_page_size(
        scheduler
    )
    return scheduler


def test_plain_radix_tree_shares_at_its_own_page_size():
    with get_context().override_server_args():
        assert _scheduler(page_size=256)._mm_shared_cache_page_size() == 256


@pytest.mark.parametrize(
    "override",
    [
        dict(tree_type=_OtherRadixCache),
        dict(tree_page_size=32),
        dict(disable_radix_cache=True),
        dict(cache_controller=object()),
        dict(uocr_doc_reuse=object()),
        dict(enable_hierarchical_cache=True),
        dict(enable_hicache_storage=True),
        dict(**_HOST_TIER, enable_hicache_storage=True),
        dict(enable_unified_cache_external_linker=True),
        dict(enable_session_radix_cache=True),
        dict(is_hybrid_ssm=True),
        dict(dllm_config=object()),
        dict(disaggregation_mode=DisaggregationMode.PREFILL),
        dict(disaggregation_mode=DisaggregationMode.DECODE),
    ],
    ids=lambda override: "+".join(override),
)
def test_other_caches_keep_every_image_request_apart(override):
    assert _scheduler(**override)._mm_shared_cache_page_size() is None


def test_host_tier_shares_like_the_device_tree():
    scheduler = _scheduler(page_size=256, **_HOST_TIER)
    with get_context().override_server_args():
        assert scheduler._mm_shared_cache_page_size() == 256


@pytest.mark.parametrize(
    "spec_algorithm",
    [SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DSPARK],
    ids=lambda algorithm: algorithm.name,
)
def test_host_tier_that_only_buffers_keeps_every_image_request_apart(spec_algorithm):
    scheduler = _scheduler(spec_algorithm=spec_algorithm, **_HOST_TIER)
    with get_context().override_server_args(hicache_host_memory_mode="buffer_only"):
        assert scheduler._mm_shared_cache_page_size() is None


def test_host_memory_mode_without_a_host_tier_changes_nothing():
    scheduler = _scheduler(page_size=256)
    with get_context().override_server_args(hicache_host_memory_mode="buffer_only"):
        assert scheduler._mm_shared_cache_page_size() == 256


def test_dspark_draft_shares_like_no_draft():
    scheduler = _scheduler(page_size=256, spec_algorithm=SpeculativeAlgorithm.DSPARK)
    with get_context().override_server_args():
        assert scheduler._mm_shared_cache_page_size() == 256


def test_dspark_draft_over_a_host_tier_shares_like_no_draft():
    scheduler = _scheduler(
        page_size=256, spec_algorithm=SpeculativeAlgorithm.DSPARK, **_HOST_TIER
    )
    with get_context().override_server_args():
        assert scheduler._mm_shared_cache_page_size() == 256


@pytest.mark.parametrize(
    "spec_algorithm",
    [
        algorithm
        for algorithm in SpeculativeAlgorithm
        if algorithm not in (SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DSPARK)
    ]
    + [CustomSpecAlgo("plugin", factory=None)],
    ids=lambda algorithm: algorithm.name,
)
def test_other_drafts_keep_every_image_request_apart(spec_algorithm):
    scheduler = _scheduler(spec_algorithm=spec_algorithm)
    assert scheduler._mm_shared_cache_page_size() is None


@pytest.mark.parametrize(
    "server_args",
    [
        dict(language_only=True),
        dict(encoder_only=True),
        dict(attn_cp_size=2),
        dict(dcp_size=2),
        dict(pp_size=2),
    ],
    ids=lambda server_args: next(iter(server_args)),
)
def test_other_launch_modes_keep_every_image_request_apart(server_args):
    with get_context().override_server_args(**server_args):
        assert _scheduler()._mm_shared_cache_page_size() is None


def _queued_salts(scheduler, p):
    """Salts of a few requests after the scheduler queues them."""
    reserved = MM_LEGACY_NAMESPACE + "0" * 64
    spelled = _request([3 * p])
    spelled.origin_input_ids[5] = MM_PAD_SHIFT_VALUE
    reqs = {
        "text": _request([3 * p]),
        "text, salted": _request([3 * p], cache_salt="tenant"),
        "text, reserved salt": _request([3 * p], cache_salt=reserved),
        "text spelling sentinels": spelled,
        "image": _request([p, ("A", 8), 3]),
        "image, salted": _request([p, ("A", 8), 3], cache_salt="tenant"),
        "image, reserved salt": _request([p, ("A", 8), 3], cache_salt=reserved),
        "image crossing a page": _request([p - 1, ("A", 8), 3]),
        "short image": _request([p, ("A", 1), 3]),
    }
    before = {name: req.cache_salt for name, req in reqs.items()}
    for req in reqs.values():
        Scheduler._add_request_to_queue(scheduler, req)
    assert list(scheduler.waiting_queue) == list(reqs.values())
    return before, {name: req.cache_salt for name, req in reqs.items()}


def test_queueing_binds_the_shared_namespace():
    p = 16
    reserved = MM_LEGACY_NAMESPACE + "0" * 64
    with get_context().override_server_args():
        before, after = _queued_salts(_scheduler(page_size=p), p)
    assert before["image"] == _legacy_salt(None, "A")
    bound = structured_digest((None, ((p - 1, _identity("A")),))).hex()
    assert after == {
        "text": None,
        "text, salted": "tenant",
        "text, reserved salt": MM_PAGE_NAMESPACE + "user:" + reserved,
        "text spelling sentinels": MM_PAGE_NAMESPACE + "raw:",
        "image": None,
        "image, salted": "tenant",
        "image, reserved salt": MM_PAGE_NAMESPACE + "user:" + reserved,
        "image crossing a page": MM_PAGE_NAMESPACE + "bound:" + bound,
        "short image": _legacy_salt(None, "A"),
    }


def test_forcing_the_old_namespace_changes_no_request():
    p = 16
    reserved = MM_LEGACY_NAMESPACE + "0" * 64
    with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(True):
        scheduler = _scheduler(page_size=p)
        assert scheduler._mm_shared_cache_page_size() is None
        before, after = _queued_salts(scheduler, p)
    assert (
        after
        == before
        == {
            "text": None,
            "text, salted": "tenant",
            "text, reserved salt": reserved,
            "text spelling sentinels": None,
            "image": _legacy_salt(None, "A"),
            "image, salted": _legacy_salt("tenant", "A"),
            "image, reserved salt": _legacy_salt(reserved, "A"),
            "image crossing a page": _legacy_salt(None, "A"),
            "short image": _legacy_salt(None, "A"),
        }
    )


def test_causal_flag_survives_ipc_and_merging():
    item = _image("A", 4, 8)
    for flag in (True, False):
        sent = MultimodalProcessorOutput(
            mm_items=[item], im_token_id=IMAGE_TOKEN, has_causal_image_positions=flag
        )
        received = msgspec.msgpack.decode(
            msgspec.msgpack.encode(sent), type=MultimodalProcessorOutput
        )
        assert received.has_causal_image_positions is flag
        assert (
            MultimodalInputs.from_processor_output(received).has_causal_image_positions
            is flag
        )
    assert not MultimodalProcessorOutput(mm_items=[]).has_causal_image_positions
    assert not MultimodalProcessorOutput.from_dict(
        {"mm_items": []}
    ).has_causal_image_positions
    assert MultimodalProcessorOutput.from_dict(
        {"mm_items": [], "has_causal_image_positions": True}
    ).has_causal_image_positions

    def merged(first, second):
        inputs = MultimodalInputs(mm_items=[], has_causal_image_positions=first)
        inputs.merge(MultimodalInputs(mm_items=[], has_causal_image_positions=second))
        return inputs.has_causal_image_positions

    assert merged(True, True)
    assert not merged(True, False)
    assert not merged(False, True)
