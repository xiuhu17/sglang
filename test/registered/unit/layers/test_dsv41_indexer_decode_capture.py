"""A decode step captures each index layer's top-k as positions of the request:
the conversion from the pool slots the decode indexer selects, a layer at a time
or the index layers of a compress ratio at once."""

import os
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    _decode_capture_groups,
    _page_indices_to_raw_indices,
)
from sglang.srt.state_capturer import indexer_topk
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.indexer_topk import (
    IndexerTopkCapturer,
    NvmeMmapHostCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

INT32_MAX = torch.iinfo(torch.int32).max
# The index layers of a model and their compress ratios: capture slots 0 to 7.
INDEX_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
COMPRESS_RATIOS = [2 if layer < 20 else 1 for layer in range(37)]
TOPK = 16
# The page table of each ratio: its width in pages, and the slots of a page.
PAGE_TABLES = {1: (9, 64), 2: (5, 32)}
# What a server is started with.
GROUP_DECODE_ENV = "SGLANG_INDEXER_GROUP_DECODE_CONVERSION"
CHECK_GROUP_DECODE_ENV = "SGLANG_INDEXER_CHECK_GROUP_DECODE_CONVERSION"


def _metadata(page_table, seq_lens, page_size=64):
    return SimpleNamespace(
        page_table=torch.as_tensor(page_table, dtype=torch.int32),
        compressed_seq_lens=torch.as_tensor(seq_lens, dtype=torch.int32),
        compressed_page_size=page_size,
    )


def _reference(out_page_indices, metadata):
    """One element at a time: the page of a slot is the request's i-th page, so
    the position is i pages and the slot's offset in its page; -1 unless the
    request owns the page and is that long."""
    page_size = metadata.compressed_page_size
    seq_lens = metadata.compressed_seq_lens.reshape(-1).tolist()
    out = []
    for row, seq_len in enumerate(seq_lens):
        owned = metadata.page_table[row].tolist()[: -(-seq_len // page_size)]
        assert len(set(owned)) == len(owned), "a request's pages are distinct"
        logical = {page: i for i, page in enumerate(owned)}
        positions = []
        for slot in out_page_indices[row].tolist():
            position = -1
            if slot >= 0 and slot // page_size in logical:
                position = logical[slot // page_size] * page_size + slot % page_size
            positions.append(position if position < seq_len else -1)
        out.append(positions)
    return out


def _random_step(generator, *, rows, width, topk, page_size, pool_pages=4096):
    """The page table and lengths of ``rows`` requests, and a top-k of each whose
    slots are of its own pages, of other pages, past its length, and padding."""
    seq_lens = torch.randint(0, width * page_size + 1, (rows,), generator=generator)
    table = torch.stack(
        [torch.randperm(pool_pages, generator=generator)[:width] for _ in range(rows)]
    )
    used = (seq_lens[:, None] + page_size - 1) // page_size
    # The engine leaves the entries past a request's pages zero.
    table[torch.arange(width)[None, :] >= used] = 0
    slots = _random_slots(generator, table, topk, page_size, pool_pages)
    return _metadata(table, seq_lens, page_size), slots


def _random_slots(generator, table, topk, page_size, pool_pages=4096):
    rows, width = table.shape
    position = torch.randint(0, width * page_size, (rows, topk), generator=generator)
    slots = table.gather(1, position // page_size) * page_size + position % page_size
    kind = torch.randint(0, 8, (rows, topk), generator=generator)
    other = torch.randint(0, pool_pages * page_size, (rows, topk), generator=generator)
    slots = torch.where(kind == 0, other, slots)
    slots = torch.where(kind == 1, -1, slots)
    return slots.to(torch.int32)


def _random_decode_step(
    generator,
    rows,
    *,
    layers=INDEX_LAYERS,
    compress_ratios=COMPRESS_RATIOS,
    lens_shape=None,
    device="cpu",
):
    """What a decode forward of ``rows`` rows has of each compress ratio: its page
    table and lengths, the buffer its index layers select into, and what each of
    them selects."""
    step = {}
    for ratio, (width, page_size) in PAGE_TABLES.items():
        metadata, _ = _random_step(
            generator, rows=rows, width=width, topk=1, page_size=page_size
        )
        metadata.page_table = metadata.page_table.to(device)
        metadata.compressed_seq_lens = metadata.compressed_seq_lens.reshape(
            lens_shape or rows
        ).to(device)
        selected = {
            layer: _random_slots(generator, metadata.page_table.cpu(), TOPK, page_size)
            for layer in layers
            if compress_ratios[layer] == ratio
        }
        # A buffer of more rows than the forward's, as a smaller batch has: the
        # rows past its own are not what it selected.
        buffer = torch.full((rows + 3, TOPK), 3, dtype=torch.int32, device=device)
        step[ratio] = SimpleNamespace(
            metadata=metadata,
            buffer=buffer,
            selected={layer: slots.to(device) for layer, slots in selected.items()},
        )
    return step


def _step_reference(step, layer):
    (of_ratio,) = (of_ratio for of_ratio in step.values() if layer in of_ratio.selected)
    return _reference(of_ratio.selected[layer], of_ratio.metadata)


class _Rank:
    """The attention backend of a rank that keeps the captured rows, and its
    capturer: the index layers capture at slots in their order."""

    MAX_ROWS = 12

    def __init__(
        self,
        *,
        groups,
        check=False,
        layers=INDEX_LAYERS,
        compress_ratios=COMPRESS_RATIOS,
        device="cpu",
        host_cache=None,
    ):
        self.layers = layers
        self.compress_ratios = compress_ratios
        self.backend = object.__new__(DeepseekV4AttnBackend)
        self.backend._indexer_capturer_slots = {
            layer: slot for slot, layer in enumerate(layers)
        }
        self.backend._decode_capture_groups = _decode_capture_groups(
            layers, compress_ratios, range(len(compress_ratios))
        )
        self.capturer = IndexerTopkCapturer.__new__(IndexerTopkCapturer)
        BaseTopkCapturer.__init__(
            self.capturer,
            64,
            self.MAX_ROWS,
            len(layers),
            TOPK,
            device,
            "test",
            allocate_host_cache=False,
            host_cache=host_cache,
        )
        self.capturer.sort_rows = True
        self.capturer.groups_decode = groups
        self.capturer.unconverted_decode_topk = {}
        if check:
            self.capturer.decode_conversion_check = torch.zeros(
                2, dtype=torch.int64, device=device
            )
            self.capturer._check_logged_at = time.monotonic()
        self.rows = self.capturer.device_cache.buffer
        # What no conversion gives: a row that was not captured.
        self.rows.fill_(-7)

    def capture(self, layer, of_ratio):
        """The index layer selects into the buffer of its ratio, and captures."""
        selected = of_ratio.selected[layer]
        of_ratio.buffer[: selected.shape[0]] = selected
        with patch.object(
            indexer_topk, "get_global_indexer_capturer", return_value=self.capturer
        ):
            self.backend._capture_low_ratio_decode_topk(
                layer,
                SimpleNamespace(
                    out_page_indices=of_ratio.buffer,
                    paged_metadata=of_ratio.metadata,
                    compress_ratio=self.compress_ratios[layer],
                ),
            )

    def decode(self, step):
        for layer in self.layers:
            self.capture(layer, step[self.compress_ratios[layer]])

    def end_forward(self, slots):
        """The end of a forward that wrote the pool ``slots``."""
        self.capturer.on_forward_end(
            forward_batch=SimpleNamespace(
                out_cache_loc=torch.as_tensor(slots), out_cache_loc_virtual=None
            ),
            can_run_graph=False,
            cuda_graph_batch=None,
        )


class TestPageIndicesToRawIndices(CustomTestCase):
    def test_a_slot_is_the_position_of_its_page_in_the_request(self):
        metadata = _metadata([[5, 0, 9, 0, 0], [2, 0, 0, 0, 0]], [130, 10])
        slots = torch.tensor(
            [
                [0 * 64 + 7, 9 * 64 + 1, 5 * 64 + 63, -1],
                [2 * 64 + 9, 2 * 64 + 11, 0 * 64 + 0, -1],
            ],
            dtype=torch.int32,
        )

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.dtype, torch.int32)
        self.assertEqual(
            raw.tolist(),
            [
                # Page 0 is the first request's second page.
                [1 * 64 + 7, 2 * 64 + 1, 0 * 64 + 63, -1],
                # The second request has 10 positions, and page 0 is not its page:
                # the zeros of its table are unused entries.
                [0 * 64 + 9, -1, -1, -1],
            ],
        )
        self.assertEqual(raw.tolist(), _reference(slots, metadata))

    def test_a_slot_of_no_page_of_the_request_is_invalid(self):
        metadata = _metadata([[7, 3, 0, 0]], [2 * 64])
        slots = torch.tensor(
            [
                [
                    3 * 64,  # its second page
                    4 * 64,  # between its pages
                    1 * 64,  # below its pages
                    8 * 64 + 5,  # above its pages
                    0,  # an unused entry of its table
                    INT32_MAX,
                    INT32_MAX - 63,  # the page the unused entries sort as
                ]
            ],
            dtype=torch.int32,
        )

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[64, -1, -1, -1, -1, -1, -1]])

    def test_a_position_past_the_length_is_invalid(self):
        # 70 positions: the second page holds 6 of them.
        metadata = _metadata([[4, 6, 8]], [70])
        slots = torch.tensor(
            [[6 * 64 + 5, 6 * 64 + 6, 6 * 64 + 63, 8 * 64, 4 * 64 + 63]],
            dtype=torch.int32,
        )

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[69, -1, -1, -1, 63]])

    def test_padding_is_invalid_whatever_the_request_owns(self):
        # A request owning page 0 from slot 0: padding is not its first position.
        metadata = _metadata([[0, 1]], [128])
        slots = torch.tensor([[-1, 0, -64, -(2**31)]], dtype=torch.int32)

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[-1, 0, -1, -1]])

    def test_a_request_without_positions_has_no_valid_slot(self):
        metadata = _metadata([[0, 0], [3, 0]], [0, 1])
        slots = torch.tensor([[0, 5], [3 * 64, 3 * 64 + 1]], dtype=torch.int32)

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[-1, -1], [0, -1]])

    def test_rows_are_those_of_the_lengths(self):
        # The top-k buffer and the page table are those of the largest batch.
        metadata = _metadata([[2, 5], [9, 4], [1, 1]], [100, 128])
        slots = torch.tensor(
            [[5 * 64 + 1, 2 * 64], [4 * 64 + 2, 9 * 64 + 3], [64, 65], [7, 7]],
            dtype=torch.int32,
        )

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[65, 0], [66, 3]])

    def test_lengths_of_any_shape_are_one_row_each(self):
        # A verify forward has a row per draft token: its lengths are [requests, tokens].
        table = [[2, 5], [2, 5], [9, 4], [9, 4]]
        slots = torch.tensor(
            [[5 * 64], [5 * 64 + 1], [4 * 64 + 2], [4 * 64 + 3]], dtype=torch.int32
        )

        raw = _page_indices_to_raw_indices(
            slots, _metadata(table, [[65, 66], [66, 68]])
        )

        self.assertEqual(raw.tolist(), [[64], [65], [-1], [67]])

    def test_no_rows_and_no_pages(self):
        no_rows = _metadata(torch.zeros((3, 4)), torch.zeros((0,)))
        slots = torch.full((3, 5), 7, dtype=torch.int32)
        self.assertEqual(
            tuple(_page_indices_to_raw_indices(slots, no_rows).shape), (0, 5)
        )

        no_pages = _metadata(torch.zeros((2, 0)), [3, 9])
        raw = _page_indices_to_raw_indices(slots, no_pages)
        self.assertEqual(raw.dtype, torch.int32)
        self.assertEqual(raw.tolist(), [[-1] * 5] * 2)

    def test_a_request_of_more_pages_than_the_table_is_wide(self):
        metadata = _metadata([[6, 2]], [5 * 64])
        slots = torch.tensor([[2 * 64 + 9, 6 * 64, 3 * 64, 7 * 64]], dtype=torch.int32)

        raw = _page_indices_to_raw_indices(slots, metadata)

        # The last slot is of a page above every entry of the table.
        self.assertEqual(raw.tolist(), [[64 + 9, 0, -1, -1]])

    def test_the_last_slots_of_the_pool(self):
        last_page = INT32_MAX // 64 - 1
        metadata = _metadata([[1, last_page, 0]], [2 * 64])
        slots = torch.tensor(
            [[last_page * 64 + 63, last_page * 64, 64 + 1]], dtype=torch.int32
        )

        raw = _page_indices_to_raw_indices(slots, metadata)

        self.assertEqual(raw.tolist(), [[127, 64, 1]])

    def test_random_steps_match_the_reference(self):
        generator = torch.Generator().manual_seed(0)
        valid = 0
        # Widths as the two compression ratios of a model have, and small ones
        # whose every page is hit.
        for rows, width, topk, page_size in (
            (1, 1, 8, 64),
            (3, 2, 16, 64),
            (8, 5, 64, 64),
            (5, 7, 512, 16),
            (16, 33, 512, 64),
            (4, 128, 512, 64),
            (2, 256, 2560, 64),
        ):
            for _ in range(6):
                metadata, slots = _random_step(
                    generator, rows=rows, width=width, topk=topk, page_size=page_size
                )
                raw = _page_indices_to_raw_indices(slots, metadata)
                self.assertEqual(raw.dtype, torch.int32)
                self.assertEqual(raw.tolist(), _reference(slots, metadata))
                valid += int((raw >= 0).sum())
        # The steps are of both kinds of slot.
        self.assertGreater(valid, 20_000)

    def test_the_inputs_are_left_as_they_were(self):
        generator = torch.Generator().manual_seed(1)
        metadata, slots = _random_step(
            generator, rows=6, width=9, topk=64, page_size=64
        )
        before = (
            slots.clone(),
            metadata.page_table.clone(),
            metadata.compressed_seq_lens.clone(),
        )

        _page_indices_to_raw_indices(slots, metadata)

        self.assertTrue(torch.equal(slots, before[0]))
        self.assertTrue(torch.equal(metadata.page_table, before[1]))
        self.assertTrue(torch.equal(metadata.compressed_seq_lens, before[2]))


class TestDecodeCaptureGroups(CustomTestCase):
    def test_the_index_layers_of_each_ratio_in_their_order(self):
        self.assertEqual(
            _decode_capture_groups(INDEX_LAYERS, COMPRESS_RATIOS, range(37)),
            {2: (2, 8, 14), 1: (20, 24, 28, 32, 36)},
        )
        self.assertEqual(
            _decode_capture_groups([5, 1, 3, 2], [0, 1, 2, 1, 4, 2], range(6)),
            {1: (1, 3), 2: (2, 5)},
        )
        # The slots of the capturer, by layer.
        self.assertEqual(
            _decode_capture_groups({3: 0, 1: 1}, [0, 4, 0, 4], range(4)), {4: (1, 3)}
        )

    def test_the_layers_a_runner_runs(self):
        """A pipeline stage runs a range of the layers."""
        for layers, groups in (
            (range(0, 14), {2: (2, 8)}),
            (range(14, 25), {2: (14,), 1: (20, 24)}),
            (range(25, 37), {1: (28, 32, 36)}),
            (range(8, 9), {2: (8,)}),
            (range(9, 14), {}),
        ):
            with self.subTest(layers):
                self.assertEqual(
                    _decode_capture_groups(INDEX_LAYERS, COMPRESS_RATIOS, layers),
                    groups,
                )

    def test_a_runner_that_captures_no_layer(self):
        # A draft runner, whose model may have no ratios.
        self.assertEqual(_decode_capture_groups({}, (), range(1)), {})


class TestGroupedDecodeCapture(CustomTestCase):
    """SGLANG_INDEXER_GROUP_DECODE_CONVERSION: the rows are those of converting
    each layer, the conversion that the tests above are of."""

    def _assert_step_captured(self, rank, step, rows):
        for slot, layer in enumerate(rank.layers):
            self.assertEqual(
                rank.rows[:rows, slot].tolist(), _step_reference(step, layer), layer
            )

    def test_the_rows_are_those_of_converting_each_layer(self):
        generator = torch.Generator().manual_seed(2)
        per_layer, grouped = _Rank(groups=False), _Rank(groups=True)
        valid = 0
        # Batches that grow and shrink: a row past the forward's is an earlier one's.
        for rows in (1, 5, 12, 3, 12, 7, 2, 9):
            step = _random_decode_step(generator, rows)

            per_layer.decode(step)
            grouped.decode(step)

            self.assertEqual(grouped.rows.dtype, torch.int32)
            self.assertTrue(torch.equal(grouped.rows, per_layer.rows))
            self._assert_step_captured(grouped, step, rows)
            self.assertEqual(grouped.capturer.unconverted_decode_topk, {1: [], 2: []})
            valid += int((grouped.rows[:rows] >= 0).sum())
        self.assertGreater(valid, 2_000)
        self.assertEqual(per_layer.capturer.unconverted_decode_topk, {})

    def test_a_verify_has_a_row_for_each_draft_token(self):
        generator = torch.Generator().manual_seed(3)
        per_layer, grouped = _Rank(groups=False), _Rank(groups=True)
        step = _random_decode_step(generator, 6, lens_shape=(2, 3))

        per_layer.decode(step)
        grouped.decode(step)

        self.assertTrue(torch.equal(grouped.rows, per_layer.rows))
        self._assert_step_captured(grouped, step, 6)
        self.assertTrue((grouped.rows[6:] == -7).all())

    def test_the_last_index_layer_of_a_ratio_converts_its_layers(self):
        generator = torch.Generator().manual_seed(4)
        # The layers of the two ratios in turn.
        layers, ratios = (1, 2, 3, 4, 5), [0, 2, 1, 2, 1, 2]
        step = _random_decode_step(generator, 4, layers=layers, compress_ratios=ratios)
        rank = _Rank(groups=True, layers=layers, compress_ratios=ratios)
        kept = rank.capturer.unconverted_decode_topk

        for layer in (1, 2, 3):
            rank.capture(layer, step[ratios[layer]])
            self.assertTrue((rank.rows == -7).all(), layer)
        self.assertEqual([of_layer.layer_id for of_layer in kept[2]], [1, 3])
        self.assertEqual([of_layer.layer_id for of_layer in kept[1]], [2])
        # The rows of the forward, of the buffer's.
        self.assertEqual(kept[2][0].page_indices.shape, (4, TOPK))

        rank.capture(4, step[1])  # the last of ratio 1
        self.assertEqual(kept[1], [])
        self.assertEqual([of_layer.layer_id for of_layer in kept[2]], [1, 3])
        not_captured = [[-7] * TOPK] * 4
        for slot, layer in enumerate(layers):
            self.assertEqual(
                rank.rows[:4, slot].tolist(),
                _step_reference(step, layer) if layer in (2, 4) else not_captured,
            )

        rank.capture(5, step[2])  # the last of ratio 2
        self.assertEqual(kept, {1: [], 2: []})
        self._assert_step_captured(rank, step, 4)

    def test_a_layer_keeps_what_it_selected_not_the_buffer(self):
        """The index layers of a ratio select into one buffer."""
        generator = torch.Generator().manual_seed(5)
        step = _random_decode_step(generator, 4)
        rank = _Rank(groups=True)

        rank.decode(step)

        first, last = rank.rows[:4, 0], rank.rows[:4, 2]
        self.assertEqual(first.tolist(), _step_reference(step, 2))
        self.assertEqual(last.tolist(), _step_reference(step, 14))
        self.assertNotEqual(first.tolist(), last.tolist())

    def test_no_rows(self):
        per_layer, grouped = _Rank(groups=False), _Rank(groups=True)
        step = {
            ratio: SimpleNamespace(
                metadata=_metadata(torch.zeros((0, width)), [], page_size),
                buffer=torch.full((3, TOPK), 3, dtype=torch.int32),
                selected={
                    layer: torch.zeros((0, TOPK), dtype=torch.int32)
                    for layer in INDEX_LAYERS
                    if COMPRESS_RATIOS[layer] == ratio
                },
            )
            for ratio, (width, page_size) in PAGE_TABLES.items()
        }

        per_layer.decode(step)
        grouped.decode(step)

        self.assertTrue((grouped.rows == -7).all())
        self.assertTrue(torch.equal(grouped.rows, per_layer.rows))
        self.assertEqual(grouped.capturer.unconverted_decode_topk, {1: [], 2: []})

    def test_the_host_cache_stores_the_same_bytes(self):
        generator = torch.Generator().manual_seed(6)
        with tempfile.TemporaryDirectory() as tmp:
            caches = [
                NvmeMmapHostCache(
                    64,
                    len(INDEX_LAYERS),
                    TOPK,
                    name,
                    cache_dir=tmp,
                    evict_interval_bytes=0,
                )
                for name in ("per_layer", "grouped")
            ]
            self.addCleanup(lambda: [cache.destroy() for cache in caches])
            per_layer = _Rank(groups=False, host_cache=caches[0])
            grouped = _Rank(groups=True, host_cache=caches[1])
            slot = 0
            for rows in (4, 12, 1, 7):
                step = _random_decode_step(generator, rows)
                slots = list(range(slot, slot + rows))
                slot += rows
                for rank in (per_layer, grouped):
                    rank.decode(step)
                    rank.end_forward(slots)

            stored = [Path(cache._path).read_bytes() for cache in caches]
            self.assertEqual(stored[0], stored[1])
            self.assertGreater(len(stored[0].strip(b"\0")), 24 * len(INDEX_LAYERS) * 4)
            self.assertTrue(
                torch.equal(caches[0].buffer[:slot], caches[1].buffer[:slot])
            )

    def test_a_layer_out_of_the_order_of_its_ratio_raises(self):
        generator = torch.Generator().manual_seed(7)
        step = _random_decode_step(generator, 4)
        for name, layers in (
            ("the second layer first", (8,)),
            ("the last layer first", (14,)),
            ("a layer twice", (2, 2)),
            ("a layer skipped", (2, 14)),
            ("the first layer again", (2, 8, 2)),
            ("a layer of the other ratio's layers", (20, 2, 24, 8, 36)),
        ):
            with self.subTest(name):
                rank = _Rank(groups=True)
                for layer in layers[:-1]:
                    rank.capture(layer, step[COMPRESS_RATIOS[layer]])

                with self.assertRaisesRegex(
                    RuntimeError, "decode capture of the index"
                ):
                    rank.capture(layers[-1], step[COMPRESS_RATIOS[layers[-1]]])

                self.assertTrue((rank.rows == -7).all())

    def test_a_layer_of_a_ratio_without_index_layers_raises(self):
        generator = torch.Generator().manual_seed(8)
        step = _random_decode_step(generator, 4)
        rank = _Rank(groups=True)
        rank.backend._decode_capture_groups = {2: (2, 8, 14)}

        with self.assertRaisesRegex(RuntimeError, r"layer 20 of compress ratio 1 "):
            rank.capture(20, step[1])

    def test_layers_of_two_forwards_are_not_converted_together(self):
        """Each forward has its own page table and lengths."""
        generator = torch.Generator().manual_seed(9)
        step, later = (_random_decode_step(generator, 4) for _ in range(2))
        rank = _Rank(groups=True)
        rank.capture(2, step[2])
        rank.capture(8, step[2])

        with self.assertRaisesRegex(RuntimeError, r"layer 14 .* after layers \[2, 8\]"):
            rank.capture(14, later[2])

        self.assertTrue((rank.rows == -7).all())

    def test_a_forward_that_ends_with_layers_to_convert_raises(self):
        generator = torch.Generator().manual_seed(10)
        step = _random_decode_step(generator, 4)
        with tempfile.TemporaryDirectory() as tmp:
            cache = NvmeMmapHostCache(
                64,
                len(INDEX_LAYERS),
                TOPK,
                "test",
                cache_dir=tmp,
                evict_interval_bytes=0,
            )
            self.addCleanup(cache.destroy)
            rank = _Rank(groups=True, host_cache=cache)
            for layer in INDEX_LAYERS[:-1]:
                rank.capture(layer, step[COMPRESS_RATIOS[layer]])

            with self.assertRaisesRegex(
                RuntimeError, r"left to convert \(layers by compress ratio: \{1: 4\}\)"
            ):
                rank.end_forward([0, 1, 2, 3])
            # Nothing of the forward is stored.
            self.assertFalse(cache.buffer[:4].any())

            rank.capture(36, step[1])
            rank.end_forward([0, 1, 2, 3])
            self.assertTrue(cache.buffer[:4].any())

    def test_a_prefill_captures_its_positions_as_they_are(self):
        rank = _Rank(groups=True)
        positions = torch.arange(3 * TOPK, dtype=torch.int32).reshape(3, TOPK)

        with patch.object(
            indexer_topk, "get_global_indexer_capturer", return_value=rank.capturer
        ):
            rank.backend._capture_low_ratio_prefill_topk(8, positions)

        self.assertTrue(torch.equal(rank.rows[:3, 1], positions))
        self.assertEqual(rank.capturer.unconverted_decode_topk, {})

    def test_a_rank_without_a_device_cache_keeps_nothing(self):
        generator = torch.Generator().manual_seed(11)
        rank = _Rank(groups=True)
        rank.capturer.device_cache = None

        rank.decode(_random_decode_step(generator, 4))

        self.assertEqual(rank.capturer.unconverted_decode_topk, {})

    def _replayed_steps(self, device, *, graph):
        """Forwards that read the same buffers, as the replays of a captured graph
        do: each has its own page table, lengths and selection."""
        generator = torch.Generator().manual_seed(12)
        rows, steps = 6, 5
        per_layer = _Rank(groups=False, device=device)
        grouped = _Rank(groups=True, check=True, device=device)
        buffers = _random_decode_step(generator, rows, device=device)
        if graph:
            grouped.decode(buffers)
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                grouped.decode(buffers)
            forward = captured.replay
        else:

            def forward():
                grouped.decode(buffers)

        grouped.rows.fill_(-7)
        grouped.capturer.decode_conversion_check.zero_()

        for _ in range(steps):
            step = _random_decode_step(generator, rows)
            for ratio, of_ratio in step.items():
                kept = buffers[ratio]
                kept.metadata.page_table.copy_(of_ratio.metadata.page_table)
                kept.metadata.compressed_seq_lens.copy_(
                    of_ratio.metadata.compressed_seq_lens
                )
                for layer, slots in of_ratio.selected.items():
                    kept.selected[layer].copy_(slots)

            forward()
            per_layer.decode(buffers)

            self.assertTrue(torch.equal(grouped.rows, per_layer.rows))
            self._assert_step_captured(grouped, step, rows)
        self.assertEqual(
            grouped.capturer.decode_conversion_check.tolist(),
            [steps * rows * TOPK * len(INDEX_LAYERS), 0],
        )

    def test_forwards_that_read_the_same_buffers(self):
        self._replayed_steps("cpu", graph=False)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_the_replays_of_a_captured_graph(self):
        self._replayed_steps("cuda", graph=True)


class TestGroupedDecodeCaptureCheck(CustomTestCase):
    """SGLANG_INDEXER_CHECK_GROUP_DECODE_CONVERSION."""

    def test_every_element_is_compared(self):
        generator = torch.Generator().manual_seed(13)
        rank = _Rank(groups=True, check=True)
        compared = 0
        for rows in (4, 12, 1):
            rank.decode(_random_decode_step(generator, rows))
            compared += rows * TOPK * len(INDEX_LAYERS)

            self.assertEqual(
                rank.capturer.decode_conversion_check.tolist(), [compared, 0]
            )

    def test_the_elements_that_differ_are_counted(self):
        generator = torch.Generator().manual_seed(14)
        step = _random_decode_step(generator, 4)
        convert = _page_indices_to_raw_indices

        def convert_at_once_wrongly(out_page_indices, metadata):
            raw = convert(out_page_indices, metadata)
            if out_page_indices.shape[1] > TOPK:
                # Of the second index layer of the ratio.
                raw[1, TOPK + 2] += 1
                raw[3, TOPK + 5] = -1 if raw[3, TOPK + 5] >= 0 else 0
            return raw

        rank = _Rank(groups=True, check=True)
        with patch.object(
            deepseek_v4_backend, "_page_indices_to_raw_indices", convert_at_once_wrongly
        ):
            rank.decode(step)

        self.assertEqual(
            rank.capturer.decode_conversion_check.tolist(),
            [4 * TOPK * len(INDEX_LAYERS), 4],
        )
        # What is captured is the conversion at once.
        self.assertNotEqual(rank.rows[:4, 1].tolist(), _step_reference(step, 8))
        self.assertEqual(rank.rows[:4, 0].tolist(), _step_reference(step, 2))

    def test_the_counts_are_logged_from_time_to_time(self):
        generator = torch.Generator().manual_seed(15)
        with tempfile.TemporaryDirectory() as tmp:
            cache = NvmeMmapHostCache(
                64,
                len(INDEX_LAYERS),
                TOPK,
                "test",
                cache_dir=tmp,
                evict_interval_bytes=0,
            )
            self.addCleanup(cache.destroy)
            rank = _Rank(groups=True, check=True, host_cache=cache)
            rank.decode(_random_decode_step(generator, 4))

            with self.assertNoLogs(indexer_topk.logger):
                rank.end_forward([0, 1, 2, 3])

            rank.capturer._check_logged_at -= indexer_topk._HOLD_LOG_INTERVAL_SECS
            with self.assertLogs(indexer_topk.logger, "INFO") as logs:
                rank.end_forward([0, 1, 2, 3])
            self.assertEqual(
                [(record.levelname, record.getMessage()) for record in logs.records],
                [
                    (
                        "INFO",
                        "IndexerTopkCapturer decode conversion check: 512 elements "
                        "compared, 0 differ",
                    )
                ],
            )
            with self.assertNoLogs(indexer_topk.logger):
                rank.end_forward([0, 1, 2, 3])

            rank.capturer.decode_conversion_check[1] = 3
            rank.capturer._check_logged_at -= indexer_topk._HOLD_LOG_INTERVAL_SECS
            with self.assertLogs(indexer_topk.logger, "INFO") as logs:
                rank.end_forward([0, 1, 2, 3])
            self.assertEqual(
                [(record.levelname, record.getMessage()) for record in logs.records],
                [
                    (
                        "ERROR",
                        "IndexerTopkCapturer decode conversion check: 512 elements "
                        "compared, 3 differ",
                    )
                ],
            )


class TestGroupDecodeSwitch(CustomTestCase):
    def _capturer(self, env, *, keeps_rows=True):
        """The capturer of a rank started with ``env``."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with ExitStack() as stack:
            stack.enter_context(
                patch.dict(os.environ, {"SGLANG_INDEXER_NVME_CACHE_DIR": tmp.name})
            )
            for name in (GROUP_DECODE_ENV, CHECK_GROUP_DECODE_ENV):
                os.environ.pop(name, None)
            os.environ.update(env)
            for name, value in (
                (
                    "get_exec",
                    SimpleNamespace(
                        features=SimpleNamespace(indexer_topk_encoding="base64_int32")
                    ),
                ),
                ("get_schedule", SimpleNamespace(chunked_prefill_size=0)),
                ("max_prefill_buffer_tokens", 4),
                ("max_speculative_num_draft_tokens", None),
                ("is_scheduler_io_rank", keeps_rows),
            ):
                stack.enter_context(
                    patch.object(indexer_topk, name, return_value=value)
                )
            capturer = IndexerTopkCapturer(
                num_tokens=8,
                num_indexer_layers=2,
                index_topk=4,
                max_running_requests=2,
                device="cpu",
            )
        self.addCleanup(capturer.destroy)
        return capturer

    def test_a_layer_at_a_time_unless_set(self):
        capturer = self._capturer({})

        self.assertFalse(capturer.groups_decode)
        self.assertIsNone(capturer.decode_conversion_check)
        self.assertEqual(capturer.unconverted_decode_topk, {})

    def test_set(self):
        with self.assertLogs(indexer_topk.logger, "INFO") as logs:
            capturer = self._capturer({GROUP_DECODE_ENV: "1"})

        self.assertTrue(capturer.groups_decode)
        self.assertIsNone(capturer.decode_conversion_check)
        self.assertEqual(
            [line for line in logs.output if "IndexerTopkCapturer" in line],
            [
                "INFO:sglang.srt.state_capturer.indexer_topk:IndexerTopkCapturer "
                "converts the decode top-k of the index layers of a compress ratio "
                "at once"
            ],
        )

    def test_set_with_the_check(self):
        with self.assertLogs(indexer_topk.logger, "INFO") as logs:
            capturer = self._capturer(
                {
                    GROUP_DECODE_ENV: "1",
                    CHECK_GROUP_DECODE_ENV: "1",
                }
            )

        self.assertTrue(capturer.groups_decode)
        check = capturer.decode_conversion_check
        self.assertEqual((check.dtype, check.tolist()), (torch.int64, [0, 0]))
        self.assertEqual(
            sum("counts the elements that differ" in line for line in logs.output), 1
        )

    def test_the_check_alone_is_not_set(self):
        capturer = self._capturer({CHECK_GROUP_DECODE_ENV: "1"})

        self.assertFalse(capturer.groups_decode)
        self.assertIsNone(capturer.decode_conversion_check)

    def test_a_rank_that_keeps_no_rows(self):
        capturer = self._capturer(
            {
                GROUP_DECODE_ENV: "1",
                CHECK_GROUP_DECODE_ENV: "1",
            },
            keeps_rows=False,
        )

        self.assertIsNone(capturer.device_cache)
        self.assertFalse(capturer.groups_decode)
        self.assertIsNone(capturer.decode_conversion_check)


if __name__ == "__main__":
    unittest.main()
