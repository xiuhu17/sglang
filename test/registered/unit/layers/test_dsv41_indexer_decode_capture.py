"""A decode step captures each index layer's top-k as positions of the request:
the conversion from the pool slots the decode indexer selects."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    _page_indices_to_raw_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

INT32_MAX = torch.iinfo(torch.int32).max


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
    position = torch.randint(0, width * page_size, (rows, topk), generator=generator)
    slots = table.gather(1, position // page_size) * page_size + position % page_size
    kind = torch.randint(0, 8, (rows, topk), generator=generator)
    other = torch.randint(0, pool_pages * page_size, (rows, topk), generator=generator)
    slots = torch.where(kind == 0, other, slots)
    slots = torch.where(kind == 1, -1, slots)
    return _metadata(table, seq_lens, page_size), slots.to(torch.int32)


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


if __name__ == "__main__":
    unittest.main()
