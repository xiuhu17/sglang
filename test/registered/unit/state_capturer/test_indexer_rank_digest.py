"""The indexer rank digest: unset, the capturer is the one it was; set, every
rank writes the digests of the rows its index layers selected."""

import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.state_capturer import indexer_rank_digest as digest_mod
from sglang.srt.state_capturer import indexer_topk as mod
from sglang.srt.state_capturer.indexer_rank_digest import (
    DIGESTS,
    LAYER_ROW_SHARD,
    RANK_DIGEST_FULL_ROWS_ENV,
    ROW_FORCED,
    SET_DIGESTS,
    RankDigestIndexerTopkCapturer,
    read_rank_digest,
    row_digests,
)
from sglang.srt.state_capturer.indexer_topk import RANK_DIGEST_DIR_ENV
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, TOPK, TOKENS, MAX_ROWS = 3, 8, 256, 64
FIRST_REQUEST = 5
_MASK = (1 << 64) - 1


def _mix(v):
    z = (v * 0x9E3779B97F4A7C15) & _MASK
    z ^= z >> 32
    z = (z * 0xBF58476D1CE4E5B9) & _MASK
    return z ^ (z >> 29)


def _signed(v):
    v &= _MASK
    return v - (1 << 64) if v >> 63 else v


def reference_digests(row):
    """``DIGESTS`` of one row of one layer, in Python integers."""
    kept = [(col + 1, idx + 1) for col, idx in enumerate(row) if idx >= 0]
    return [
        len(kept),
        _signed(sum(v for _, v in kept)),
        _signed(sum(v * v for _, v in kept)),
        _signed(sum(v * col for col, v in kept)),
        _signed(sum(_mix(v) for _, v in kept)),
        _signed(sum(_mix(v + (col << 32)) for col, v in kept)),
    ]


def selection(num_rows, seed):
    """Rows as index layers leave them: distinct indices, -1 in the columns a
    short context leaves empty."""
    gen = torch.Generator().manual_seed(seed)
    rows = torch.full((num_rows, LAYERS, TOPK), -1, dtype=torch.int32)
    for r in range(num_rows):
        for layer in range(LAYERS):
            width = min(TOPK, r + 1)
            rows[r, layer, :width] = torch.randperm(4096, generator=gen)[:width]
    return rows


class RankDigestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache_dir = os.path.join(tmp.name, "cache")
        self.digest_dir = os.path.join(tmp.name, "digest")
        env = patch.dict(os.environ, SGLANG_INDEXER_NVME_CACHE_DIR=self.cache_dir)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(RANK_DIGEST_DIR_ENV, None)
        os.environ.pop(RANK_DIGEST_FULL_ROWS_ENV, None)

    def make(
        self,
        *,
        digest,
        io_rank=True,
        tp_rank=0,
        full_rows=None,
        enable=True,
        encoding="base64_int32",
        use_ef=False,
    ):
        """The capturer the model runner of a rank creates."""
        env = {}
        if digest:
            env[RANK_DIGEST_DIR_ENV] = self.digest_dir
        if full_rows is not None:
            env[RANK_DIGEST_FULL_ROWS_ENV] = str(full_rows)
        features = SimpleNamespace(indexer_topk_encoding=encoding)
        # As two attention-DP groups of four ranks; the last two are ranks no
        # such server has, so that every field has a value of its own.
        parallel = SimpleNamespace(
            tp_rank=tp_rank,
            attn_tp_rank=tp_rank % 4,
            attn_tp_size=4,
            attn_dp_rank=tp_rank // 4,
            attn_cp_rank=3,
            pp_rank=7,
        )
        with (
            patch.dict(os.environ, env),
            patch.object(
                mod, "get_exec", return_value=SimpleNamespace(features=features)
            ),
            patch.object(mod, "max_speculative_num_draft_tokens", return_value=None),
            patch.object(
                mod,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=0),
            ),
            patch.object(mod, "max_prefill_buffer_tokens", return_value=MAX_ROWS),
            patch.object(mod, "is_scheduler_io_rank", return_value=io_rank),
            patch.object(mod, "native_encode_enabled", return_value=False),
            patch.object(digest_mod, "get_parallel", return_value=parallel),
        ):
            capturer = mod._create_indexer_capturer_raw(
                enable=enable,
                num_indexer_layers=LAYERS,
                index_topk=TOPK,
                num_tokens=TOKENS,
                max_running_requests=4,
                device="cpu",
                use_ef=use_ef,
            )
        if capturer is not None:
            self.addCleanup(capturer.destroy)
        return capturer

    def forward(
        self,
        capturer,
        rows,
        *,
        first_slot=0,
        mode=ForwardMode.EXTEND,
        graph=False,
        no_copy_to_cpu=False,
        padded_rows=0,
        forced_rows=None,
        **fields,
    ):
        """One forward: every index layer captures, then the forward ends. An
        extend is of two requests, the first of one row; a decode step has a
        row a request."""
        num_rows = rows.shape[0]
        for layer in range(LAYERS):
            capturer.capture(layer, rows[:, layer])
        slots = torch.arange(first_slot, first_slot + num_rows)
        if mode == ForwardMode.DECODE:
            lens = None
        else:
            lens = torch.tensor([1, num_rows - 1][: max(num_rows, 1)])
        batch = SimpleNamespace(
            req_pool_indices=torch.arange(num_rows if lens is None else len(lens))
            + FIRST_REQUEST,
            extend_seq_lens=lens,
            out_cache_loc=torch.arange(num_rows + padded_rows),
            out_cache_loc_virtual=slots if padded_rows else None,
            positions=torch.arange(first_slot, first_slot + num_rows + padded_rows),
            input_ids=torch.arange(num_rows + padded_rows) + 7 * first_slot,
            forward_mode=mode,
            forced_routes=(
                None
                if forced_rows is None
                else SimpleNamespace(
                    # As RoutedExpertsForcing.build_batch lists them.
                    forced_rows=torch.nonzero(
                        torch.isin(torch.arange(num_rows), torch.tensor(forced_rows))
                    ).flatten()
                )
            ),
        )
        if not padded_rows:
            batch.out_cache_loc = slots
        vars(batch).update(fields)
        return capturer.on_forward_end(
            forward_batch=batch,
            can_run_graph=graph,
            cuda_graph_batch=num_rows + padded_rows if graph else None,
            no_copy_to_cpu=no_copy_to_cpu,
        )

    def read(self, tp_rank=0):
        return read_rank_digest(os.path.join(self.digest_dir, f"rank{tp_rank}.bin"))


class TestRankDigestUnset(RankDigestCase):
    def test_capturer_is_the_plain_one(self):
        for io_rank in (True, False):
            with self.subTest(io_rank=io_rank), patch.dict(sys.modules):
                del sys.modules[digest_mod.__name__]
                capturer = self.make(digest=False, io_rank=io_rank)
                self.assertNotIn(digest_mod.__name__, sys.modules)
                self.assertIs(type(capturer), mod.IndexerTopkCapturer)
                self.assertEqual(capturer.device_cache is not None, io_rank)
                self.assertEqual(capturer.has_host_cache, io_rank)
                self.assertFalse(
                    [name for name in vars(capturer) if name.startswith("_digest")]
                )
        self.assertFalse(os.path.exists(self.digest_dir))

    def test_rank_without_rows_captures_nothing(self):
        capturer = self.make(digest=False, io_rank=False)
        before = dict(vars(capturer))
        capturer.note_row_shard(1)
        for no_copy_to_cpu in (False, True):
            self.assertIsNone(
                self.forward(capturer, selection(5, 0), no_copy_to_cpu=no_copy_to_cpu)
            )
        self.assertEqual(vars(capturer), before)

    def test_row_shard_note_changes_nothing(self):
        capturer = self.make(digest=False)
        rows = selection(6, 1)
        capturer.note_row_shard(1)
        self.assertIsNone(self.forward(capturer, rows))
        stored = capturer.host_cache.read_rows(torch.arange(6))
        self.assertTrue(torch.equal(stored, rows))

    def test_set_without_capture_only_warns(self):
        with self.assertLogs(mod.logger, "WARNING") as logs:
            self.assertIsNone(self.make(digest=True, enable=False))
        self.assertIn(RANK_DIGEST_DIR_ENV, logs.output[0])
        self.assertFalse(os.path.exists(self.digest_dir))
        # Unset, a server that returns no indexer top-k says nothing of it.
        with self.assertNoLogs(mod.logger, "WARNING"):
            self.assertIsNone(self.make(digest=False, enable=False))


class TestRankDigestRows(RankDigestCase):
    """What the scheduler I/O rank stores and returns is what it was."""

    def test_stored_rows_are_the_same(self):
        plain = self.make(digest=False)
        digest = self.make(digest=True, full_rows=2)
        self.assertIs(type(digest), RankDigestIndexerTopkCapturer)
        slot = 0
        for step, num_rows in enumerate((9, 1, 33, 1)):
            rows = selection(num_rows, 10 + step)
            mode = ForwardMode.EXTEND if num_rows > 1 else ForwardMode.DECODE
            for capturer in (plain, digest):
                out = self.forward(
                    capturer,
                    rows,
                    first_slot=slot,
                    mode=mode,
                    no_copy_to_cpu=bool(step % 2),
                )
                self.assertEqual(out is not None, bool(step % 2))
                if out is not None:
                    self.assertTrue(torch.equal(out.topk, rows))
                    out.finalize()
            slot += num_rows
        idx = torch.arange(slot)
        self.assertTrue(
            torch.equal(
                plain.host_cache.read_rows(idx), digest.host_cache.read_rows(idx)
            )
        )
        self.assertTrue(
            torch.equal(plain.device_cache.buffer, digest.device_cache.buffer)
        )

    def test_padded_forward_digests_the_rows_it_stores(self):
        capturer = self.make(digest=True, full_rows=64)
        rows = selection(5, 20)
        self.forward(capturer, rows, first_slot=40, graph=True, padded_rows=3)
        (record,) = self.read()[1]
        self.assertEqual(record.digests.shape, (5, LAYERS, len(DIGESTS)))
        self.assertTrue(np.array_equal(record.full_rows, rows.numpy()))
        self.assertEqual(record.positions.tolist(), list(range(40, 45)))
        self.assertEqual(record.input_ids.tolist(), list(range(280, 285)))
        self.assertEqual(record.requests.tolist(), [5, 6, 6, 6, 6])
        self.assertTrue(record.can_run_graph)
        self.assertEqual(record.cuda_graph_batch, 8)
        stored = capturer.host_cache.read_rows(torch.arange(40, 45))
        self.assertTrue(torch.equal(stored, rows))


class TestRankDigestFile(RankDigestCase):
    def test_digests_are_the_reference(self):
        rows = selection(12, 30)
        # Past the indices a context has: the sums wrap as int64.
        rows[11, 0] = torch.tensor(
            [2**31 - 1, 2**31 - 2, 5, -1, 2**30, 0, -1, 2**31 - 3], dtype=torch.int32
        )
        got = row_digests(rows)
        self.assertEqual(got.dtype, torch.int64)
        for r in range(rows.shape[0]):
            for layer in range(LAYERS):
                self.assertEqual(
                    got[r, layer].tolist(), reference_digests(rows[r, layer].tolist())
                )
        # By blocks of rows as by one.
        with patch.object(digest_mod, "_DIGEST_ROWS", 5):
            self.assertTrue(torch.equal(row_digests(rows), got))
        empty = row_digests(rows[:0])
        self.assertEqual(empty.shape, (0, LAYERS, len(DIGESTS)))

    def test_digests_tell_the_set_from_the_order(self):
        def digests(*row):
            row = torch.tensor([[list(row) + [-1] * (TOPK - len(row))]])
            got = row_digests(row.to(torch.int32))[0, 0].tolist()
            named = dict(zip(DIGESTS, got))
            return [named[n] for n in SET_DIGESTS], named

        of_set, named = digests(3, 9, 27, 81, 243)
        # The same indices in another order.
        other_set, other = digests(9, 3, 27, 243, 81)
        self.assertEqual(of_set, other_set)
        self.assertNotEqual(named["order_sum"], other["order_sum"])
        self.assertNotEqual(named["order_hash"], other["order_hash"])
        # Two orders the sum over columns does not tell apart.
        of_set, named = digests(0, 2, 1)
        other_set, other = digests(1, 0, 2)
        self.assertEqual(of_set, other_set)
        self.assertEqual(named["order_sum"], other["order_sum"])
        self.assertNotEqual(named["order_hash"], other["order_hash"])
        # 3 + 81 = 9 + 75 with as many indices: the squares and the mix see it.
        of_set, named = digests(3, 9, 27, 81, 243)
        other_set, other = digests(9, 9, 27, 75, 243)
        self.assertEqual((named["count"], named["sum"]), (other["count"], other["sum"]))
        self.assertNotEqual(named["sum_squares"], other["sum_squares"])
        self.assertNotEqual(named["set_hash"], other["set_hash"])
        # An index in an empty column's place is another set.
        self.assertNotEqual(digests(5, 6)[0], digests(5, 6, 0)[0])

    def test_records_read_back(self):
        started = time.time_ns()
        with self.assertLogs(digest_mod.logger, "WARNING") as logs:
            capturer = self.make(digest=True, tp_rank=6)
        self.assertIn(RANK_DIGEST_DIR_ENV, logs.output[0])
        # The header is there before the first forward.
        self.assertEqual(self.read(6)[1:], ([], False))
        forwards = [
            (selection(40, 40), ForwardMode.EXTEND, False),
            (selection(2, 41), ForwardMode.DECODE, True),
            (selection(0, 42), ForwardMode.IDLE, False),
            (selection(3, 43), ForwardMode.DECODE, True),
        ]
        slot = 0
        for rows, mode, graph in forwards:
            self.forward(capturer, rows, first_slot=slot, mode=mode, graph=graph)
            slot += rows.shape[0]
        header, records, truncated = self.read(6)
        self.assertFalse(truncated)
        self.assertEqual(
            header,
            {
                "tp_rank": 6,
                "attn_tp_rank": 2,
                "attn_tp_size": 4,
                "attn_dp_rank": 1,
                "attn_cp_rank": 3,
                "pp_rank": 7,
                "num_layers": LAYERS,
                "topk": TOPK,
                "keeps_rows": 1,
                "num_digests": len(DIGESTS),
                "sorts_rows": 0,
                "elias_fano": 0,
            },
        )
        self.assertEqual([r.forward for r in records], [0, 1, 2, 3])
        slot = 0
        for record, (rows, mode, graph) in zip(records, forwards):
            num_rows = rows.shape[0]
            self.assertEqual(record.mode, int(mode))
            self.assertEqual(record.can_run_graph, graph)
            self.assertEqual(record.cuda_graph_batch, num_rows if graph else -1)
            self.assertEqual(
                record.positions.tolist(), list(range(slot, slot + num_rows))
            )
            self.assertEqual(
                record.input_ids.tolist(), list(range(7 * slot, 7 * slot + num_rows))
            )
            self.assertEqual(
                record.requests.tolist(),
                list(range(5, 5 + num_rows))
                if mode == ForwardMode.DECODE
                else [5] * min(num_rows, 1) + [6] * (num_rows - 1),
            )
            self.assertTrue(
                np.array_equal(record.digests, row_digests(rows).numpy()),
            )
            self.assertEqual(record.layer_flags.tolist(), [0] * LAYERS)
            self.assertEqual(record.row_flags.tolist(), [0] * num_rows)
            self.assertEqual(record.full_rows.shape, (0, LAYERS, TOPK))
            slot += num_rows
        times = [started, *(r.time_ns for r in records), time.time_ns()]
        self.assertEqual(times, sorted(times))

    def test_rows_without_a_request_or_an_input_hold_minus_one(self):
        capturer = self.make(digest=True)
        rows = selection(4, 45)
        # The rows of the requests are not the forward's; no request; nothing.
        self.forward(capturer, rows, extend_seq_lens=torch.tensor([1, 2]))
        self.forward(capturer, rows, req_pool_indices=torch.tensor([9]))
        self.forward(
            capturer, rows, req_pool_indices=None, input_ids=None, positions=None
        )
        records = self.read()[1]
        self.assertEqual(records[0].requests.tolist(), [-1] * 4)
        self.assertEqual(records[0].input_ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(records[1].requests.tolist(), [-1] * 4)
        for name in ("requests", "input_ids", "positions"):
            self.assertEqual(getattr(records[2], name).tolist(), [-1] * 4)
        for record in records:
            self.assertTrue(np.array_equal(record.digests, row_digests(rows).numpy()))

    def test_digests_are_of_the_rows_before_they_are_sorted(self):
        capturer = self.make(digest=True, encoding="zstd")
        self.assertTrue(capturer.sort_rows)
        rows = selection(12, 46)
        self.forward(capturer, rows)
        header, (record,), _ = self.read()
        self.assertEqual((header["sorts_rows"], header["elias_fano"]), (1, 0))
        stored = capturer.host_cache.read_rows(torch.arange(12))
        self.assertFalse(torch.equal(stored, rows))
        self.assertTrue(np.array_equal(record.digests, row_digests(rows).numpy()))
        order = DIGESTS.index("order_hash")
        self.assertFalse(
            np.array_equal(
                record.digests[..., order], row_digests(stored).numpy()[..., order]
            )
        )

    def test_digests_are_taken_before_the_rows_are_stored(self):
        capturer = self.make(digest=True)
        rows = selection(12, 47)

        def sorts_in_place(device_rows):
            device_rows.copy_(device_rows.sort(dim=-1).values)
            return device_rows

        # Were the store ever to change the device rows themselves.
        with patch.object(capturer, "_canonicalize_rows", sorts_in_place):
            self.forward(capturer, rows)
        (record,) = self.read()[1]
        stored = capturer.host_cache.read_rows(torch.arange(12))
        self.assertFalse(torch.equal(stored, rows))
        self.assertTrue(np.array_equal(record.digests, row_digests(rows).numpy()))

    def test_header_tells_what_becomes_of_the_stored_rows(self):
        self.make(digest=True, tp_rank=0)
        self.make(digest=True, tp_rank=1, encoding="zstd")
        # The codec is a CUDA kernel; a rank that keeps no rows builds no cache
        # with it.
        with patch.object(mod, "_load_indexer_ef", return_value=object()):
            self.make(
                digest=True, tp_rank=2, io_rank=False, encoding="zstd", use_ef=True
            )
            self.make(digest=True, tp_rank=3, io_rank=False, use_ef=True)
        headers = [self.read(tp_rank)[0] for tp_rank in range(4)]
        self.assertEqual(
            [(h["sorts_rows"], h["elias_fano"]) for h in headers],
            [(0, 0), (1, 0), (1, 1), (0, 0)],
        )

    def test_last_rows_are_written_whole(self):
        capturer = self.make(digest=True, full_rows=4)
        rows = [selection(10, 50), selection(3, 51)]
        self.forward(capturer, rows[0])
        self.forward(capturer, rows[1], first_slot=10)
        records = self.read()[1]
        self.assertTrue(np.array_equal(records[0].full_rows, rows[0][6:].numpy()))
        self.assertTrue(np.array_equal(records[1].full_rows, rows[1].numpy()))

    def test_truncated_file_keeps_its_whole_records(self):
        capturer = self.make(digest=True, full_rows=1)
        for step in range(3):
            self.forward(capturer, selection(4, 60 + step), first_slot=4 * step)
        path = os.path.join(self.digest_dir, "rank0.bin")
        whole = self.read()[1]
        size = os.path.getsize(path)
        for cut in (1, 40, size // 3 - 30):
            with self.subTest(cut=cut):
                with open(path, "rb") as f:
                    data = f.read()[: size - cut]
                short = os.path.join(self.digest_dir, f"cut{cut}.bin")
                with open(short, "wb") as f:
                    f.write(data)
                _, records, truncated = read_rank_digest(short)
                self.assertTrue(truncated)
                self.assertEqual(len(records), 2)
                for got, want in zip(records, whole):
                    self.assertTrue(np.array_equal(got.digests, want.digests))

    def test_reader_refuses_what_is_no_digest(self):
        capturer = self.make(digest=True)
        self.forward(capturer, selection(3, 65))
        with open(os.path.join(self.digest_dir, "rank0.bin"), "rb") as f:
            data = f.read()
        header = digest_mod._FILE_HEADER.size
        # The digests of a row are the 4 bytes at 48 of the header.
        cases = {
            "file magic": b"SGIXRKD0" + data[8:],
            "short header": data[:20],
            "digests of a row": data[:48] + (4).to_bytes(4, "little") + data[52:],
            "record magic": data[:header] + b"XXXX" + data[header + 4 :],
        }
        other = os.path.join(self.digest_dir, "other.bin")
        for name, changed in cases.items():
            with self.subTest(name=name):
                with open(other, "wb") as f:
                    f.write(changed)
                with self.assertRaises(ValueError):
                    read_rank_digest(other)

    def test_file_of_another_start_is_an_error(self):
        first = self.make(digest=True)
        self.forward(first, selection(2, 70))
        with self.assertRaisesRegex(RuntimeError, "rank0.bin exists"):
            self.make(digest=True)
        # The first start's file is as it left it.
        self.assertEqual(len(self.read()[1]), 1)
        with self.assertRaisesRegex(ValueError, "negative"):
            self.make(digest=True, tp_rank=1, full_rows=-1)

    def test_destroy_closes_the_file(self):
        capturer = self.make(digest=True)
        self.forward(capturer, selection(2, 80))
        with patch.object(mod.IndexerTopkCapturer, "destroy") as parent:
            capturer.destroy()
        parent.assert_called_once_with()
        capturer.destroy()
        self.assertIsNone(capturer._digest_file)
        self.assertEqual(len(self.read()[1]), 1)


class TestRankDigestRanks(RankDigestCase):
    """Every attention-TP rank digests its own selection of the same forward."""

    def test_rank_without_rows_writes_its_digests(self):
        io = self.make(digest=True, tp_rank=0)
        other = self.make(digest=True, io_rank=False, tp_rank=2)
        self.assertIsNotNone(other.device_cache)
        self.assertFalse(other.has_host_cache)
        rows = selection(20, 90)
        differs = rows.clone()
        # Row 17: another index in layer 1. Row 18: the same ones in another order.
        differs[17, 1, 3] = 4097
        differs[18, 2, :2] = rows[18, 2, :2].flip(0)
        for no_copy_to_cpu in (False, True):
            out = self.forward(io, rows, no_copy_to_cpu=no_copy_to_cpu)
            if out is not None:
                out.finalize()
            self.assertIsNone(
                self.forward(other, differs, no_copy_to_cpu=no_copy_to_cpu)
            )
        header, records, truncated = self.read(2)
        self.assertFalse(truncated)
        self.assertEqual(
            (header["tp_rank"], header["attn_tp_rank"], header["keeps_rows"]),
            (2, 2, 0),
        )
        of_set = [DIGESTS.index(name) for name in SET_DIGESTS]
        order = DIGESTS.index("order_hash")
        for mine, theirs in zip(self.read(0)[1], records, strict=True):
            self.assertEqual(mine.forward, theirs.forward)
            self.assertEqual(mine.input_ids.tolist(), theirs.input_ids.tolist())
            self.assertEqual(mine.requests.tolist(), theirs.requests.tolist())
            sets = (mine.digests != theirs.digests)[..., of_set].any(-1)
            orders = mine.digests[..., order] != theirs.digests[..., order]
            self.assertEqual(np.argwhere(sets).tolist(), [[17, 1]])
            self.assertEqual(np.argwhere(orders).tolist(), [[17, 1], [18, 2]])

    def test_forced_rows_are_marked(self):
        capturer = self.make(digest=True)
        self.forward(capturer, selection(6, 110), forced_rows=[0, 2, 5])
        self.forward(capturer, selection(6, 111), first_slot=6, forced_rows=[])
        self.forward(capturer, selection(6, 112), first_slot=12)
        records = self.read()[1]
        self.assertEqual(
            records[0].row_flags.tolist(), [ROW_FORCED, 0, ROW_FORCED, 0, 0, ROW_FORCED]
        )
        self.assertEqual(records[1].row_flags.tolist(), [0] * 6)
        self.assertEqual(records[2].row_flags.tolist(), [0] * 6)

    def test_row_shard_marks_the_layer_of_the_forward(self):
        capturer = self.make(digest=True)
        backend = object.__new__(DeepseekV4AttnBackend)
        backend._indexer_capturer_slots = {7: 1, 11: 2}
        parallel = SimpleNamespace(
            attn_tp_size=4, attn_tp_rank=0, attn_tp_group=object(), attn_cp_size=1
        )

        def shard(layer_id, num_rows, enabled=True, capturer=capturer):
            layer = SimpleNamespace(
                layer_id=layer_id, indexer=SimpleNamespace(n_heads=32)
            )
            with (
                envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(enabled),
                patch.object(
                    deepseek_v4_backend, "get_parallel", return_value=parallel
                ),
                patch.object(mod, "get_global_indexer_capturer", return_value=capturer),
            ):
                return backend._indexer_row_shard(layer, num_rows=num_rows)

        self.assertIsNone(shard(7, 511))
        self.assertIsNone(shard(7, 512, enabled=False))
        self.assertIsNotNone(shard(11, 512))
        # A layer whose rows no capturer keeps, and a server without one.
        self.assertIsNotNone(shard(3, 512))
        self.assertIsNotNone(shard(7, 512, capturer=None))
        self.forward(capturer, selection(4, 100))
        self.forward(capturer, selection(4, 101), first_slot=4)
        records = self.read()[1]
        self.assertEqual(records[0].layer_flags.tolist(), [0, 0, LAYER_ROW_SHARD])
        self.assertEqual(records[1].layer_flags.tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
