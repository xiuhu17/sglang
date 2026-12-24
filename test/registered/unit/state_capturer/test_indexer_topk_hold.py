"""A retracted request returns the indexer rows it captured before the retract."""

import gc
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import numpy as np
import torch

from sglang.srt.managers import schedule_batch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.runtime_context import restore_context, snapshot_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.state_capturer import indexer_topk as mod
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.routed_experts_forcing import (
    set_global_routed_experts_forcing,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, WIDTH, PROMPT = 2, 4, 6
# The caches of the random operations: a row of 60 bytes, which no page is a
# multiple of.
MODEL_SLOTS, MODEL_LAYERS, MODEL_WIDTH = 2048, 3, 5


class _PackedHostCache(mod.NvmeMmapHostCache):
    """Stores rows negated, as the Elias-Fano cache stores them packed."""

    def write_rows(self, out_cache_loc, topk, **kwargs):
        super().write_rows(out_cache_loc, -topk, **kwargs)


class _Engine:
    """One request's forwards: a row holds ``100 * pass + position``."""

    def __init__(self, tmp, cache_cls=mod.NvmeMmapHostCache):
        self.cache = cache_cls(
            256, LAYERS, WIDTH, "test", cache_dir=tmp, evict_interval_bytes=0
        )
        self.capturer = mod.IndexerTopkCapturer.__new__(mod.IndexerTopkCapturer)
        BaseTopkCapturer.__init__(
            self.capturer,
            256,
            1,
            LAYERS,
            WIDTH,
            "cpu",
            "test",
            allocate_device_cache=False,
            host_cache=self.cache,
        )
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros((4, 64), dtype=torch.int32)
        )
        self.passes = 0
        self._next_slot = 1

    def request(self, *, start_len=0, return_indexer_topk=True):
        return Req(
            "rid",
            "",
            array("q", range(PROMPT)),
            SamplingParams(),
            return_indexer_topk=return_indexer_topk,
            routed_experts_start_len=start_len,
        )

    def prefill(self, req):
        """Compute every position of the request's tokens in a new pass."""
        self.passes += 1
        req.kv.req_pool_idx = self.passes
        self._forward(req, 0, PROMPT + len(req.output_ids))
        if not req.output_ids:
            req.output_ids.append(0)

    def decode(self, req, steps):
        for _ in range(steps):
            position = PROMPT + len(req.output_ids) - 1
            self._forward(req, position, position + 1)
            req.output_ids.append(0)

    def _forward(self, req, start, stop):
        slots = torch.arange(self._next_slot, self._next_slot + stop - start)
        self._next_slot += stop - start
        self.pool.req_to_token[req.kv.req_pool_idx, start:stop] = slots
        rows = torch.arange(start, stop, dtype=torch.int32) + 100 * self.passes
        self.cache.write_rows(slots, rows[:, None, None].expand(-1, LAYERS, WIDTH))
        req.kv.kv_committed_len = stop

    def retract(self, req):
        self.capturer.snapshot_on_retract(req, req_to_token=self.pool.req_to_token)
        # The freed slots are reused: their rows are no longer the request's.
        slots = self.pool.req_to_token[req.kv.req_pool_idx, : req.kv.kv_committed_len]
        self.cache.buffer[slots.long()] = 77
        req.kv.req_pool_idx = None
        req.kv.kv_committed_len = 0

    def collect(self, req, num_tokens=None):
        """Rows ``[start_len, n - 1)`` as the result processor collects them."""
        rows = self.capturer.get_topk(
            req_pool_idx=req.kv.req_pool_idx,
            seqlen=num_tokens or PROMPT + len(req.output_ids),
            req_to_token_pool=self.pool,
            start_len=req.routed_experts_start_len,
            held=req.held_indexer_topk,
        )
        # The rows leave as the cache stores them: their receiver unpacks them.
        if isinstance(self.cache, _PackedHostCache):
            rows = -rows
        self.assert_uniform(rows)
        return rows[:, 0, 0].tolist()

    @staticmethod
    def assert_uniform(rows):
        assert rows.shape[1:] == (LAYERS, WIDTH), rows.shape
        assert (rows == rows[:, :1, :1]).all()


class TestIndexerTopkHold(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def engine(self, **kwargs):
        engine = _Engine(self.tmp.name, **kwargs)
        self.addCleanup(engine.cache.destroy)
        return engine

    def held_files(self):
        return [
            os.path.join(root, name)
            for root, _, names in os.walk(self.tmp.name)
            for name in names
            if name.endswith(".rows")
        ]

    def test_unretracted_request_returns_live_rows(self):
        engine = self.engine()
        req = engine.request(start_len=2)
        engine.prefill(req)
        engine.decode(req, 3)
        self.assertIsNone(req.held_indexer_topk)
        self.assertEqual(engine.collect(req), [100 + p for p in range(2, 9)])
        self.assertEqual(self.held_files(), [])

    def test_retracts_keep_the_rows_of_the_first_forward(self):
        for cache_cls in (mod.NvmeMmapHostCache, _PackedHostCache):
            with self.subTest(cache_cls=cache_cls.__name__):
                engine = self.engine(cache_cls=cache_cls)
                req = engine.request(start_len=2)
                engine.prefill(req)
                engine.decode(req, 3)  # 10 tokens: rows of positions 0..8 in pass 1
                engine.retract(req)
                held = req.held_indexer_topk
                self.assertEqual((held.start, held.end), (2, 9))

                engine.prefill(req)  # pass 2 recomputes positions 0..9
                engine.decode(req, 2)  # 12 tokens
                self.assertEqual(
                    engine.collect(req),
                    [100 + p for p in range(2, 9)] + [200 + p for p in (9, 10)],
                )

                # A second retract holds only the rows past the held ones.
                engine.retract(req)
                self.assertEqual((held.start, held.end), (2, 11))
                engine.prefill(req)  # pass 3
                engine.decode(req, 1)  # 13 tokens
                expected = (
                    [100 + p for p in range(2, 9)] + [200 + p for p in (9, 10)] + [311]
                )
                self.assertEqual(engine.collect(req), expected)
                # Output trimmed at a stop string: fewer rows than are held.
                self.assertEqual(engine.collect(req, num_tokens=8), expected[:5])
                self.assertEqual(engine.collect(req, num_tokens=2), [])

                files = self.held_files()
                self.assertEqual(len(files), 2)
                self.assertTrue(all(f.startswith(self.tmp.name) for f in files))
                del held
                req.held_indexer_topk = None
                gc.collect()
                self.assertEqual(self.held_files(), [])

    def test_snapshot_excludes_in_flight_rows(self):
        """Under overlap scheduling a retract can land while the request's last
        forward is in flight, before the capture writes its rows."""
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)  # 9 tokens
        engine._forward(req, 8, 9)  # launched, its token not yet appended
        engine.retract(req)
        self.assertEqual(req.held_indexer_topk.end, 8)

    def test_nothing_to_hold(self):
        engine = self.engine()
        # Not asked for the rows.
        req = engine.request(return_indexer_topk=False)
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # Retracted before its first token, and again without KV.
        req = engine.request()
        engine.prefill(req)
        del req.output_ids[:]
        engine.retract(req)
        req.output_ids.append(0)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # Every computed row is below the start length.
        req = engine.request(start_len=PROMPT + 5)
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        self.assertEqual(self.held_files(), [])

    def test_no_host_cache_on_this_rank(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.capturer.host_cache = None
        engine.capturer.snapshot_on_retract(req, req_to_token=engine.pool.req_to_token)
        self.assertIsNone(req.held_indexer_topk)

    def test_forcing_holds_the_rows_of_its_requests(self):
        """Routed-experts forcing holds the indexer rows of a session's request
        itself, and its re-prefill captures them again: nothing to hold here."""
        engine = self.engine()
        forcing = SimpleNamespace(indexer=engine.capturer)
        set_global_routed_experts_forcing(forcing)
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        req.routed_experts_forcing_state = object()
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # A request without a session key is not forced, nor is any request when
        # forcing does not replay the indexer.
        for state, indexer in ((None, engine.capturer), (object(), None)):
            forcing.indexer = indexer
            req = engine.request()
            engine.prefill(req)
            engine.decode(req, 2)
            req.routed_experts_forcing_state = state
            engine.retract(req)
            self.assertEqual(req.held_indexer_topk.end, 8)

    def test_destroy_removes_held_files(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertEqual(len(self.held_files()), 1)
        engine.cache.destroy()
        self.assertEqual(self.held_files(), [])
        req.held_indexer_topk = None  # Its file went with the directory.
        gc.collect()

    def test_collecting_the_rows_removes_the_held_files(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        engine.prefill(req)
        self.assertEqual(len(self.held_files()), 1)
        mod.set_global_indexer_capturer(engine.capturer)
        SchedulerBatchResultProcessor._maybe_collect_indexer_topk(
            SimpleNamespace(req_to_token_pool=engine.pool), req
        )
        self.assertEqual(
            req.indexer_topk[:, 0, 0].tolist(), [100 + p for p in range(8)]
        )
        self.assertEqual(self.held_files(), [])

    def test_elias_fano_rows_leave_as_unsigned_words(self):
        """What tells the rows' receiver to unpack them."""
        engine = self.engine()
        engine.capturer._ef = SimpleNamespace()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        self.assertEqual(
            engine.capturer.get_topk(1, 8, engine.pool).dtype, torch.uint32
        )
        engine.retract(req)
        engine.prefill(req)
        mod.set_global_indexer_capturer(engine.capturer)
        SchedulerBatchResultProcessor._maybe_collect_indexer_topk(
            SimpleNamespace(req_to_token_pool=engine.pool), req
        )
        sent = req.indexer_topk.numpy()
        self.assertEqual(sent.dtype, np.uint32)
        self.assertEqual(sent[:, 0, 0].tolist(), [100 + p for p in range(8)])

    def test_forced_rows_are_checked_on_the_host(self):
        """The device unpacks them, and cannot raise on a row it cannot unpack."""
        words = mod._EliasFanoHostCache.WORDS
        engine = self.engine()
        cache = mod.NvmeMmapHostCache(
            8, LAYERS, words, "ef", cache_dir=self.tmp.name, evict_interval_bytes=0
        )
        self.addCleanup(cache.destroy)
        cache.write_rows(
            torch.arange(8),
            torch.arange(8, dtype=torch.int32)[:, None, None].expand(-1, LAYERS, words),
        )
        capturer = engine.capturer
        capturer.host_cache = cache
        capturer.num_indexer_layers = LAYERS
        capturer._ef = SimpleNamespace(check=Mock())
        self.assertEqual(capturer.stored_topk_size, words)

        path = cache.hold_rows(torch.tensor([5, 6, 7]))
        rows = capturer.read_held([(path, 1, 2)])
        self.assertEqual(rows.shape, (2, LAYERS, words))
        self.assertEqual(rows[:, 0, 0].tolist(), [6, 7])
        (checked,), _ = capturer._ef.check.call_args
        self.assertEqual(checked.shape, (2 * LAYERS, words))
        self.assertEqual(capturer.read_held([]).shape, (0, LAYERS, words))
        capturer._ef.check.assert_called_once()

        capturer._ef.check.side_effect = RuntimeError("Invalid indexer EF row 0")
        with self.assertRaisesRegex(RuntimeError, "Invalid indexer EF row"):
            capturer.read_held([(path, 0, 3)])
        with self.assertRaisesRegex(ValueError, "holds fewer than 4 rows"):
            capturer.read_held([(path, 2, 2)])
        # A slot outside the cache is no row of it.
        with self.assertRaises(IndexError):
            cache.read_rows(torch.tensor([-1]))

    def _run_io_caches(self, num_slots=4096):
        """The same cache with and without ``RUN_IO_ENV``."""
        caches = []
        for value in ("0", "1"):
            with patch.dict(os.environ, {mod.RUN_IO_ENV: value}):
                cache = mod.NvmeMmapHostCache(
                    num_slots,
                    LAYERS,
                    WIDTH,
                    f"run{value}",
                    cache_dir=self.tmp.name,
                    evict_interval_bytes=0,
                )
            self.addCleanup(cache.destroy)
            caches.append(cache)
        self.assertEqual([cache._run_io for cache in caches], [False, True])
        return caches

    @staticmethod
    def _file_bytes(cache):
        return os.pread(cache._fd, cache._nbytes, 0)

    def test_run_io_is_off_unless_set(self):
        with patch.dict(os.environ):
            os.environ.pop(mod.RUN_IO_ENV, None)
            self.assertFalse(mod.run_io_enabled())
            self.assertFalse(self.engine().cache._run_io)

    def test_long_runs(self):
        run = mod._MIN_RUN_ROWS
        slots = np.concatenate(
            [
                np.arange(100, 100 + run),  # long
                np.arange(50, 50 + run - 1),  # one row short
                np.arange(300 + run, 300, -1),  # descending
                np.arange(200, 200 + 2 * run),  # long
                np.arange(-3, run),  # starts below the cache
                np.arange(1000 - run, 1001),  # ends past it
            ]
        )
        self.assertEqual(
            mod._long_runs(slots, 1000), [(0, run), (3 * run - 1, 5 * run - 1)]
        )
        self.assertEqual(mod._long_runs(np.arange(run - 1), 1000), [])
        self.assertEqual(mod._long_runs(np.arange(1000), 1000), [(0, 1000)])
        self.assertEqual(mod._long_runs(np.arange(1000).reshape(2, 500), 1000), [])

    def test_run_io_writes_and_holds_the_same_bytes(self):
        """Runs of consecutive slots go through the file and the other rows
        through the mapping: both leave the bytes the mapping alone leaves."""
        plain, runs = self._run_io_caches()
        rng = np.random.default_rng(0)
        run = mod._MIN_RUN_ROWS
        for trial in range(40):
            # Runs of 1 to 4 * run slots, in any order, with stray slots between.
            starts = rng.choice(4096 // (4 * run), size=12, replace=False) * 4 * run
            slots = np.concatenate(
                [np.arange(s, s + rng.integers(1, 4 * run + 1)) for s in starts]
            )
            if trial % 4 == 0:
                slots = rng.permutation(slots)
            slots = torch.from_numpy(slots)
            rows = torch.from_numpy(
                rng.integers(
                    -(2**31), 2**31, size=(len(slots), LAYERS, WIDTH), dtype=np.int32
                )
            )
            if trial % 5 == 0:
                rows = rows[:, :1, :1].expand(-1, LAYERS, WIDTH)  # not contiguous
            for cache in (plain, runs):
                cache.write_rows(slots, rows)
            if trial % 3 == 0:
                for cache in (plain, runs):
                    cache.evict_page_cache()
            self.assertTrue(torch.equal(plain.buffer, runs.buffer))
            self.assertEqual(self._file_bytes(plain), self._file_bytes(runs))
            self.assertTrue(torch.equal(plain.read_rows(slots), rows))
            self.assertTrue(torch.equal(runs.read_rows(slots), rows))

            held = torch.from_numpy(rng.permutation(starts)[:6].repeat(3 * run))
            held = held + torch.arange(3 * run).repeat(6)
            if trial % 2:
                held = held[torch.randperm(len(held))[: 2 * run]]
            paths = [cache.hold_rows(held) for cache in (plain, runs)]
            contents = [open(path, "rb").read() for path in paths]
            self.assertEqual(contents[0], contents[1])
            self.assertEqual(contents[0], plain.buffer[held].numpy().tobytes())

    def test_run_io_holds_the_rows_around_runs(self):
        """Stray slots before, between and after runs are held in their place."""
        plain, runs = self._run_io_caches(num_slots=256)
        run = mod._MIN_RUN_ROWS
        rows = torch.arange(256 * LAYERS * WIDTH, dtype=torch.int32)
        rows = rows.view(256, LAYERS, WIDTH)
        long = torch.arange(run)
        held = torch.cat(
            [
                torch.tensor([200, 7]),
                long + 32,
                torch.tensor([255, 3, 90]),
                long + 100,
                torch.arange(2 * run) + 150,
                torch.tensor([0]),
            ]
        )
        self.assertEqual(len(mod._long_runs(held.numpy(), 256)), 3)
        for cache in (plain, runs):
            cache.write_rows(torch.arange(256), rows)
            with open(cache.hold_rows(held), "rb") as f:
                self.assertEqual(f.read(), rows[held].numpy().tobytes())

    def test_run_io_takes_what_the_mapping_takes(self):
        plain, runs = self._run_io_caches(num_slots=64)
        run = mod._MIN_RUN_ROWS
        rows = torch.arange(run, dtype=torch.int32)[:, None, None].expand(
            -1, LAYERS, WIDTH
        )
        for cache in (plain, runs):
            # One row for every slot is not the file's bytes: the mapping
            # broadcasts it. It refuses rows of another type.
            cache.write_rows(torch.arange(run), rows[3:4])
            with self.assertRaisesRegex(RuntimeError, "dtypes match"):
                cache.write_rows(torch.arange(run, 2 * run), rows.to(torch.int64))
        self.assertEqual(runs.buffer[:run, 0, 0].tolist(), [3] * run)
        self.assertEqual(int(runs.buffer[run:].abs().sum()), 0)
        self.assertTrue(torch.equal(plain.buffer, runs.buffer))
        for cache in (plain, runs):
            # A slot outside the cache is no row of it, in a run or not.
            with self.assertRaises(IndexError):
                cache.write_rows(
                    torch.cat([torch.arange(2 * run, 3 * run), torch.arange(60, 70)]),
                    torch.ones((run + 10, LAYERS, WIDTH), dtype=torch.int32),
                )
            with self.assertRaises(IndexError):
                cache.write_rows(
                    torch.arange(60, 60 + run),
                    torch.ones((run, LAYERS, WIDTH), dtype=torch.int32),
                )
            with self.assertRaises(IndexError):
                cache.hold_rows(torch.arange(60, 60 + run))
        self.assertEqual(os.fstat(runs._fd).st_size, runs._nbytes)

    def test_run_io_leaves_the_order_of_writes_to_the_mapping(self):
        """A slot written twice keeps its later row, a slot outside the cache
        raises after the same writes, and a mask is no list of slots."""
        plain, runs = self._run_io_caches(num_slots=256)
        run = mod._MIN_RUN_ROWS
        long = torch.arange(run)
        # The slots, the error, and a slot with the row of the call it keeps.
        cases = {
            "a stray row after its run": (
                torch.cat([long + 8, torch.tensor([10])]),
                None,
                (10, run),
            ),
            "a stray row before its run": (
                torch.cat([torch.tensor([42]), long + 40]),
                None,
                (42, 1 + 2),
            ),
            "a stray row at the first slot of its run": (
                torch.cat([long + 160, torch.tensor([160])]),
                None,
                (160, run),
            ),
            "a stray row at the last slot of its run": (
                torch.cat([long + 180, torch.tensor([180 + run - 1])]),
                None,
                (180 + run - 1, run),
            ),
            "a stray row in the outer of two nested runs, after the inner": (
                torch.cat(
                    [torch.arange(3 * run) + 200, long + 204, torch.tensor([230])]
                ),
                None,
                (230, 4 * run),
            ),
            "a row counted from the end after its run": (
                torch.cat([long + 256 - run, torch.tensor([-2, -200])]),
                None,
                (254, run),
            ),
            "two runs over the same slots": (
                torch.cat([long + 72, long + 64]),
                None,
                (72, run + 8),
            ),
            "a run past the end after a run": (
                torch.cat([long + 96, long + 250]),
                IndexError,
                None,
            ),
            "a stray slot past the end after a run": (
                torch.cat([long + 128, torch.tensor([256])]),
                IndexError,
                None,
            ),
            "a stray slot one before the first counted from the end": (
                torch.cat([long + 112, torch.tensor([-256 - 1])]),
                IndexError,
                None,
            ),
            "a mask of every slot": (
                torch.ones(256, dtype=torch.bool),
                None,
                (200, 200),
            ),
        }
        for number, (name, (slots, error, kept)) in enumerate(cases.items()):
            num_rows = int(slots.sum()) if slots.dtype == torch.bool else len(slots)
            rows = 1000 * (number + 1) + torch.arange(num_rows, dtype=torch.int32)
            rows = rows[:, None, None].expand(-1, LAYERS, WIDTH)
            for cache in (plain, runs):
                with self.subTest(name, cache=cache.name):
                    if error is None:
                        cache.write_rows(slots, rows)
                    else:
                        with self.assertRaises(error):
                            cache.write_rows(slots, rows)
            with self.subTest(name):
                self.assertTrue(torch.equal(plain.buffer, runs.buffer))
                self.assertEqual(self._file_bytes(plain), self._file_bytes(runs))
                if kept is not None:
                    self.assertEqual(
                        int(runs.buffer[kept[0], 0, 0]), int(rows[kept[1], 0, 0])
                    )
        for cache in (plain, runs):
            # ``index_select`` takes no mask, with runs or without.
            with self.assertRaises((IndexError, RuntimeError)):
                cache.hold_rows(torch.ones(256, dtype=torch.bool))

    def test_cache_counts_its_reads_and_writes(self):
        engine = self.engine()
        cache = engine.cache
        req = engine.request()
        engine.prefill(req)  # one write of six rows
        engine.collect(req)
        path = cache.hold_rows(torch.tensor([1, 2]))
        cache.read_held_rows(
            path, 0, 2, out=torch.empty((2, LAYERS, WIDTH), dtype=torch.int32)
        )
        cache._ops_logged_at = 0.0
        with self.assertLogs(mod.logger, "INFO") as logs:
            cache.evict_page_cache()
        self.assertEqual(
            cache._op_calls,
            {
                "write_rows": 1,
                "evict_page_cache": 1,
                "read_rows": 1,
                "read_held_rows": 1,
            },
        )
        self.assertRegex(logs.output[-2], r"has spent .* s in 1 write_rows, ")
        # The longest call of each since the last report, then counted afresh.
        self.assertRegex(
            logs.output[-1],
            r"longest calls since the last report: \d+\.\d{3} s write_rows, "
            r"\d+\.\d{3} s evict_page_cache, \d+\.\d{3} s read_rows, "
            r"\d+\.\d{3} s read_held_rows, \d+\.\d{3} s hold_rows; "
            r"Dirty (\d+|None) kB, Writeback (\d+|None) kB, RssFile (\d+|None) kB$",
        )
        self.assertEqual(set(cache._op_longest.values()), {0.0})
        cache._ops_logged_at = 0.0
        with (
            patch.object(mod.time, "monotonic", side_effect=[100.0, 100.25]),
            self.assertLogs(mod.logger, "INFO") as logs,
        ):
            cache.read_rows(torch.tensor([1]))
        self.assertIn("0.250 s read_rows, ", logs.output[-1])
        self.assertIn("0.000 s write_rows, ", logs.output[-1])

    def test_proc_kb(self):
        text = "MemTotal:  100 kB\nDirty:      12 kB\nWriteback:   0 kB\nBad\n"
        with patch("builtins.open", mock_open(read_data=text)) as opened:
            self.assertEqual(
                mod._proc_kb("/proc/meminfo", "Dirty", "Writeback", "Missing"),
                [12, 0, None],
            )
        opened.assert_called_once_with("/proc/meminfo")
        with patch("builtins.open", side_effect=OSError):
            self.assertEqual(mod._proc_kb("/proc/self/status", "RssFile"), [None])

    def model_cache(self, name, **env):
        with patch.dict(os.environ, env):
            cache = mod.NvmeMmapHostCache(
                MODEL_SLOTS,
                MODEL_LAYERS,
                MODEL_WIDTH,
                name,
                cache_dir=self.tmp.name,
                # An eviction every few writes.
                evict_interval_bytes=96 * MODEL_LAYERS * MODEL_WIDTH * 4,
            )
        self.addCleanup(cache.destroy)
        return cache

    def check_random_operations(self, caches, seed, steps=120):
        """Run ``caches`` through the same random writes, holds, reads, retracts,
        evictions and flushes, against an array of what each slot holds: a read
        returns the rows last written, and a held file keeps the rows its slots
        had at the hold whatever is written, evicted or flushed after it."""
        rng = np.random.default_rng(seed)
        model = np.zeros((MODEL_SLOTS, MODEL_LAYERS, MODEL_WIDTH), dtype=np.int32)
        held = []  # per hold: its file in each cache, and the rows at the hold

        def some_slots():
            kind = rng.integers(3)
            if kind == 0:  # a prefill's run
                count = int(rng.integers(1, 160))
                first = int(rng.integers(0, MODEL_SLOTS - count))
                return np.arange(first, first + count)
            if kind == 1:  # a decode forward's rows
                return rng.choice(
                    MODEL_SLOTS, size=int(rng.integers(1, 48)), replace=False
                )
            firsts = rng.choice(MODEL_SLOTS // 64, size=3, replace=False) * 64
            return np.concatenate(
                [np.arange(f, f + rng.integers(1, 64)) for f in firsts]
            )

        def write(slots):
            rows = rng.integers(-(2**31), 2**31, (len(slots), *model.shape[1:]))
            rows = rows.astype(np.int32)
            for cache in caches:
                cache.write_rows(torch.from_numpy(slots), torch.from_numpy(rows))
            model[slots] = rows

        def hold(slots):
            paths = [cache.hold_rows(torch.from_numpy(slots)) for cache in caches]
            held.append((paths, model[slots].copy()))

        ops = ["write", "hold", "read", "read_held", "map", "retract", "evict", "flush"]
        for step in range(steps):
            op = rng.choice(ops, p=[0.42, 0.14, 0.12, 0.07, 0.07, 0.10, 0.05, 0.03])
            if op == "write":
                write(some_slots())
            elif op == "hold":
                # A request's rows, some of them listed twice.
                slots = some_slots()
                hold(rng.permutation(np.concatenate([slots, slots[::3]])))
            elif op == "read":
                slots = some_slots()
                for cache in caches:
                    rows = cache.read_rows(torch.from_numpy(slots)).numpy()
                    self.assertTrue(np.array_equal(rows, model[slots]), (step, op))
            elif op in ("read_held", "map") and held:
                paths, rows = held[int(rng.integers(len(held)))]
                offset = int(rng.integers(len(rows)))
                count = int(rng.integers(1, len(rows) - offset + 1))
                for cache, path in zip(caches, paths):
                    if op == "map":
                        got = cache.map_held_rows(path, offset, count)
                    else:
                        got = torch.empty((count, *model.shape[1:]), dtype=torch.int32)
                        cache.read_held_rows(path, offset, count, got)
                    self.assertTrue(
                        np.array_equal(got.numpy(), rows[offset : offset + count]),
                        (step, op),
                    )
            elif op == "retract":
                # The retracted request's slots are freed and taken again.
                slots = some_slots()
                hold(slots)
                write(slots)
            elif op == "evict":
                for cache in caches:
                    cache.evict_page_cache()
            elif op == "flush":
                for cache in caches:
                    cache.on_flush_cache()
                # A flush empties the file where the file system punches holes.
                model[:] = caches[0].buffer.numpy()
            for cache in caches:
                self.assertTrue(np.array_equal(cache.buffer.numpy(), model), (step, op))
                on_disk = os.pread(cache._fd, cache._nbytes, 0)
                self.assertEqual(on_disk, model.tobytes(), (step, op))
            for paths, rows in held:
                for path in paths:
                    with open(path, "rb") as f:
                        self.assertEqual(f.read(), rows.tobytes(), (step, op, path))
        return len(held)

    def test_random_operations_keep_the_rows_of_a_hold(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                caches = [
                    self.model_cache(f"plain{seed}", **{mod.RUN_IO_ENV: "0"}),
                    self.model_cache(f"runs{seed}", **{mod.RUN_IO_ENV: "1"}),
                ]
                self.assertGreater(self.check_random_operations(caches, seed), 10)
                self.assertGreater(caches[0]._op_calls["evict_page_cache"], 10)

    def test_release_req_snapshots_before_the_release(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        mod.set_global_indexer_capturer(engine.capturer)

        def retract(retracted, *, offload_kv):
            self.assertEqual(retracted.held_indexer_topk.end, 8)
            engine.retract(retracted)
            return True

        tree_cache = SimpleNamespace(req_to_token_pool=engine.pool)
        with patch.object(schedule_batch, "evict_from_tree_cache"):
            schedule_batch.release_req(
                req=req,
                remaing_req_count=0,
                tree_cache=tree_cache,
                request_retirer=SimpleNamespace(retract=retract),
            )
        # The reset keeps the held rows; only the collected ones are dropped.
        self.assertEqual(req.held_indexer_topk.end, 8)
        self.assertIsNone(req.indexer_topk)
        engine.prefill(req)
        self.assertEqual(engine.collect(req), [100 + p for p in range(8)])

        # An input_embeds request restarts its generation: the rows held for the
        # discarded tokens go with them.
        req.input_embeds = [[0.0]]
        with patch.object(schedule_batch, "evict_from_tree_cache"):
            schedule_batch.release_req(
                req=req,
                remaing_req_count=0,
                tree_cache=tree_cache,
                request_retirer=SimpleNamespace(
                    retract=lambda retracted, *, offload_kv: engine.retract(retracted)
                ),
            )
        self.assertEqual(len(req.output_ids), 0)
        self.assertIsNone(req.held_indexer_topk)
        gc.collect()
        self.assertEqual(self.held_files(), [])
        engine.prefill(req)
        engine.decode(req, 2)
        self.assertEqual(engine.collect(req), [300 + p for p in range(8)])


if __name__ == "__main__":
    unittest.main()
