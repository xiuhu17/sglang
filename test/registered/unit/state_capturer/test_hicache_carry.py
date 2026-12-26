"""HiCache carry of captured routing rows between device and host KV slots."""

import contextlib
import gc
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.state_capturer import hicache_carry
from sglang.srt.state_capturer.base import TopkCaptureOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, TOPK, DEVICE_ROWS, HOST_ROWS = 3, 4, 512, 1024
# A tree cache with HiCache on; only its cache_controller is read.
_HICACHE_TREE = SimpleNamespace(cache_controller=object())


def _capturer(name="routed_experts"):
    buffer = torch.zeros((DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32)
    return SimpleNamespace(
        host_cache=SimpleNamespace(
            buffer=buffer, num_layers=LAYERS, topk_size=TOPK, name=name
        )
    )


def _rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 1 << 20, (n, LAYERS, TOPK), generator=g, dtype=torch.int32)


def _slots(*ranges):
    return torch.cat([torch.arange(a, b) for a, b in ranges]).to(torch.int64)


def _req(slots):
    pool = SimpleNamespace(req_to_token=slots.reshape(1, -1).to(torch.int32))
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=0), extend_end=slots.numel()
    ), pool


@contextlib.contextmanager
def _global_capturers(experts, indexer=None):
    with (
        mock.patch(
            "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
            return_value=experts,
        ),
        mock.patch(
            "sglang.srt.state_capturer.indexer_topk.get_global_indexer_capturer",
            return_value=indexer,
        ),
    ):
        yield


class _CarryTestCase(CustomTestCase):
    def setUp(self):
        hicache_carry.reset()
        self.experts = _capturer("routed_experts")
        self.indexer = _capturer("indexer_topk")
        patcher = mock.patch.object(
            hicache_carry, "_capturers", return_value=[self.experts, self.indexer]
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(hicache_carry.reset)

    def _write(self, slots, rows):
        # With deferred loads, what reads or writes the host buffers outside the
        # carry makes the queued row copies first; this stands in for it.
        hicache_carry.settle("loop")
        for capturer in (self.experts, self.indexer):
            capturer.host_cache.buffer[slots] = rows

    def _output(self, slots, rows):
        """A capture output created by a forward and finalized later, as under overlap."""
        return [
            TopkCaptureOutput(out_cache_loc=slots, topk=rows, host_cache=c.host_cache)
            for c in (self.experts, self.indexer)
        ]

    def _assert_device(self, slots, rows):
        hicache_carry.settle("loop")
        for capturer in (self.experts, self.indexer):
            self.assertTrue(torch.equal(capturer.host_cache.buffer[slots], rows))


class TestBackupAndLoad(_CarryTestCase):
    def test_a_host_hit_restores_the_rows_into_new_device_slots(self):
        """#26975: load-back moves KV to new device slots, which must get its routing."""
        for device, host, new_device in (
            (_slots((0, 128)), _slots((300, 428)), _slots((200, 328))),
            (_slots((5, 9), (40, 44)), _slots((900, 908)), _slots((60, 64), (7, 11))),
        ):
            rows = _rows(device.numel(), seed=1)
            self._write(device, rows)
            hicache_carry.backup(device, host, HOST_ROWS)
            self._write(device, torch.zeros_like(rows))

            hicache_carry.load(host, new_device)

            self._assert_device(new_device, rows)

    def test_a_host_row_that_was_never_backed_up_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(_slots((10, 20)), _slots((0, 10)))

    def test_a_failed_overwrite_does_not_expose_the_previous_rows(self):
        device, host = _slots((0, 8)), _slots((100, 108))
        self._write(device, _rows(8, seed=2))
        hicache_carry.backup(device, host, HOST_ROWS)

        with mock.patch.object(hicache_carry, "_copy_rows", side_effect=OSError):
            with self.assertRaises(OSError):
                hicache_carry.backup(device, host, HOST_ROWS)

        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, device)

    def test_a_larger_host_pool_keeps_rows_already_carried(self):
        device, host = _slots((0, 8)), _slots((0, 8))
        rows = _rows(8, seed=3)
        self._write(device, rows)
        hicache_carry.backup(device, host, 16)
        hicache_carry.backup(_slots((8, 9)), _slots((600, 601)), HOST_ROWS)

        hicache_carry.load(host, _slots((100, 108)))

        self._assert_device(_slots((100, 108)), rows)

    def test_mismatched_slot_counts_are_refused(self):
        with self.assertRaisesRegex(ValueError, "device slots for"):
            hicache_carry.backup(_slots((0, 4)), _slots((0, 5)), HOST_ROWS)


class TestInflightChunks(_CarryTestCase):
    def _stash(self, req_slots, device, host):
        req, pool = _req(req_slots)
        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(device, host, HOST_ROWS)

    def test_a_chunk_stashed_before_its_capture_is_finalized_carries_the_final_rows(
        self,
    ):
        """Overlap scheduling stashes the chunk while its forward's rows are still pending."""
        slots, host = _slots((0, 64)), _slots((500, 564))
        final = _rows(64, seed=4)
        outputs = self._output(slots, final)

        self._stash(slots, slots, host)
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 264)))

        for output in outputs:
            output.finalize()
        hicache_carry.load(host, _slots((200, 264)))

        self._assert_device(_slots((200, 264)), final)

    def test_without_the_deferral_the_rows_carried_are_stale(self):
        """Control: the pre-fix order backs up the rows before the forward wrote them."""
        slots, host = _slots((0, 64)), _slots((500, 564))
        outputs = self._output(slots, _rows(64, seed=5))
        hicache_carry.backup(slots, host, HOST_ROWS)
        for output in outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 264)))

        self._assert_device(
            _slots((200, 264)), torch.zeros((64, LAYERS, TOPK), dtype=torch.int32)
        )

    def test_only_the_stashed_requests_rows_wait(self):
        req_slots, other = _slots((0, 32)), _slots((100, 132))
        other_rows = _rows(32, seed=6)
        self._write(other, other_rows)
        outputs = self._output(req_slots, _rows(32, seed=7))

        self._stash(req_slots, torch.cat([req_slots, other]), _slots((500, 564)))

        hicache_carry.load(_slots((532, 564)), _slots((300, 332)))
        self._assert_device(_slots((300, 332)), other_rows)
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(_slots((500, 532)), _slots((200, 232)))
        for output in outputs:
            output.finalize()

    def test_it_waits_for_every_output_in_flight_at_the_stash(self):
        """Pipelining can hold several of the request's chunks in flight at once."""
        first, second = _slots((0, 32)), _slots((32, 64))
        first_rows, second_rows = _rows(32, seed=8), _rows(32, seed=9)
        first_outputs = self._output(first, first_rows)
        second_outputs = self._output(second, second_rows)
        host = _slots((500, 564))

        self._stash(_slots((0, 64)), _slots((0, 64)), host)
        for output in first_outputs:
            output.finalize()
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 264)))
        for output in second_outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 264)))
        self._assert_device(_slots((200, 264)), torch.cat([first_rows, second_rows]))

    def test_a_host_row_backed_up_again_is_not_overwritten_by_the_late_deferral(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        outputs = self._output(slots, _rows(16, seed=10))
        self._stash(slots, slots, host)

        newer, newer_rows = _slots((100, 116)), _rows(16, seed=11)
        self._write(newer, newer_rows)
        hicache_carry.backup(newer, host, HOST_ROWS)
        for output in outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), newer_rows)

    def test_rows_loaded_into_a_slot_an_inflight_forward_writes_are_kept(self):
        """Overlap scheduling frees a finished request's last slot while the forward
        that writes it is still in flight; a host hit that takes the slot must keep
        the routing it loaded once that forward's rows land."""
        freed, loaded, host = _slots((0, 8)), _slots((4, 20)), _slots((500, 516))
        rows = _rows(16, seed=13)
        self._write(_slots((100, 116)), rows)
        hicache_carry.backup(_slots((100, 116)), host, HOST_ROWS)
        late = self._output(freed, _rows(8, seed=14))

        hicache_carry.load(host, loaded)
        for output in late:
            output.finalize()

        self._assert_device(loaded, rows)

    def test_nothing_is_deferred_when_no_capture_is_in_flight(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=12)
        self._write(slots, rows)

        self._stash(slots, slots, host)

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self.assertFalse(hicache_carry._deferred)

    def test_randomized_overlap_schedules_restore_the_routing_each_token_produced(self):
        """Chunks run, are stashed before or after their result, evicted and loaded back."""
        rng = random.Random(0)
        free_device = list(range(DEVICE_ROWS))
        free_host = list(range(HOST_ROWS))
        expected = {}  # host slot -> rows its token produced
        checked = 0
        for step in range(400):
            n = rng.randint(1, 24)
            if len(free_device) < 2 * n or len(free_host) < n:
                break
            device = torch.tensor([free_device.pop() for _ in range(n)])
            rows = _rows(n, seed=1000 + step)
            outputs = self._output(device, rows)
            host = torch.tensor([free_host.pop() for _ in range(n)])
            stash_first = rng.random() < 0.5
            if not stash_first:
                for output in outputs:
                    output.finalize()
            self._stash(device, device, host)
            if stash_first:
                for output in outputs:
                    output.finalize()
            for slot, row in zip(host.tolist(), rows):
                expected[slot] = row
            # Evict: the device slots go to another request.
            self._write(device, torch.zeros_like(rows))
            free_device[:0] = device.tolist()
            if rng.random() < 0.7:
                target = torch.tensor([free_device.pop() for _ in range(n)])
                hicache_carry.load(host, target)
                hicache_carry.settle("loop")
                for capturer in (self.experts, self.indexer):
                    restored = capturer.host_cache.buffer[target]
                    self.assertTrue(
                        torch.equal(
                            restored, torch.stack([expected[s] for s in host.tolist()])
                        )
                    )
                checked += n
                free_device[:0] = target.tolist()
            # The host copy is dropped; its slots serve a later eviction.
            free_host[:0] = host.tolist()
        self.assertGreater(checked, 1000)
        self.assertFalse(hicache_carry._deferred)


class TestLoadsWhileCapturesAreInFlight(_CarryTestCase):
    """A load made while captures are in flight stamps its device slots; a capture
    that started before the load leaves those slots alone when it lands."""

    def _carried(self, host, seed):
        """Rows an evicted request left in the carry at ``host``."""
        rows = _rows(host.numel(), seed)
        scratch = _slots((DEVICE_ROWS - host.numel(), DEVICE_ROWS))
        self._write(scratch, rows)
        hicache_carry.backup(scratch, host, HOST_ROWS)
        self._write(scratch, torch.zeros_like(rows))
        return rows

    def _stash(self, slots, host):
        req, pool = _req(slots)
        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(slots, host, HOST_ROWS)

    @staticmethod
    def _land(outputs):
        for output in outputs:
            output.finalize()

    def _assert_no_deferral(self):
        self.assertFalse(hicache_carry._waiting)
        self.assertFalse(hicache_carry._waiters)
        self.assertFalse(hicache_carry._reloads)
        self.assertFalse(hicache_carry._deferred)

    def test_only_the_loaded_slots_are_skipped(self):
        freed, loaded, host = _slots((0, 8)), _slots((4, 20)), _slots((500, 516))
        rows, late_rows = self._carried(host, seed=30), _rows(8, seed=31)
        late = self._output(freed, late_rows)

        hicache_carry.load(host, loaded)
        self._land(late)

        self._assert_device(loaded, rows)
        self._assert_device(_slots((0, 4)), late_rows[:4])

    def test_the_loaded_rows_stay_when_their_host_rows_are_reused(self):
        """The host copy can be dropped and its slots reused before the captures in
        flight at the load have landed."""
        loaded, host = _slots((4, 20)), _slots((500, 516))
        rows = self._carried(host, seed=32)
        late = self._output(_slots((0, 8)), _rows(8, seed=33))

        hicache_carry.load(host, loaded)
        self._carried(host, seed=34)
        self._land(late)

        self._assert_device(loaded, rows)

    def test_the_latest_load_into_a_slot_is_the_one_kept(self):
        first_host, second_host = _slots((500, 508)), _slots((600, 608))
        first = self._carried(first_host, seed=35)
        second = self._carried(second_host, seed=36)
        late = self._output(_slots((0, 12)), _rows(12, seed=37))

        hicache_carry.load(first_host, _slots((0, 8)))
        self._assert_device(_slots((0, 8)), first)
        # The request that loaded them is aborted; the forward that takes its slots
        # is aborted in flight too, and another host hit takes some of them.
        between_rows = _rows(12, seed=73)
        between = self._output(_slots((0, 12)), between_rows)
        hicache_carry.load(second_host, _slots((4, 12)))
        self._land(late)
        self._assert_device(_slots((0, 4)), first[:4])
        self._land(between)

        self._assert_device(_slots((0, 4)), between_rows[:4])
        self._assert_device(_slots((4, 12)), second)

    def test_a_forward_started_after_the_load_writes_the_slot(self):
        """A load whose allocation then fails gives its slots back; the forward that
        takes them next owns them, also while the older one is still in flight."""
        slots, host = _slots((4, 20)), _slots((500, 516))
        self._carried(host, seed=38)
        older_rows, newer_rows = _rows(8, seed=39), _rows(16, seed=40)
        older = self._output(_slots((0, 8)), older_rows)

        hicache_carry.load(host, slots)
        newer = self._output(slots, newer_rows)
        # A later load elsewhere: the newer forward started before that one only.
        hicache_carry.load(host, _slots((100, 116)))
        self._land(older)
        self._land(newer)

        self._assert_device(_slots((0, 4)), older_rows[:4])
        self._assert_device(slots, newer_rows)

    def test_the_landing_order_does_not_decide_which_rows_stay(self):
        """With two forwards in flight, the one that started before the load skips
        the slot and the one that started after it writes it, whichever lands first."""
        host = _slots((500, 508))
        self._carried(host, seed=41)
        for start, in_order in ((0, True), (100, False)):
            with self.subTest(in_order=in_order):
                slots = _slots((start, start + 8))
                older = self._output(slots, _rows(8, seed=42))
                hicache_carry.load(host, slots)
                newer_rows = _rows(8, seed=43)
                newer = self._output(slots, newer_rows)

                for outputs in (older, newer) if in_order else (newer, older):
                    self._land(outputs)

                self._assert_device(slots, newer_rows)
                self._assert_no_deferral()

    def test_without_a_load_the_capture_is_written_as_it_is(self):
        slots, rows = _slots((0, 8)), _rows(8, seed=44)
        host = _slots((500, 508))
        self._carried(host, seed=45)
        for load in (False, True):
            with self.subTest(load=load):
                output = TopkCaptureOutput(
                    out_cache_loc=slots, topk=rows, host_cache=self.experts.host_cache
                )
                if load:
                    # Into slots this forward does not write.
                    hicache_carry.load(host, _slots((100, 108)))
                    hicache_carry.settle("loop")
                with mock.patch.object(self.experts.host_cache, "buffer") as buffer:
                    output.finalize()

                (written_slots, written_rows), _ = buffer.__setitem__.call_args
                self.assertIs(written_slots, slots)
                self.assertIs(written_rows, rows)

    def test_a_load_with_no_capture_in_flight_stamps_nothing(self):
        host = _slots((500, 516))
        rows = self._carried(host, seed=46)
        loads = hicache_carry._loads

        hicache_carry.load(host, _slots((0, 16)))
        late_rows = _rows(16, seed=47)
        self._land(self._output(_slots((0, 16)), late_rows))

        self.assertEqual(hicache_carry._loads, loads)
        self.assertIsNone(hicache_carry._loaded_at)
        self._assert_device(_slots((0, 16)), late_rows)
        self.assertFalse(torch.equal(rows, late_rows))

    def test_a_stamped_load_leaves_no_bookkeeping(self):
        host = _slots((500, 516))
        rows = self._carried(host, seed=48)
        for start, end in ((0, "finalized"), (100, "released"), (200, "collected")):
            with self.subTest(end=end):
                loaded = _slots((start + 4, start + 20))
                outputs = self._output(_slots((start, start + 8)), _rows(8, seed=49))

                hicache_carry.load(host, loaded)
                self._assert_no_deferral()
                if end == "finalized":
                    self._land(outputs)
                elif end == "released":
                    for output in outputs:
                        output.release()
                else:
                    with self.assertLogs(hicache_carry.logger, "WARNING"):
                        del outputs
                        gc.collect()

                self._assert_device(loaded, rows)
                self.assertFalse(hicache_carry._outstanding)
                self._assert_no_deferral()

    def test_a_capture_landing_after_a_reset_is_written_whole(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        self._carried(host, seed=50)
        late_rows = _rows(16, seed=51)
        late = self._output(slots, late_rows)
        hicache_carry.load(host, slots)
        gone = (self.experts, self.indexer)

        hicache_carry.reset()
        # The next capturers load the same slots while one of their forwards runs.
        self.experts, self.indexer = _capturer("routed_experts"), _capturer("indexer")
        hicache_carry._capturers.return_value = [self.experts, self.indexer]
        rows = self._carried(host, seed=74)
        inflight = self._output(_slots((100, 108)), _rows(8, seed=75))
        hicache_carry.load(host, slots)
        self._land(late)
        self._land(inflight)

        hicache_carry.settle("loop")
        for capturer in gone:
            self.assertTrue(torch.equal(capturer.host_cache.buffer[slots], late_rows))
        self._assert_device(slots, rows)

    def test_a_reset_forgets_the_stamps_of_the_capturers_that_are_gone(self):
        host = _slots((500, 516))
        self._carried(host, seed=52)
        late = self._output(_slots((0, 8)), _rows(8, seed=53))
        hicache_carry.load(host, _slots((0, 16)))
        self._land(late)

        hicache_carry.reset()
        self.experts, self.indexer = _capturer("routed_experts"), _capturer("indexer")
        for capturer in (self.experts, self.indexer):
            capturer.host_cache.buffer = torch.zeros(
                (2 * DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32
            )
        hicache_carry._capturers.return_value = [self.experts, self.indexer]
        rows = self._carried(host, seed=54)
        slots = torch.cat([_slots((0, 16)), _slots((DEVICE_ROWS, DEVICE_ROWS + 16))])
        owned_rows = _rows(32, seed=55)
        owned = self._output(slots, owned_rows)
        loaded = _slots((DEVICE_ROWS + 100, DEVICE_ROWS + 116))
        hicache_carry.load(host, loaded)
        self._land(owned)

        self._assert_device(slots, owned_rows)
        self._assert_device(loaded, rows)

    def test_the_stamps_are_kept_when_the_capturers_get_more_rows(self):
        """As when the capturers are set again without the old ones being destroyed."""
        host = _slots((500, 516))
        rows = self._carried(host, seed=76)
        late = self._output(_slots((0, 8)), _rows(8, seed=77))
        hicache_carry.load(host, _slots((4, 20)))

        hicache_carry.settle("loop")
        for capturer in (self.experts, self.indexer):
            buffer = torch.zeros((2 * DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32)
            buffer[:DEVICE_ROWS] = capturer.host_cache.buffer
            capturer.host_cache.buffer = buffer
        beyond = _slots((DEVICE_ROWS + 4, DEVICE_ROWS + 20))
        hicache_carry.load(host, beyond)
        self._land(late)

        self._assert_device(_slots((4, 20)), rows)
        self._assert_device(beyond, rows)

    def test_the_stamps_cover_the_capturer_that_holds_the_most_rows(self):
        self.indexer.host_cache.buffer = torch.zeros(
            (2 * DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32
        )
        host = _slots((500, 516))
        rows = self._carried(host, seed=84)
        beyond, beyond_rows = _slots((DEVICE_ROWS, DEVICE_ROWS + 8)), _rows(8, seed=85)
        output = TopkCaptureOutput(
            out_cache_loc=beyond, topk=beyond_rows, host_cache=self.indexer.host_cache
        )

        hicache_carry.load(host, _slots((0, 16)))
        output.finalize()

        self._assert_device(_slots((0, 16)), rows)
        self.assertTrue(
            torch.equal(self.indexer.host_cache.buffer[beyond], beyond_rows)
        )

    def test_the_output_returned_through_the_pipeline_skips_what_was_loaded_since_its_first_stage(
        self,
    ):
        from sglang.srt.managers import scheduler_pp_mixin
        from sglang.srt.state_capturer import routed_experts

        slots, loaded, host = _slots((0, 16)), _slots((8, 24)), _slots((500, 516))
        rows, final = self._carried(host, seed=56), _rows(16, seed=57)
        first_stage = TopkCaptureOutput(
            out_cache_loc=slots,
            topk=_rows(16, seed=58),
            host_cache=self.experts.host_cache,
        )
        source = scheduler_pp_mixin._pp_routed_experts_source(
            SimpleNamespace(routed_experts_output=first_stage)
        )
        hicache_carry.load(host, loaded)

        with (
            mock.patch.object(
                routed_experts, "get_global_experts_capturer", return_value=self.experts
            ),
            mock.patch.object(routed_experts, "async_d2h", side_effect=lambda t: t),
        ):
            returned = routed_experts.returned_routed_experts_output(
                rows=final, source=source
            )
        returned.finalize()

        buffer = self.experts.host_cache.buffer
        self.assertTrue(torch.equal(buffer[_slots((0, 8))], final[:8]))
        self.assertTrue(torch.equal(buffer[loaded], rows))
        self.assertFalse(hicache_carry._outstanding)

    def test_each_capturers_output_skips_the_loaded_slots_when_it_lands(self):
        """The two capturers' outputs of one forward land one after the other."""
        cache = self.indexer.host_cache
        freed, loaded, host = _slots((0, 8)), _slots((4, 20)), _slots((500, 516))
        rows = self._carried(host, seed=59)
        experts_rows, indexer_rows = _rows(8, seed=60), _rows(8, seed=61)
        experts_output, indexer_output = (
            TopkCaptureOutput(
                out_cache_loc=freed, topk=topk, host_cache=capturer.host_cache
            )
            for capturer, topk in (
                (self.experts, experts_rows),
                (self.indexer, indexer_rows),
            )
        )
        hicache_carry.load(host, loaded)

        experts_output.finalize()
        self._assert_device(loaded, rows)
        self.assertTrue(
            torch.equal(self.experts.host_cache.buffer[:4], experts_rows[:4])
        )
        self.assertFalse(cache.buffer[:4].any())
        indexer_output.finalize()

        self._assert_device(loaded, rows)
        self.assertTrue(torch.equal(cache.buffer[:4], indexer_rows[:4]))
        self._assert_no_deferral()

    def test_a_load_into_a_slot_a_deferred_backup_waits_for_leaves_the_backup_its_capture(
        self,
    ):
        """A stashed chunk is aborted before its capture lands and a host hit takes
        its slots: the backup still carries the rows the capture writes there."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        loaded, loaded_host = _slots((4, 12)), _slots((600, 608))
        captured = _rows(16, seed=62)
        rows = self._carried(loaded_host, seed=63)
        outputs = self._output(slots, captured)
        self._stash(slots, host)

        hicache_carry.load(loaded_host, loaded)
        self.assertEqual(len(hicache_carry._reloads), 1)
        self._land(outputs)

        self._assert_device(loaded, rows)
        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), captured)
        self._assert_no_deferral()

    def test_a_load_after_one_that_kept_a_copy_is_written_after_it(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        first_host, second_host = _slots((600, 608)), _slots((700, 708))
        captured = _rows(16, seed=64)
        first = self._carried(first_host, seed=65)
        second = self._carried(second_host, seed=66)
        outputs = self._output(slots, captured)
        self._stash(slots, host)

        hicache_carry.load(first_host, _slots((12, 20)))
        # Slots 16-19 are freed again and loaded again; no deferred backup waits
        # for them, but the first load's copy is still to be written to them.
        hicache_carry.load(second_host, _slots((16, 24)))
        self.assertEqual(len(hicache_carry._reloads), 2)
        self._land(outputs)

        self._assert_device(_slots((12, 16)), first[:4])
        self._assert_device(_slots((16, 24)), second)
        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), captured)
        self._assert_no_deferral()

    def test_a_kept_copy_stays_when_its_host_rows_are_reused(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        loaded, loaded_host = _slots((4, 12)), _slots((600, 608))
        rows = self._carried(loaded_host, seed=78)
        outputs = self._output(slots, _rows(16, seed=79))
        self._stash(slots, host)

        hicache_carry.load(loaded_host, loaded)
        self._carried(loaded_host, seed=80)
        self._land(outputs)

        self._assert_device(loaded, rows)
        self._assert_no_deferral()

    def test_a_load_that_kept_a_copy_leaves_no_stamp_on_its_slots(self):
        """The forward that takes the slots once the copy is written owns them."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        loaded_host = _slots((600, 608))
        self._carried(loaded_host, seed=81)
        outputs = self._output(slots, _rows(16, seed=82))
        self._stash(slots, host)
        hicache_carry.load(loaded_host, _slots((4, 12)))
        self._land(outputs)

        newer_rows = _rows(16, seed=83)
        newer = self._output(slots, newer_rows)
        hicache_carry.load(loaded_host, _slots((100, 108)))
        self._land(newer)

        self._assert_device(slots, newer_rows)
        self._assert_no_deferral()

    def test_a_slot_stashed_after_it_was_loaded_carries_the_loaded_rows(self):
        prefix, chunk, host = _slots((0, 16)), _slots((16, 24)), _slots((500, 524))
        prefix_host = _slots((600, 616))
        rows, chunk_rows = self._carried(prefix_host, seed=67), _rows(8, seed=68)
        late = self._output(_slots((0, 8)), _rows(8, seed=69))

        hicache_carry.load(prefix_host, prefix)
        # The request that loaded its prefix runs a chunk and is stashed.
        outputs = self._output(chunk, chunk_rows)
        self._stash(_slots((0, 24)), host)
        self._assert_device(prefix, rows)
        self._land(late)
        self._land(outputs)

        self._assert_device(prefix, rows)
        hicache_carry.load(host, _slots((200, 224)))
        self._assert_device(_slots((200, 224)), torch.cat([rows, chunk_rows]))
        self._assert_no_deferral()

    def test_the_first_skips_and_kept_copies_are_logged(self):
        host = _slots((500, 516))
        self._carried(host, seed=70)
        with (
            mock.patch.multiple(
                hicache_carry, _kept_loads=0, _skipping_outputs=0, _skipped_slots=0
            ),
            self.assertLogs(hicache_carry.logger, "INFO") as logs,
        ):
            for start in (0, 100, 200):
                late = self._output(_slots((start, start + 8)), _rows(8, seed=71))
                hicache_carry.load(host, _slots((start + 4, start + 20)))
                self._land(late)
            outputs = self._output(_slots((300, 316)), _rows(16, seed=72))
            self._stash(_slots((300, 316)), _slots((700, 716)))
            hicache_carry.load(host, _slots((304, 320)))
            self._land(outputs)

        # Each forward lands two outputs: the 1st, 2nd and 4th of the six are logged.
        skipped = [line for line in logs.output if "skipped 4 of its 8 slots" in line]
        self.assertEqual(len(skipped), 3)
        self.assertIn("4 such outputs and 16 slots so far", skipped[-1])
        kept = [line for line in logs.output if "kept a copy" in line]
        self.assertEqual(len(kept), 1)
        self.assertIn(
            f"1 such load-backs so far, {hicache_carry._loads} stamped", kept[0]
        )


class _Thing:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class _Schedule:
    """A random overlap or pipeline schedule, and a ledger of the rows every owned
    device slot and every carried host row must hold after each of its events.

    Chunks run (their captures land later, in the order they started), are
    stashed, backed up, freed (also while their forward is in flight) and loaded
    back into the slots freed last.
    """

    EVENTS = ("forward", "land", "free", "stash", "backup", "load", "drop")
    WEIGHTS = (3, 3, 4, 2, 1, 4, 1)

    def __init__(self, test, seed, carry=hicache_carry):
        self.test, self.carry, self.rng = test, carry, random.Random(seed)
        self.depth = self.rng.choice((1, 2, 3))
        self.row_seed = 100_000 * (seed + 1)
        self.free_device = list(range(DEVICE_ROWS))
        self.free_host = list(range(HOST_ROWS))
        self.inflight = []  # forwards that have not landed, oldest first
        self.chunks = []  # chunks that own their device slots
        self.groups = []  # host copies that can still be loaded
        self.backups = []  # deferred backups that have not copied their rows yet
        self.rewrites = []  # per load that kept a copy: the forwards it waits for
        self.rows = torch.zeros((DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32)
        self.final = torch.zeros(DEVICE_ROWS, dtype=torch.bool)
        self.host_rows = torch.zeros((HOST_ROWS, LAYERS, TOPK), dtype=torch.int32)
        self.host_ready = torch.zeros(HOST_ROWS, dtype=torch.bool)
        self.loads = self.kept = 0

    def step(self):
        event = self.rng.choices(self.EVENTS, self.WEIGHTS)[0]
        getattr(self, "_" + event)()
        return event

    def finish(self):
        while self.inflight:
            self._land()

    def problems(self):
        """What a reader of the capturers and the carry would get wrong now."""
        found = []
        self.carry.settle("loop")
        for capturer in (self.test.experts, self.test.indexer):
            name = capturer.host_cache.name
            buffer = capturer.host_cache.buffer
            if not torch.equal(buffer[self.final], self.rows[self.final]):
                found.append(f"{name}: an owned device slot holds another row")
            carry = getattr(capturer, "_hicache_carry", None)
            if carry is None:
                continue
            if not carry.valid[self.host_ready].all():
                found.append(f"{name}: a carried host row is not valid")
            if not torch.equal(
                carry.store[self.host_ready], self.host_rows[self.host_ready]
            ):
                found.append(f"{name}: a carried host row holds another row")
        return found

    def _take(self, free, n, blocked=()):
        usable = [slot for slot in free if slot not in blocked]
        if len(usable) < n:
            return None
        taken = usable[-n:] if self.rng.random() < 0.7 else self.rng.sample(usable, n)
        for slot in taken:
            free.remove(slot)
        return torch.tensor(taken, dtype=torch.int64)

    def _pick(self, running):
        """A chunk; with probability ``running`` one whose forward is in flight."""
        chunks = [chunk for chunk in self.chunks if chunk.forward is not None]
        if not chunks or self.rng.random() >= running:
            chunks = self.chunks
        return self.rng.choice(chunks)

    def _settle(self, chunk):
        if chunk.forward is None and not chunk.waits:
            self.rows[chunk.slots] = chunk.rows
            self.final[chunk.slots] = True

    def _carry_group(self, chunk, host, waits):
        group = _Thing(host=host, rows=chunk.rows, waits=waits)
        self.groups.append(group)
        self._ready(group)

    def _ready(self, group):
        if not group.waits and group in self.groups:
            self.host_rows[group.host] = group.rows
            self.host_ready[group.host] = True

    def _forward(self):
        if len(self.inflight) >= self.depth:
            return
        slots = self._take(self.free_device, self.rng.randint(1, 12))
        if slots is None:
            return
        self.row_seed += 1
        rows = _rows(slots.numel(), self.row_seed)
        chunk = _Thing(slots=slots, rows=rows, waits=set())
        chunk.forward = _Thing(outputs=self.test._output(slots, rows))
        self.chunks.append(chunk)
        self.inflight.append(chunk.forward)

    def _land(self):
        if not self.inflight:
            return
        forward = self.inflight.pop(0)
        for output in forward.outputs:
            output.finalize()
        for waits in (
            [chunk.waits for chunk in self.chunks]
            + [backup.waits for backup in self.backups]
            + self.rewrites
        ):
            waits.discard(forward)
        for chunk in self.chunks:
            if chunk.forward is forward:
                chunk.forward = None
            self._settle(chunk)
        self.backups = [backup for backup in self.backups if backup.waits]
        self.rewrites = [waits for waits in self.rewrites if waits]
        for group in self.groups:
            self._ready(group)

    def _free(self):
        if not self.chunks:
            return
        # Mostly a chunk whose forward is in flight: an abort, or a stop token.
        chunk = self._pick(running=0.6)
        self.chunks.remove(chunk)
        self.final[chunk.slots] = False
        self.free_device.extend(chunk.slots.tolist())

    def _stash(self):
        """A backup inside ``deferring_inflight``: it waits for the captures in flight."""
        if not self.chunks:
            return
        chunk = self._pick(running=0.5)
        host = self._take(self.free_host, chunk.slots.numel())
        if host is None:
            return
        req, pool = _req(chunk.slots)
        with self.carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            self.carry.backup(chunk.slots, host, HOST_ROWS)
        waits = set(self.inflight)
        if waits:
            self.backups.append(
                _Thing(
                    device=set(chunk.slots.tolist()), waits=waits, capture=chunk.forward
                )
            )
        self._carry_group(chunk, host, waits)

    def _backup(self):
        """A backup of rows that are final, as at a finished request's checkpoint."""
        final = [c for c in self.chunks if c.forward is None and not c.waits]
        if not final:
            return
        chunk = self.rng.choice(final)
        host = self._take(self.free_host, chunk.slots.numel())
        if host is None:
            return
        self.carry.backup(chunk.slots, host, HOST_ROWS)
        self._carry_group(chunk, host, set())

    def _load(self):
        ready = [group for group in self.groups if not group.waits]
        if not ready:
            return
        group = self.rng.choice(ready)
        # A slot whose deferred backup still waits, but not for the capture that
        # writes the slot: a stashed chunk keeps its slots until it is copied.
        blocked = set()
        for backup in self.backups:
            if backup.capture not in self.inflight:
                blocked |= backup.device
        slots = self._take(self.free_device, group.host.numel(), blocked)
        if slots is None:
            return
        taken = set(slots.tolist())
        kept = bool(self.inflight) and (
            bool(self.rewrites) or any(backup.device & taken for backup in self.backups)
        )
        self.carry.load(group.host, slots)
        self.loads += bool(self.inflight)
        self.kept += kept
        chunk = _Thing(
            slots=slots,
            rows=group.rows,
            forward=None,
            waits=set(self.inflight) if kept else set(),
        )
        if kept:
            self.rewrites.append(chunk.waits)
        self.chunks.append(chunk)
        self._settle(chunk)

    def _drop(self):
        """The host copy is dropped; its slots serve a later backup."""
        if not self.groups:
            return
        group = self.rng.choice(self.groups)
        self.groups.remove(group)
        self.host_ready[group.host] = False
        self.free_host.extend(group.host.tolist())


class TestRandomSchedules(_CarryTestCase):
    def test_every_owned_slot_and_carried_row_holds_its_rows_after_every_event(self):
        skipped, kept, stamped = 0, 0, 0
        for seed in range(12):
            hicache_carry.reset()
            self.experts, self.indexer = (
                _capturer("routed_experts"),
                _capturer("indexer"),
            )
            hicache_carry._capturers.return_value = [self.experts, self.indexer]
            before = (
                hicache_carry._skipped_slots,
                hicache_carry._kept_loads,
                hicache_carry._loads,
            )
            schedule = _Schedule(self, seed)
            for step in range(400):
                event = schedule.step()
                self.assertEqual(schedule.problems(), [], (seed, step, event))
            schedule.finish()

            self.assertEqual(schedule.problems(), [], seed)
            self.assertEqual(hicache_carry._kept_loads - before[1], schedule.kept)
            self.assertEqual(
                hicache_carry._loads - before[2], schedule.loads - schedule.kept
            )
            self.assertFalse(hicache_carry._outstanding)
            self.assertFalse(hicache_carry._waiting)
            self.assertFalse(hicache_carry._waiters)
            self.assertFalse(hicache_carry._deferred)
            self.assertFalse(hicache_carry._reloads)
            skipped += hicache_carry._skipped_slots - before[0]
            kept += schedule.kept
            stamped += schedule.loads - schedule.kept
        self.assertGreater(skipped, 100)
        self.assertGreater(kept, 20)
        self.assertGreater(stamped, 200)


class TestCaptureOutputLifecycle(_CarryTestCase):
    """Every output a deferral waits for must end: finalized, released, or handed
    to the output that writes its rows. One that never ends would hold every
    later deferral, and a load of those host rows would raise."""

    def _deferred(self, slots, host):
        req, pool = _req(slots)
        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(slots, host, HOST_ROWS)

    def _assert_drained(self):
        self.assertFalse(hicache_carry._outstanding)
        self.assertFalse(hicache_carry._waiting)
        self.assertFalse(hicache_carry._waiters)

    def test_an_idle_batchs_outputs_are_released_by_its_result(self):
        """DP attention runs idle forwards that capture nothing and are never finalized."""
        from sglang.srt.managers.scheduler_components import batch_result_processor
        from sglang.srt.managers.utils import GenerationBatchResult

        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=20)
        self._write(slots, rows)
        idle = self._output(
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, LAYERS, TOPK), dtype=torch.int32),
        )
        self._deferred(slots, host)
        result = GenerationBatchResult(
            routed_experts_output=idle[0], indexer_topk_output=idle[1]
        )
        processor = SimpleNamespace(output_streamer=mock.MagicMock())

        batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_idle(
            processor, SimpleNamespace(reqs=[], return_logprob=False), result
        )

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self.assertIsNone(result.routed_experts_output)
        self._assert_drained()

    def test_an_output_dropped_without_finalize_is_released_when_collected(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=21)
        self._write(slots, rows)
        outputs = self._output(_slots((300, 316)), _rows(16, seed=22))
        self._deferred(slots, host)

        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del outputs
            gc.collect()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self._assert_drained()

    def test_a_stash_whose_outputs_are_all_dropped_inside_it_still_carries_its_rows(
        self,
    ):
        """The stash ends with no output left in flight for its deferred backup to
        wait for: waiting for none, it would never copy, and a load of those host
        rows would raise."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=27)
        self._write(slots, rows)
        outputs = self._output(_slots((300, 316)), _rows(16, seed=28))
        req, pool = _req(slots)

        with self.assertLogs(hicache_carry.logger, "WARNING"):
            with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
                hicache_carry.backup(slots, host, HOST_ROWS)
                del outputs
                gc.collect()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)

    def test_a_stash_whose_outputs_are_all_finalized_inside_it_carries_the_final_rows(
        self,
    ):
        slots, host = _slots((0, 16)), _slots((500, 516))
        final = _rows(16, seed=29)
        outputs = self._output(slots, final)
        req, pool = _req(slots)

        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(slots, host, HOST_ROWS)
            for output in outputs:
                output.finalize()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), final)
        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)

    def test_a_stash_that_a_load_ran_inside_does_not_carry_the_loaded_rows(self):
        """With its outputs all finalized inside it, a load into its slots inside it
        too leaves the loaded rows there, whichever came first. The stash does not
        copy them at its end: its host rows stay invalid, as they did before a
        stash copied at its end at all."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        loaded_host = _slots((600, 616))
        self._write(_slots((100, 116)), _rows(16, seed=30))
        hicache_carry.backup(_slots((100, 116)), loaded_host, HOST_ROWS)
        req, pool = _req(slots)

        for load_first in (False, True):
            with self.subTest(load_first=load_first):
                outputs = self._output(slots, _rows(16, seed=31))
                with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
                    hicache_carry.backup(slots, host, HOST_ROWS)
                    if load_first:
                        hicache_carry.load(loaded_host, slots)
                    for output in outputs:
                        output.finalize()
                    if not load_first:
                        hicache_carry.load(loaded_host, slots)

                self.assertFalse(hicache_carry._outstanding)
                for capturer in (self.experts, self.indexer):
                    self.assertFalse(capturer._hicache_carry.valid[host].any())
                with self.assertRaisesRegex(RuntimeError, "never backed up"):
                    hicache_carry.load(host, _slots((200, 216)))

    def test_the_output_returned_through_the_pipeline_takes_over_the_first_stages_id(
        self,
    ):
        """Under PP the first stage's output only records the slots; the output built
        from the rows the last stage sends back is the one finalized."""
        from sglang.srt.managers import scheduler_pp_mixin
        from sglang.srt.state_capturer import routed_experts

        slots, host = _slots((0, 16)), _slots((500, 516))
        final = _rows(16, seed=23)
        first_stage = TopkCaptureOutput(
            out_cache_loc=slots,
            topk=_rows(16, seed=24),
            host_cache=self.experts.host_cache,
        )
        self._deferred(slots, host)
        source = scheduler_pp_mixin._pp_routed_experts_source(
            SimpleNamespace(routed_experts_output=first_stage)
        )
        # The first stage's own output goes away with its result.
        del first_stage
        gc.collect()
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 216)))

        with (
            mock.patch.object(
                routed_experts, "get_global_experts_capturer", return_value=self.experts
            ),
            mock.patch.object(routed_experts, "async_d2h", side_effect=lambda t: t),
        ):
            returned = routed_experts.returned_routed_experts_output(
                rows=final, source=source
            )
        del source
        gc.collect()
        returned.finalize()

        hicache_carry.load(host, _slots((200, 216)))
        hicache_carry.settle("loop")
        self.assertTrue(
            torch.equal(self.experts.host_cache.buffer[_slots((200, 216))], final)
        )
        self._assert_drained()

    def test_a_rank_without_a_host_cache_registers_nothing(self):
        TopkCaptureOutput(
            out_cache_loc=_slots((0, 4)), topk=_rows(4, 1), host_cache=None
        )
        self.assertFalse(hicache_carry._outstanding)

    def test_many_finalized_outputs_leave_no_bookkeeping(self):
        for step in range(50):
            slots = _slots((step, step + 1))
            outputs = self._output(slots, _rows(1, seed=step))
            self._deferred(slots, _slots((500 + step, 501 + step)))
            for output in outputs:
                output.finalize()
        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)

    def test_without_hicache_a_stash_reads_no_slots(self):
        """R3 with overlap and no HiCache: reading the slots would sync every chunk."""
        outputs = self._output(_slots((0, 16)), _rows(16, seed=25))
        get_pool = mock.MagicMock()

        with hicache_carry.deferring_inflight(
            SimpleNamespace(), SimpleNamespace(cache_controller=None), get_pool
        ):
            pass

        get_pool.assert_not_called()
        for output in outputs:
            output.finalize()

    def test_destroying_a_capturer_forgets_its_outputs_in_flight(self):
        from sglang.srt.state_capturer import routed_experts

        outputs = self._output(_slots((0, 4)), _rows(4, seed=26))
        self._deferred(_slots((0, 4)), _slots((500, 504)))
        with mock.patch.object(
            routed_experts,
            "get_resources",
            return_value=SimpleNamespace(experts_capturer=None),
        ):
            routed_experts.destroy_global_experts_capturer()

        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)
        del outputs


class TestHostMemory(_CarryTestCase):
    """The store has a row per HiCache host slot, so it is sized and checked when
    HiCache starts, like the host KV pool, not grown on the first backup."""

    PER_TOKEN = 2 * (LAYERS * TOPK * 4 + 1 + 8)

    def test_the_store_takes_a_row_per_host_slot_and_its_bookkeeping(self):
        self.assertEqual(hicache_carry.host_bytes_per_token(), self.PER_TOKEN)

    def test_the_stores_are_allocated_for_every_host_slot_at_start(self):
        hicache_carry.allocate(HOST_ROWS)

        for capturer in (self.experts, self.indexer):
            carry = capturer._hicache_carry
            self.assertEqual(carry.store.shape, (HOST_ROWS, LAYERS, TOPK))
            self.assertEqual(carry.valid.shape[0], HOST_ROWS)

    def test_a_store_that_does_not_fit_in_free_host_memory_is_refused(self):
        with mock.patch(
            "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
            return_value=self.PER_TOKEN * HOST_ROWS - 1,
        ):
            with self.assertRaisesRegex(ValueError, "routing carry needs"):
                hicache_carry.allocate(HOST_ROWS)
        self.assertFalse(hasattr(self.experts, "_hicache_carry"))

    def test_auto_sizing_counts_the_store_with_the_kv_it_follows(self):
        from sglang.srt.mem_cache import hicache_auto_size

        params = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(size=100, size_full=64)
        )
        self.assertEqual(hicache_auto_size._carry_bytes(params), 64 * self.PER_TOKEN)
        with mock.patch.object(hicache_carry, "_capturers", return_value=[]):
            self.assertEqual(hicache_auto_size._carry_bytes(params), 0)


class TestOutputRank(CustomTestCase):
    def test_a_rank_without_a_host_cache_carries_nothing(self):
        """Only the output rank keeps routing rows; the others have no host cache."""
        with _global_capturers(SimpleNamespace(host_cache=None)):
            self.assertEqual(hicache_carry._capturers(), [])


class TestIdleEmbeddingBatch(CustomTestCase):
    def test_an_idle_embedding_result_is_streamed(self):
        from sglang.srt.managers.scheduler_components import batch_result_processor
        from sglang.srt.managers.utils import EmbeddingBatchResult

        processor = SimpleNamespace(output_streamer=mock.MagicMock())

        batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_idle(
            processor,
            SimpleNamespace(reqs=[], return_logprob=False),
            EmbeddingBatchResult(embeddings=torch.empty(0)),
        )

        processor.output_streamer._stream_output_generation.assert_called_once_with(
            [], False, is_idle_batch=True
        )


def _finished_req(prompt, output, committed, finished=True):
    kv = SimpleNamespace(
        holds_kv=True,
        is_kv_released=False,
        kv_committed_len=committed,
        kv_allocated_len=committed,
        cache_protected_len=0,
        mark_kv_released=lambda: None,
    )
    return SimpleNamespace(
        kv=kv,
        origin_input_ids=[1] * prompt,
        output_ids_through_stop=[2] * output,
        skip_radix_cache_insert=False,
        lock=None,
        finished=lambda: finished,
        owned_kv_len=lambda: min(committed, prompt + output),
        refresh_fill_ids=lambda: None,
    )


def _tree(hicache=True):
    tree = mock.MagicMock()
    tree.claim_kv_row.return_value = False
    tree.supports_mamba.return_value = False
    tree.cache_controller = object() if hicache else None
    return tree


class TestFinishedCheckpoint(CustomTestCase):
    """Under overlap scheduling a finished request's stop token is forwarded once more
    and its KV slot is committed at allocation, before that forward writes its routing.
    Checkpointing the slot would back up an unwritten row and mark it valid."""

    def setUp(self):
        self.enterContext(_global_capturers(_capturer()))

    def test_the_finish_checkpoint_stops_before_the_stop_token(self):
        from sglang.srt.mem_cache import common

        # The stop token's slot (position 127, the last of the second page) is committed.
        req, tree = _finished_req(100, 28, committed=128), _tree()
        with (
            mock.patch.object(common, "_release_overallocated_kv_indices"),
            mock.patch.object(common, "kv_storage_of"),
        ):
            common.release_kv_cache(req, tree, checkpoint=True)

        self.assertEqual(tree.checkpoint.call_args.kwargs["up_to"], 127)
        # The slot is still freed with the rest of the record.
        self.assertEqual(tree.free_kv_row.call_args.args[1], [(0, 128)])

    def test_the_full_record_is_kept_when_nothing_is_in_flight(self):
        cases = {
            "no overshoot": (_finished_req(100, 28, committed=127), _tree(), 127),
            "unfinished": (_finished_req(100, 28, 128, finished=False), _tree(), 128),
            "no HiCache": (_finished_req(100, 28, 128), _tree(hicache=False), 128),
        }
        for name, (req, tree, owned) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    hicache_carry.finished_checkpoint_len(req, tree, owned), owned
                )

    def test_every_rank_checkpoints_the_same_length(self):
        """Only the output rank keeps routing rows, but every rank must checkpoint
        the same length."""
        ranks = {
            "output rank": _capturer(),
            "other rank": SimpleNamespace(host_cache=None),
        }
        for name, capturer in ranks.items():
            with self.subTest(name), _global_capturers(capturer):
                self.assertEqual(
                    hicache_carry.finished_checkpoint_len(
                        _finished_req(100, 28, 128), _tree(), 128
                    ),
                    127,
                )

    def test_the_full_record_is_kept_without_capture(self):
        with _global_capturers(None):
            self.assertEqual(
                hicache_carry.finished_checkpoint_len(
                    _finished_req(100, 28, 128), _tree(), 128
                ),
                128,
            )


class TestStorageAttach(CustomTestCase):
    def test_a_runtime_storage_attach_is_refused_while_capturing(self):
        """Storage prefetch would insert host KV without its routing rows."""
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        cache = mock.MagicMock(
            host_memory_mode="cpu",
            enable_storage=False,
            is_write_back=False,
            write_through_threshold=2,
            _enable_metrics_flag=False,
        )
        with _global_capturers(SimpleNamespace(host_cache=None)):
            ok, message = StorageAttachment(cache).attach(
                "file", hicache_write_policy="write_through"
            )

        self.assertFalse(ok)
        self.assertIn("--enable-return-routed-experts", message)
        cache.cache_controller.attach_storage_backend.assert_not_called()
        self.assertEqual(cache.write_through_threshold, 2)


if __name__ == "__main__":
    unittest.main()
