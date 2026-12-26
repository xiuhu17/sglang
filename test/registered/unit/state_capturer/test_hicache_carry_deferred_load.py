"""HiCache carry with a load's row copies deferred until ``settle``.

Whatever reads a capturer host buffer or a store must get the bytes it gets when
a load copies its rows in place. Most tests here run the same operations with the
copies made in place and deferred, and compare what was read and what was kept.
"""

import ast
import collections
import contextlib
import gc
import hashlib
import inspect
import itertools
import logging
import os
import random
import runpy
import sys
import textwrap
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import test_hicache_carry as carry_tests
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import batch_result_processor
from sglang.srt.state_capturer import hicache_carry
from sglang.srt.state_capturer.base import BaseTopkCapturer, TopkCaptureOutput
from sglang.srt.state_capturer.routed_experts_forcing import RoutedExpertsForcing
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

DEVICE_ROWS, HOST_ROWS = carry_tests.DEVICE_ROWS, carry_tests.HOST_ROWS
_HICACHE_TREE = carry_tests._HICACHE_TREE
_capturer, _rows, _slots, _req = (
    carry_tests._capturer,
    carry_tests._rows,
    carry_tests._slots,
    carry_tests._req,
)
_SRT = Path(hicache_carry.__file__).resolve().parents[1]
_HEADROOM = "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes"


@contextlib.contextmanager
def _carry_state(defer):
    """The carry as in a new process, with its loads copied in place (False) or
    deferred (True), or as with one of the two values of the switch that are for
    checks only ("guard_only", "verify")."""
    with contextlib.ExitStack() as stack:
        for name, value in (
            ("_defer_load", bool(defer)),
            ("_guard_only", defer == "guard_only"),
            ("_verify", defer == "verify"),
            ("_counters", hicache_carry._Counters()),
            ("_scheduler_thread", None),
            ("_loads", 0),
            ("_row_loads", 0),
            ("_kept_loads", 0),
            ("_skipping_outputs", 0),
            ("_skipped_slots", 0),
            ("_output_ids", itertools.count(1)),
            ("_deferral_ids", itertools.count(1)),
            ("_tp_rank", lambda: 3),
        ):
            stack.enter_context(mock.patch.object(hicache_carry, name, value))
        hicache_carry.reset()
        try:
            yield
        finally:
            hicache_carry._queue.clear()
            hicache_carry._dropped.clear()
            hicache_carry.reset()


@contextlib.contextmanager
def _without_guard(guard):
    """``settle`` with its call at ``guard``, a (file, line), taken out."""
    settle = hicache_carry.settle

    def mutant(site):
        frame = sys._getframe(1)
        if (os.path.realpath(frame.f_code.co_filename), frame.f_lineno) != guard:
            settle(site)

    with mock.patch.object(hicache_carry, "settle", mutant):
        yield


@contextlib.contextmanager
def _without_the_check_at_the_end_of_a_stash():
    """``deferring_inflight`` with its check for queued copies taken out."""
    taken = []

    class TakeOut(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) != "_defer_load and _queue":
                return self.generic_visit(node)
            taken.append(node)

    source = textwrap.dedent(inspect.getsource(hicache_carry.deferring_inflight))
    tree = ast.fix_missing_locations(TakeOut().visit(ast.parse(source)))
    (check,) = taken
    assert isinstance(check.body[0], ast.Raise) and len(check.body) == 1
    scope = {}
    exec(compile(tree, hicache_carry.__file__, "exec"), vars(hicache_carry), scope)
    mutant = scope["deferring_inflight"]
    with mock.patch.object(hicache_carry, "deferring_inflight", mutant):
        yield


@contextlib.contextmanager
def _counting_a_load_when_its_copies_are_made():
    """``_row_loads`` counted when ``settle`` has made a deferred load's copies
    instead of when ``load`` queues them."""
    load, settle = hicache_carry.load, hicache_carry.settle

    def queued_loads():
        return sum(1 for item in hicache_carry._queue if item[4])

    def mutant_load(host_indices, device_indices):
        loads = hicache_carry._counters.loads
        load(host_indices, device_indices)
        hicache_carry._row_loads -= hicache_carry._counters.loads - loads

    def mutant_settle(site):
        queued = queued_loads()
        try:
            settle(site)
        finally:
            hicache_carry._row_loads += queued - queued_loads()

    with (
        mock.patch.object(hicache_carry, "load", mutant_load),
        mock.patch.object(hicache_carry, "settle", mutant_settle),
    ):
        yield


@contextlib.contextmanager
def _counter_lines():
    """The counter lines logged inside the block, each as a dict of its fields."""
    lines = []

    class Handler(logging.Handler):
        def emit(self, record):
            _, found, fields = record.getMessage().partition(
                "HiCache carry deferred loads: "
            )
            if found:
                lines.append(dict(field.split("=") for field in fields.split()))

    handler, logger = Handler(logging.INFO), hicache_carry.logger
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


def _digest(tensor):
    data = tensor.contiguous().numpy().tobytes()
    return f"{tuple(tensor.shape)}:{hashlib.sha256(data).hexdigest()[:16]}"


def _snapshot(capturers):
    """Everything the carry keeps, once the queued copies are made."""
    hicache_carry.settle("loop")
    state = {}
    for capturer in capturers:
        name = capturer.host_cache.name
        state[name, "buffer"] = _digest(capturer.host_cache.buffer)
        carry = getattr(capturer, "_hicache_carry", None)
        if carry is not None:
            state[name, "store"] = _digest(carry.store)
            state[name, "valid"] = _digest(carry.valid)
            state[name, "owner"] = _digest(carry.owner)
    stamps = hicache_carry._loaded_at
    state["loaded_at"] = None if stamps is None else _digest(stamps)
    state["loads"] = (
        hicache_carry._loads,
        hicache_carry._row_loads,
        hicache_carry._kept_loads,
    )
    state["outstanding"] = dict(hicache_carry._outstanding)
    state["waiting"] = {k: sorted(v) for k, v in hicache_carry._waiting.items()}
    state["waiters"] = {k: sorted(v) for k, v in hicache_carry._waiters.items()}
    state["deferred"] = {
        k: [(c.host_cache.name, d.tolist(), h.tolist()) for c, d, h in v]
        for k, v in hicache_carry._deferred.items()
    }
    state["reloads"] = {
        k: [(c.host_cache.name, d.tolist(), _digest(rows)) for c, d, rows in v]
        for k, v in hicache_carry._reloads.items()
    }
    return state


class _DeferredLoads:
    """Mixed into a test case: it runs with its loads deferred."""

    DEFER = True

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(_carry_state(defer=self.DEFER))
        super().setUp()


class _VerifiedLoads(_DeferredLoads):
    """Mixed into a test case: it runs with its loads copied in place and
    compared by ``settle``, which finds every row as the load left it."""

    DEFER = "verify"

    def setUp(self):
        super().setUp()
        self.addCleanup(lambda: self.assertEqual(hicache_carry._counters.diff_rows, 0))


class _DeferredLoadTestCase(carry_tests._CarryTestCase):
    def _run(self, scenario, defer, without=None):
        """What ``scenario`` returns, or how it raises, and what the carry keeps
        after it, on new capturers."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(_carry_state(defer))
            if without is not None:
                stack.enter_context(_without_guard(without))
            self.experts = _capturer("routed_experts")
            self.indexer = _capturer("indexer_topk")
            capturers = [self.experts, self.indexer]
            hicache_carry._capturers.return_value = capturers
            try:
                read = scenario()
            except (RuntimeError, ValueError) as error:
                read = ("raised", type(error).__name__, str(error))
            kept = _snapshot(capturers)
            if defer == "verify":
                # Every settle found the rows as the loads left them.
                self.assertEqual(hicache_carry._counters.diff_rows, 0)
            return read, kept

    def _same(self, scenario):
        """Run ``scenario`` with its loads copied in place, then deferred, and
        then as with each value of the switch that is for checks only: it reads
        the same and the carry keeps the same."""
        in_place = self._run(scenario, defer=False)
        for defer in (True, "guard_only", "verify"):
            self.assertEqual(in_place, self._run(scenario, defer=defer), defer)
        return in_place

    def _carried(self, device=(100, 116), host=(600, 616), seed=1):
        """Rows backed up to ``host``, ready to load."""
        device, host = _slots(device), _slots(host)
        rows = _rows(device.numel(), seed)
        self._write(device, rows)
        hicache_carry.backup(device, host, HOST_ROWS)
        return host, rows

    def _stash(self, slots):
        req, pool = _req(slots)
        return hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool)

    # What reads and writes the host buffers outside the carry, by the engine's
    # own methods on stand-ins for their objects.

    def _get_topk(self, slots):
        """The rows returned for a finished request."""
        capturer = SimpleNamespace(
            has_host_cache=True, host_cache=self.experts.host_cache
        )
        pool = SimpleNamespace(req_to_token=slots.reshape(1, -1))
        return BaseTopkCapturer.get_topk(capturer, 0, slots.numel() + 1, pool)

    def _capture_at_forward_end(self, slots, rows):
        """A capture written when its forward ends, as without overlap."""
        batch = SimpleNamespace(out_cache_loc_virtual=None, out_cache_loc=slots)
        for capturer in (self.experts, self.indexer):
            capturer = SimpleNamespace(
                device_cache=object(),
                _get_local_slice=lambda *args: rows,
                _canonicalize_rows=lambda rows: rows,
                host_cache=capturer.host_cache,
            )
            BaseTopkCapturer.on_forward_end(capturer, batch, False, None)

    def _snapshot_on_retract(self, slots):
        """The rows forcing holds for a retracted request, as a digest."""
        seen = []
        forcing = SimpleNamespace(
            layout=SimpleNamespace(narrow=lambda rows: seen.append(rows) or rows),
            _host_table=self.experts.host_cache.buffer,
            store=SimpleNamespace(keep=lambda rows: rows),
        )
        held = SimpleNamespace(end=0, extended=lambda segment: None)
        req = SimpleNamespace(
            routed_experts_forcing_state=SimpleNamespace(
                held=held, retract_snapshots=0
            ),
            kv=SimpleNamespace(
                holds_kv=True, kv_committed_len=slots.numel(), req_pool_idx=0
            ),
            output_ids=[0],
            origin_input_ids=[0] * slots.numel(),
        )
        RoutedExpertsForcing.snapshot_on_retract(
            forcing, req, req_to_token=slots.reshape(1, -1)
        )
        (rows,) = seen
        return hashlib.sha256(rows.tobytes()).hexdigest()[:16]


def _existing_tests(mixin, suffix):
    for name, case in vars(carry_tests).items():
        if (
            name.startswith("Test")
            and isinstance(case, type)
            and issubclass(case, unittest.TestCase)
        ):
            name += suffix
            yield name, type(name, (mixin, case), {"__module__": __name__})


# Every test of test_hicache_carry again, with its loads deferred, and once more
# with them copied in place and compared.
globals().update(_existing_tests(_DeferredLoads, "WithDeferredLoads"))
globals().update(_existing_tests(_VerifiedLoads, "WithVerifiedLoads"))


class TestRandomSchedulesWithReaders(_DeferredLoadTestCase):
    """Random schedules with reads and writes of the rows mixed in, and stashes
    with backups, loads and ends of outputs inside them, run with the loads
    copied in place and deferred. Nothing settles between the events, so that
    copies stay queued until an event's own guard makes them."""

    PARTS, STEPS = 4, 150
    POKES = (
        "read",
        "retract",
        "write",
        "look",
        "release",
        "drop",
        "grow",
        "flush",
        "stash",
    )
    WEIGHTS = (4, 3, 3, 3, 2, 2, 1, 1, 4)
    # What runs inside a stash, in any number and order.
    INSIDE = ("backup", "load", "land", "drop")
    INSIDE_WEIGHTS = (3, 2, 3, 1)

    def _trace(self, seed):
        """What every reader got, every row copy in order, and what the carry
        kept at the end of each part of the run."""
        trace, rng = [], random.Random(1000 + seed)
        copy_rows, load = hicache_carry._copy_rows, hicache_carry.load
        enqueue = hicache_carry._enqueue
        loaded = []
        self.enqueued = 0

        def recorded_copy(source, source_indices, target, target_indices):
            names = {
                id(capturer.host_cache.buffer): capturer.host_cache.name
                for capturer in (self.experts, self.indexer)
            }
            name = names.get(id(target))
            if hicache_carry._defer_load:
                if name is None:
                    # A store is only written with no copy queued,
                    self.assertFalse(hicache_carry._queue)
                elif not hicache_carry._verify:
                    # and a load's rows are only copied by a settle.
                    self.assertTrue(hicache_carry._settling)
            trace.append(
                (
                    "copy",
                    name or "store of " + names[id(source)],
                    _digest(source_indices),
                    _digest(target_indices),
                    _digest(source[source_indices]),
                )
            )
            copy_rows(source, source_indices, target, target_indices)

        def recorded_load(host_indices, device_indices):
            loaded.append(device_indices)
            load(host_indices, device_indices)

        def recorded_enqueue(plans):
            # One capturer's slot is a row.
            self.enqueued += sum(device.numel() for _, _, device, _ in plans)
            enqueue(plans)

        def slots():
            """Mostly the slots loaded last: their copy can still be queued."""
            if loaded and rng.random() < 0.6:
                return loaded[-1]
            picked = rng.sample(range(DEVICE_ROWS), rng.randint(1, 12))
            return torch.tensor(picked, dtype=torch.int64)

        def stash(schedule):
            """A stash of a chunk with backups of its slots, loads and ends of
            outputs inside it, then a load of the host rows it backed up to."""
            if not schedule.chunks:
                return
            chunk = rng.choice(schedule.chunks)
            count = chunk.slots.numel()
            host = schedule._take(schedule.free_host, count)
            if host is None:
                return
            inside = rng.choices(self.INSIDE, self.INSIDE_WEIGHTS, k=rng.randint(1, 6))
            deferred, ran = set(hicache_carry._deferred), []
            req, pool = _req(chunk.slots)
            with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
                for kind in inside:
                    ready = [group for group in schedule.groups if not group.waits]
                    if kind == "backup":
                        hicache_carry.backup(chunk.slots, host, HOST_ROWS)
                    elif kind == "load" and ready:
                        # Into the slots of the stash, or into free ones.
                        group = rng.choice(ready)
                        size = group.host.numel()
                        into = chunk.slots[:size]
                        if size > count or rng.random() < 0.4:
                            into = schedule._take(schedule.free_device, size)
                            if into is None:
                                continue
                            schedule.free_device.extend(into.tolist())
                        hicache_carry.load(group.host, into)
                    elif kind in ("land", "drop") and schedule.inflight:
                        if kind == "drop":
                            schedule.inflight[0].outputs = []
                        schedule._land()
                    else:
                        continue
                    ran.append(kind)
                backups = set(hicache_carry._deferred) - deferred
            # How the stash ended: with no backup deferred, or with its backup
            # waiting for outputs, never to be copied, or copied.
            end = "none"
            for backup in backups:
                waits = hicache_carry._waiting.get(backup)
                end = "copied" if waits is None else "waits" if waits else "never"
            # A load of its host rows, refused unless they were copied.
            outcome = "no slots"
            into = schedule._take(schedule.free_device, count)
            if into is not None:
                schedule.free_device.extend(into.tolist())
                try:
                    hicache_carry.load(host, into)
                    outcome = "loaded"
                except RuntimeError as error:
                    outcome = str(error)
            schedule.free_host.extend(host.tolist())
            trace.append(("stash", tuple(ran), end, outcome))
            self.stashes[end, outcome == "loaded"] += 1
            if backups:
                self.inside.update(ran)

        def poke(schedule):
            kind = rng.choices(self.POKES, self.WEIGHTS)[0]
            if kind == "read":
                trace.append((kind, _digest(self._get_topk(slots()))))
            elif kind == "retract":
                trace.append((kind, self._snapshot_on_retract(slots())))
            elif kind == "write":
                written = slots()
                rows = _rows(written.numel(), rng.randrange(1 << 30))
                self._capture_at_forward_end(written, rows)
            elif kind == "look":
                trace.append((kind, _snapshot([self.experts, self.indexer])))
            elif kind in ("release", "drop") and schedule.inflight:
                # The oldest forward ends without finalize(): released, as an
                # idle batch is, or dropped and collected.
                forward = schedule.inflight[0]
                if kind == "release":
                    for output in forward.outputs:
                        output.release()
                forward.outputs = []
                schedule._land()
                trace.append((kind, hicache_carry.logger.warning.call_count))
            elif kind == "grow":
                self.host_rows += 64
                with mock.patch(_HEADROOM, return_value=1 << 40):
                    hicache_carry.allocate(self.host_rows)
            elif kind == "flush":
                hicache_carry.on_flush_cache()
                for group in schedule.groups:
                    schedule.host_ready[group.host] = False
                    schedule.free_host.extend(group.host.tolist())
                schedule.groups.clear()
            elif kind == "stash":
                stash(schedule)

        with (
            mock.patch.object(hicache_carry, "_copy_rows", recorded_copy),
            mock.patch.object(hicache_carry, "load", recorded_load),
            mock.patch.object(hicache_carry, "_enqueue", recorded_enqueue),
        ):
            for part in range(self.PARTS):
                self.experts = _capturer("routed_experts")
                self.indexer = _capturer("indexer_topk")
                capturers = [self.experts, self.indexer]
                hicache_carry._capturers.return_value = capturers
                self.host_rows = HOST_ROWS
                del loaded[:]
                schedule = carry_tests._Schedule(self, 10 * seed + part)
                for _ in range(self.STEPS):
                    try:
                        trace.append(schedule.step())
                        if rng.random() < 0.3:
                            poke(schedule)
                    except (RuntimeError, ValueError) as error:
                        trace.append((type(error).__name__, str(error)))
                    self.queued = max(self.queued, len(hicache_carry._queue))
                if part % 2:
                    # reset() makes the copies still queued instead of dropping
                    # them: the buffers are read here without a settle.
                    hicache_carry.reset()
                    buffers = [_digest(c.host_cache.buffer) for c in capturers]
                    trace.append(("reset", buffers, len(hicache_carry._queue)))
                else:
                    schedule.finish()
                    trace.append(("end", _snapshot(capturers)))
                    hicache_carry.reset()
        return trace

    def test_every_reader_and_every_copy_gets_the_bytes_it_gets_in_place(self):
        self.queued = 0
        self.stashes, self.inside = collections.Counter(), collections.Counter()
        sites = collections.Counter()
        compared = skipped = 0
        for seed in range(6):
            traces = []
            for defer in (False, True, "verify"):
                with (
                    _carry_state(defer),
                    mock.patch.object(hicache_carry.logger, "warning"),
                ):
                    traces.append(self._trace(seed))
                    counters = hicache_carry._counters
                    if defer == "verify":
                        # Every settle found the rows as the loads left them.
                        self.assertEqual(counters.diff_rows, 0, seed)
                        # Every row queued was compared, or left to a later
                        # copy into its slot.
                        self.assertEqual(
                            counters.cmp_rows + counters.skip_rows, self.enqueued, seed
                        )
                        compared += counters.cmp_rows
                        skipped += counters.skip_rows
                    else:
                        for site, stats in counters.sites.items():
                            sites[site] += stats[1]
            # A deferred load's copies are made at the next settle, and an
            # output dropped is released there, so those copies move past the
            # events that settle nothing, the load itself among them. The copies
            # are compared in their own order, and so is everything else.
            for copies in (True, False):
                in_place, *others = (
                    [entry for entry in trace if (entry[0] == "copy") == copies]
                    for trace in traces
                )
                for defer, other in zip((True, "verify"), others):
                    for index, (expected, got) in enumerate(zip(in_place, other)):
                        self.assertEqual(expected, got, (seed, defer, copies, index))
                    self.assertEqual(len(in_place), len(other), (seed, defer, copies))
        # Loads piled up unread, and every kind of guard found copies to make.
        self.assertGreaterEqual(self.queued, 6)
        for site in hicache_carry._SITES:
            self.assertGreater(sites[site], 0, site)
        # Rows were compared, but not those of a slot that was loaded again
        # before the settle: it holds the rows of its last load.
        self.assertGreater(compared, 0)
        self.assertGreater(skipped, 0)
        # Stashes ended in every way, with every kind of event inside them: a
        # load of their host rows is refused when their backup waits or is
        # never to be copied, and loads them when it was copied.
        for end, loaded in (("waits", False), ("never", False), ("copied", True)):
            self.assertGreater(self.stashes[end, loaded], 0, (end, loaded))
        for kind in self.INSIDE:
            self.assertGreater(self.inside[kind], 0, kind)


# Every call of settle() in the engine: (file, function, site, the scenario of
# TestGuards that reads something else without it). The two calls of the event
# loop guard no read: they only make the copies while the GPU runs the forward,
# so nothing reads otherwise without them.
_GUARDS = [
    ("managers/scheduler.py", "Scheduler.event_loop_overlap", "loop", None),
    ("state_capturer/base.py", "TopkCaptureOutput.finalize", "finalize", "_finalize"),
    ("state_capturer/base.py", "BaseTopkCapturer.get_topk", "get_topk", "_read"),
    (
        "state_capturer/base.py",
        "BaseTopkCapturer.on_forward_end",
        "on_forward_end",
        "_write_at_forward_end",
    ),
    ("state_capturer/hicache_carry.py", "_Carry.grow", "grow", "_grow"),
    ("state_capturer/hicache_carry.py", "backup", "backup", "_backup"),
    ("state_capturer/hicache_carry.py", "load", "dropped", "_drop_between_loads"),
    ("state_capturer/hicache_carry.py", "settle_in_loop", "loop", None),
    (
        "state_capturer/hicache_carry.py",
        "release_output",
        "release_output",
        "_release",
    ),
    (
        "state_capturer/hicache_carry.py",
        "deferring_inflight",
        "dropped",
        "_drop_before_a_stash",
    ),
    (
        "state_capturer/hicache_carry.py",
        "deferring_inflight",
        "dropped",
        "_drop_inside_a_stash",
    ),
    ("state_capturer/hicache_carry.py", "on_flush_cache", "on_flush_cache", "_flush"),
    ("state_capturer/hicache_carry.py", "reset", "reset", "_reset"),
    (
        "state_capturer/routed_experts_forcing.py",
        "RoutedExpertsForcing.snapshot_on_retract",
        "snapshot_on_retract",
        "_retract",
    ),
]

# Every place the engine names a capturer host buffer or a store: (file,
# function) -> how often it names which attribute. A place that is not listed
# may read or write rows that a queued copy has still to write.
_ROW_ACCESSES = {
    # These read or write rows after a settle: their own, or
    ("state_capturer/base.py", "TopkCaptureOutput.finalize"): "buffer host_cache",
    ("state_capturer/base.py", "BaseTopkCapturer.get_topk"): "buffer host_cache",
    (
        "state_capturer/base.py",
        "BaseTopkCapturer.on_forward_end",
    ): "buffer host_cache host_cache",
    (
        "state_capturer/routed_experts_forcing.py",
        "RoutedExpertsForcing.snapshot_on_retract",
    ): "_host_table",
    (
        "state_capturer/hicache_carry.py",
        "backup",
    ): "buffer buffer host_cache host_cache store",
    ("state_capturer/hicache_carry.py", "_Carry.grow"): "store " * 6,
    # the one of release_output() or of the backup of the stash that ends,
    (
        "state_capturer/hicache_carry.py",
        "_resolve",
    ): "_hicache_carry buffer buffer host_cache host_cache store",
    # or are the copy itself, in place or queued, or the comparison in its place,
    (
        "state_capturer/hicache_carry.py",
        "load",
    ): "buffer buffer host_cache host_cache store store",
    ("state_capturer/hicache_carry.py", "settle"): "buffer host_cache store",
    ("state_capturer/hicache_carry.py", "_compare_rows"): "buffer host_cache store",
    # or read a store, which no queued copy writes.
    (
        "state_capturer/hicache_carry.py",
        "_protect_loaded",
    ): "buffer host_cache store",
    # These allocate, free, size, name or hand on a host buffer or a store.
    ("managers/scheduler_pp_mixin.py", "_pp_routed_experts_source"): "host_cache",
    ("state_capturer/base.py", "BaseHostCache.__init__"): "buffer buffer",
    ("state_capturer/base.py", "BaseHostCache._log_allocation"): "buffer",
    ("state_capturer/base.py", "BaseHostCache.destroy"): "buffer buffer buffer",
    ("state_capturer/base.py", "BaseHostCache.get_buffer_size_bytes"): "buffer",
    ("state_capturer/base.py", "BaseTopkCapturer.__init__"): "host_cache",
    ("state_capturer/base.py", "BaseTopkCapturer.destroy"): "host_cache",
    ("state_capturer/base.py", "BaseTopkCapturer.has_host_cache"): "host_cache",
    ("state_capturer/base.py", "TopkCaptureOutput.__post_init__"): "host_cache",
    ("state_capturer/hicache_carry.py", "_Carry.__init__"): "buffer host_cache store",
    (
        "state_capturer/hicache_carry.py",
        "_capturers",
    ): "buffer host_cache host_cache host_cache",
    ("state_capturer/hicache_carry.py", "_carry"): "_hicache_carry",
    ("state_capturer/hicache_carry.py", "_never_backed_up"): "host_cache",
    ("state_capturer/hicache_carry.py", "_row_bytes"): "buffer host_cache",
    ("state_capturer/hicache_carry.py", "allocate"): "host_cache",
    (
        "state_capturer/routed_experts.py",
        "returned_routed_experts_output",
    ): "host_cache",
    (
        "state_capturer/routed_experts_forcing.py",
        "RoutedExpertsForcing.__init__",
    ): "_host_table",
    (
        "state_capturer/routed_experts_forcing.py",
        "RoutedExpertsForcing.create",
    ): "buffer host_cache",
    # These name the buffer of a device cache.
    ("state_capturer/base.py", "BaseDeviceCache.__init__"): "buffer",
    ("state_capturer/base.py", "BaseDeviceCache._log_allocation"): "buffer",
    ("state_capturer/base.py", "BaseDeviceCache.capture"): "buffer",
    ("state_capturer/base.py", "BaseDeviceCache.get_buffer_size_bytes"): "buffer",
    ("state_capturer/base.py", "BaseTopkCapturer._get_local_slice"): "buffer",
    (
        "state_capturer/routed_experts.py",
        "RoutedExpertsCapturer._get_local_slice",
    ): "buffer",
    ("state_capturer/routed_experts.py", "RoutedExpertsCapturer.capture"): "buffer",
}


class _Scan(ast.NodeVisitor):
    """The calls and the attributes of a module, each with the function it is in."""

    def __init__(self, source):
        self.scope, self.calls, self.attributes = [], [], []
        self.visit(ast.parse(source))

    def _scoped(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = _scoped

    def visit_Call(self, node):
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        self.calls.append((".".join(self.scope), name, node))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        self.attributes.append((".".join(self.scope), node.attr))
        self.generic_visit(node)


def _engine_sources(*words, folder="state_capturer/"):
    """(file, source) of the engine modules in ``folder`` or with one of ``words``."""
    for path in sorted(_SRT.rglob("*.py")):
        file, source = path.relative_to(_SRT).as_posix(), path.read_text()
        if file.startswith(folder) or any(word in source for word in words):
            yield file, source


def _guards():
    """Every call of settle() in the engine: (file, function, site, line)."""
    found = []
    for file, source in _engine_sources("settle"):
        for function, name, call in _Scan(source).calls:
            if name == "settle":
                found.append((file, function, call.args[0].value, call.lineno))
            elif name == "settle_in_loop":
                found.append((file, function, "loop", call.lineno))
    return found


class TestGuards(_DeferredLoadTestCase):
    """Each guard of the list has a scenario that reads the same with its loads
    in place and deferred, and something else once the guard is taken out."""

    def test_every_guard_is_listed(self):
        self.assertEqual([guard[:3] for guard in _guards()], [g[:3] for g in _GUARDS])
        self.assertEqual({g[2] for g in _GUARDS}, set(hicache_carry._SITES))

    def test_every_guard_is_needed(self):
        for (file, function, site, line), guard in zip(_guards(), _GUARDS):
            if guard[3] is None:
                continue
            with self.subTest(function=function, site=site, line=line):
                scenario = getattr(self, guard[3])
                in_place = self._same(scenario)
                without = (str(_SRT / file), line)
                self.assertNotEqual(
                    in_place, self._run(scenario, defer=True, without=without)
                )

    def test_the_loop_settles_right_after_it_launches_the_forward(self):
        tree = ast.parse((_SRT / "managers/scheduler.py").read_text())
        (loop,) = (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "event_loop_overlap"
        )
        (body,) = (node.body for node in loop.body if isinstance(node, ast.While))
        calls = [
            {getattr(node, "attr", None) for node in ast.walk(statement)}
            for statement in body
        ]
        (at,) = (i for i, names in enumerate(calls) if "settle_in_loop" in names)
        self.assertEqual(
            ast.unparse(body[at]), "hicache_carry.settle_in_loop(bool(batch))"
        )
        self.assertIn("run_batch", calls[at - 1])
        self.assertIsInstance(body[at - 1], ast.If)

    def test_the_loop_makes_the_queued_copies(self):
        def scenario():
            _, slots = self._load()
            hicache_carry.settle_in_loop(True)
            # Read as they are: nothing is left to settle.
            rows = _digest(self.experts.host_cache.buffer[slots])
            loop = hicache_carry._counters.sites["loop"]
            return rows, len(hicache_carry._queue), loop[1:3]

        (rows, queued, loop), kept = self._run(scenario, defer=True)
        self.assertEqual((queued, loop), (0, [1, 16]))
        in_place, kept_in_place = self._run(scenario, defer=False)
        self.assertEqual((rows, kept), (in_place[0], kept_in_place))

    def test_every_access_to_the_rows_is_listed(self):
        found = collections.defaultdict(list)
        for file, source in _engine_sources(
            "host_cache", "_host_table", "_hicache_carry"
        ):
            names = {"host_cache", "_host_table", "_hicache_carry"}
            if file.startswith("state_capturer/"):
                names.add("buffer")
            if file == "state_capturer/hicache_carry.py":
                names.add("store")
            for function, attribute in _Scan(source).attributes:
                if attribute in names:
                    found[file, function].append(attribute)
        self.assertEqual(
            {where: sorted(names) for where, names in found.items()},
            {where: sorted(names.split()) for where, names in _ROW_ACCESSES.items()},
        )

    # The scenarios. Each loads carried rows into slots 200-215 and leaves the
    # copy queued for the guard it is about.

    def _load(self, slots=(200, 216)):
        host, _ = self._carried()
        slots = _slots(slots)
        hicache_carry.load(host, slots)
        return host, slots

    def _read(self):
        _, slots = self._load()
        return _digest(self._get_topk(slots))

    def _retract(self):
        _, slots = self._load()
        return self._snapshot_on_retract(slots)

    def _write_at_forward_end(self):
        _, slots = self._load()
        self._capture_at_forward_end(slots, _rows(16, seed=3))

    def _finalize(self):
        """The loaded slots are freed and written by a later forward."""
        _, slots = self._load()
        for output in self._output(slots, _rows(16, seed=3)):
            output.finalize()

    def _backup(self):
        _, slots = self._load()
        hicache_carry.backup(slots, _slots((700, 716)), HOST_ROWS)

    def _release(self):
        """A deferred backup copies the slots when the outputs it waits for are
        released; a load into them is queued by then."""
        host, _ = self._carried()
        slots = _slots((0, 16))
        self._write(slots, _rows(16, seed=2))
        outputs = self._output(slots, _rows(16, seed=3))
        with self._stash(slots):
            hicache_carry.backup(slots, _slots((500, 516)), HOST_ROWS)
        hicache_carry.load(host, slots)
        for output in outputs:
            output.release()

    def _flush(self):
        """A flush reads no rows; the guard keeps a copy from outliving it."""
        self._load()
        hicache_carry.on_flush_cache()
        return len(hicache_carry._queue)

    def _grow(self):
        """As for a flush: the copy is not left to find another store."""
        self._load()
        with mock.patch(_HEADROOM, return_value=1 << 40):
            hicache_carry.allocate(2 * HOST_ROWS)
        return len(hicache_carry._queue)

    def _reset(self):
        _, slots = self._load()
        hicache_carry.reset()
        # Read as they are: nothing is left to settle.
        return _digest(self.experts.host_cache.buffer[slots])

    def _dropped_output(self):
        return TopkCaptureOutput(
            out_cache_loc=_slots((300, 316)),
            topk=_rows(16, seed=4),
            host_cache=self.experts.host_cache,
        )

    def _drop_between_loads(self):
        """The only output in flight is dropped between two loads: the second
        one is not a load made while a capture is in flight, and stamps nothing."""
        output = self._dropped_output()
        host, _ = self._load()
        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del output
            gc.collect()
        hicache_carry.load(host, _slots((216, 232)))

    def _drop_before_a_stash(self):
        """The only output in flight is dropped before a stash: its backup is
        not deferred, and its rows load at once."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        self._write(slots, _rows(16, seed=2))
        output = self._dropped_output()
        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del output
            gc.collect()
        with self._stash(slots):
            hicache_carry.backup(slots, host, HOST_ROWS)
            hicache_carry.load(host, _slots((200, 216)))

    def _drop_inside_a_stash(self):
        """The only output in flight is dropped inside a stash, after its backup:
        the stash copies at its end, with nothing left to wait for."""
        slots, host = _slots((0, 16)), _slots((500, 516))
        self._write(slots, _rows(16, seed=2))
        output = self._dropped_output()
        with self._stash(slots):
            hicache_carry.backup(slots, host, HOST_ROWS)
            with self.assertLogs(hicache_carry.logger, "WARNING"):
                del output
                gc.collect()
        # Read as they are, through no call of the carry.
        return (
            bool(self.experts._hicache_carry.valid[host].all()),
            len(hicache_carry._waiting),
            len(hicache_carry._deferred),
        )


class TestStashes(_DeferredLoadTestCase):
    """Loads and ends of outputs inside a stash, in place and deferred.

    A stash that finds no output left in flight at its end copies its backup
    there, unless a load ran inside it: then its backup is never copied and a
    load of its rows raises. That is what the carry does today with the loads
    in place, and these tests hold the deferred loads to it; they do not say
    which rows those operations should carry.
    """

    def _prepare(self):
        """A request's slots with two outputs in flight that write its final
        rows, and other rows carried, ready to load."""
        self.loaded_host, self.loaded = self._carried()
        self.slots, self.host = _slots((0, 16)), _slots((500, 516))
        self.final = _rows(16, seed=2)
        self._write(self.slots, _rows(16, seed=3))
        self.outputs = self._output(self.slots, self.final)
        # What only a run with deferred loads has to show.
        self.seen = {}

    def _tables(self):
        """The outputs in flight, what waits for them (_waiting, _waiters,
        _deferred, _reloads), and whether the rows of the stash are valid;
        read through no call of the carry."""
        valid = torch.stack(
            [c._hicache_carry.valid[self.host] for c in (self.experts, self.indexer)]
        )
        return (
            len(hicache_carry._outstanding),
            len(hicache_carry._waiting),
            len(hicache_carry._waiters),
            len(hicache_carry._deferred),
            len(hicache_carry._reloads),
            "valid" if valid.all() else "mixed" if valid.any() else "invalid",
        )

    def _queued(self):
        return [
            (item[0].host_cache.name, item[2].tolist()) for item in hicache_carry._queue
        ]

    def _copies_of_a_load(self, slots):
        """What one load into ``slots`` queues: a copy per capturer."""
        return [
            (c.host_cache.name, slots.tolist()) for c in (self.experts, self.indexer)
        ]

    def _settles(self):
        return sum(stats[0] for stats in hicache_carry._counters.sites.values())

    def _load_the_rows_of_the_stash(self):
        """Into other slots: how that raises, or whether they are the final
        rows and whether they are the loaded rows."""
        slots = _slots((200, 216))
        self.seen["before_the_load"] = (
            self._queued(),
            hicache_carry._row_loads,
            len(hicache_carry._dropped),
        )
        try:
            hicache_carry.load(self.host, slots)
        except RuntimeError as error:
            self.seen["after_the_refused_load"] = (
                self._queued(),
                hicache_carry._row_loads,
            )
            # The next guard makes the copies the refused load left queued.
            hicache_carry.backup(_slots((400, 416)), _slots((700, 716)), HOST_ROWS)
            self.seen["after_a_guard"] = self._queued()
            return str(error)
        hicache_carry.settle("loop")
        buffers = [c.host_cache.buffer[slots] for c in (self.experts, self.indexer)]
        return tuple(
            all(torch.equal(got, rows) for got in buffers)
            for rows in (self.final, self.loaded)
        )

    def _outputs_end_inside_the_stash_with_a_load(self, load_first):
        """Its backup, then the end of its outputs and a load into its slots,
        in either order."""
        self._prepare()
        with self._stash(self.slots):
            hicache_carry.backup(self.slots, self.host, HOST_ROWS)
            if load_first:
                hicache_carry.load(self.loaded_host, self.slots)
            for output in self.outputs:
                output.finalize()
            if not load_first:
                hicache_carry.load(self.loaded_host, self.slots)
            settles = self._settles()
        self.seen["at_the_end"] = self._queued(), self._settles() - settles
        return self._tables(), self._load_the_rows_of_the_stash()

    def _outputs_end_inside_the_stash_after_a_load_before_it(self):
        """A load into other slots, then the stash: its backup and the end of
        its outputs."""
        self._prepare()
        hicache_carry.load(self.loaded_host, _slots((300, 316)))
        self.seen["at_the_start"] = self._queued()
        row_loads = hicache_carry._row_loads
        with self._stash(self.slots):
            hicache_carry.backup(self.slots, self.host, HOST_ROWS)
            inside = len(hicache_carry._deferred), hicache_carry._row_loads - row_loads
            for output in self.outputs:
                output.finalize()
        self.seen["at_the_end"] = self._queued()
        return inside, self._tables(), self._load_the_rows_of_the_stash()

    def _outputs_end_after_the_stash_with_a_load(self, dropped):
        """Its backup and a load into its slots, with its outputs in flight at
        its end; they are finalized after it, or dropped."""
        self._prepare()
        with self._stash(self.slots):
            hicache_carry.backup(self.slots, self.host, HOST_ROWS)
            hicache_carry.load(self.loaded_host, self.slots)
            settles = self._settles()
        self.seen["at_the_end"] = self._queued(), self._settles() - settles
        at_the_end, warned = self._tables(), 0
        if dropped:
            with self.assertLogs(hicache_carry.logger, "WARNING") as logs:
                self.outputs = None
                gc.collect()
            warned = sum(
                "was dropped without finalize()" in record.getMessage()
                for record in logs.records
            )
        else:
            for output in self.outputs:
                output.finalize()
        return at_the_end, warned, self._load_the_rows_of_the_stash(), self._tables()

    def _outputs_end_inside_the_stash_with_a_copy_queued(self):
        """Its backup and the end of its outputs, then a copy put in the queue
        with no load, as nothing but a test can."""
        self._prepare()
        row_loads, raised = hicache_carry._row_loads, None
        try:
            with self._stash(self.slots):
                hicache_carry.backup(self.slots, self.host, HOST_ROWS)
                for output in self.outputs:
                    output.finalize()
                hicache_carry._queue.append(
                    (
                        self.experts,
                        self.experts._hicache_carry,
                        _slots((200, 216)),
                        self.loaded_host,
                        16,
                    )
                )
        except RuntimeError as error:
            raised = str(error)
        return (
            raised,
            hicache_carry._row_loads - row_loads,
            self._tables(),
            self._queued(),
        )

    def test_a_load_inside_a_stash_whose_outputs_end_inside_it(self):
        """No output is left at its end and a load ran inside it: its backup
        is never copied, and a load of its rows raises."""
        for load_first in (False, True):
            with self.subTest(load_first=load_first):
                (tables, later), _ = self._same(
                    lambda: self._outputs_end_inside_the_stash_with_a_load(load_first)
                )
                self.assertEqual(tables, (0, 1, 0, 1, 0, "invalid"))
                self.assertIn("never backed up", later)
                # With deferred loads: the end of the stash settled nothing. A
                # finalize() after the load made its copies; with none after
                # it they are still queued.
                queued = [] if load_first else self._copies_of_a_load(self.slots)
                self.assertEqual(self.seen["at_the_end"], (queued, 0))
                # With no dropped output to release, the refused load settled
                # nothing either: it queued nothing and counted nothing.
                self.assertEqual(self.seen["before_the_load"], (queued, 1, 0))
                self.assertEqual(self.seen["after_the_refused_load"], (queued, 1))
                self.assertEqual(self.seen["after_a_guard"], [])

    def test_a_load_before_a_stash_whose_outputs_end_inside_it(self):
        """The load did not run inside the stash, though with deferred loads
        its copies are made there: the stash copies its backup at its end."""
        (inside, tables, later), _ = self._same(
            self._outputs_end_inside_the_stash_after_a_load_before_it
        )
        # Its backup is deferred, and no load counted inside it.
        self.assertEqual(inside, (1, 0))
        self.assertEqual(tables, (0, 0, 0, 0, 0, "valid"))
        self.assertEqual(later, (True, False))
        # With deferred loads: the stash starts with the copies of the one
        # load queued, and its backup makes them.
        self.assertEqual(
            self.seen["at_the_start"], self._copies_of_a_load(_slots((300, 316)))
        )
        self.assertEqual(self.seen["at_the_end"], [])

    def test_a_load_inside_a_stash_whose_outputs_end_after_it(self):
        """The deferred backup copies its slots once the outputs have written
        them, and the rows loaded into them are written again after it."""

        def scenario():
            return self._outputs_end_after_the_stash_with_a_load(dropped=False)

        (at_the_end, _, later, tables), _ = self._same(scenario)
        self.assertEqual(at_the_end, (2, 2, 2, 1, 1, "invalid"))
        self.assertEqual(later, (True, False))
        self.assertEqual(tables, (0, 0, 0, 0, 0, "valid"))
        # With deferred loads: the end of the stash settled nothing, and left
        # the copies of the load inside it queued.
        self.assertEqual(
            self.seen["at_the_end"], (self._copies_of_a_load(self.slots), 0)
        )
        # The guard of finalize() makes them before the outputs write the
        # slots. Made at release_output() instead, they would replace the rows
        # the first output wrote, and the backup would copy those for its
        # capturer: neither the final rows nor the loaded rows.
        (finalize,) = (
            (str(_SRT / file), line)
            for file, _, site, line in _guards()
            if site == "finalize"
        )
        (_, _, later, _), _ = self._run(scenario, defer=True, without=finalize)
        self.assertEqual(later, (False, False))

    def test_a_load_inside_a_stash_whose_outputs_are_dropped_after_it(self):
        """With no output to write them, the slots hold the loaded rows when
        the deferred backup copies them."""
        (at_the_end, warned, later, tables), _ = self._same(
            lambda: self._outputs_end_after_the_stash_with_a_load(dropped=True)
        )
        self.assertEqual(at_the_end, (2, 2, 2, 1, 1, "invalid"))
        self.assertEqual(warned, 2)
        self.assertEqual(later, (False, True))
        self.assertEqual(tables, (0, 0, 0, 0, 0, "valid"))

    def test_a_stash_does_not_copy_at_its_end_with_a_copy_queued(self):
        """A stash that copies its backup at its end raises instead with a copy
        still queued, which may have to write the rows the backup reads."""
        (raised, row_loads, tables, queued), _ = self._run(
            self._outputs_end_inside_the_stash_with_a_copy_queued, defer=True
        )
        self.assertIn("with 1 load row copies still queued", raised)
        self.assertEqual(row_loads, 0)
        # It raised before it copied, and made no queued copy.
        self.assertEqual(tables, (0, 0, 0, 1, 0, "invalid"))
        self.assertEqual(queued, [("routed_experts", list(range(200, 216)))])

        # Without the check, the stash copies its backup past the queued copy.
        with _without_the_check_at_the_end_of_a_stash():
            (raised, row_loads, tables, queued), _ = self._run(
                self._outputs_end_inside_the_stash_with_a_copy_queued, defer=True
            )
        self.assertIsNone(raised)
        self.assertEqual(row_loads, 0)
        self.assertEqual(tables, (0, 0, 0, 0, 0, "valid"))
        self.assertEqual(len(queued), 1)

    def test_a_load_is_counted_when_it_is_queued(self):
        """A stash tells a load inside it by the count of loads. Were a load
        counted when its copies are made, a stash would miss one inside it
        whose copies are made after it, and take one before it whose copies
        are made inside it for one of its own."""

        def inside():
            return self._outputs_end_inside_the_stash_with_a_load(load_first=False)

        def before():
            return self._outputs_end_inside_the_stash_after_a_load_before_it()

        with _counting_a_load_when_its_copies_are_made():
            # The load inside the stash is missed: the check at its end raises,
            read, _ = self._run(inside, defer=True)
            self.assertEqual(read[:2], ("raised", "RuntimeError"))
            self.assertIn("with 2 load row copies still queued", read[2])
            # and without the check its backup is copied and its rows load.
            with _without_the_check_at_the_end_of_a_stash():
                (tables, later), _ = self._run(inside, defer=True)
            self.assertEqual(tables, (0, 0, 0, 0, 0, "valid"))
            self.assertEqual(later, (True, False))
            # The load before the stash counts inside it: its backup is never
            # copied, and its rows are invalid.
            (counted, tables, later), _ = self._run(before, defer=True)
            self.assertEqual(counted, (1, 1))
            self.assertEqual(tables, (0, 1, 0, 1, 0, "invalid"))
            self.assertIn("never backed up", later)


class TestRefusedLoads(_DeferredLoadTestCase):
    def test_a_refused_load_raises_as_in_place_and_queues_nothing(self):
        def never_backed_up():
            hicache_carry.load(_slots((10, 20)), _slots((0, 10)))

        def one_capturer_not_backed_up():
            host, _ = self._carried()
            self.indexer._hicache_carry.valid[host[3]] = False
            hicache_carry.load(host, _slots((200, 216)))

        def repeated_device_slot():
            host, _ = self._carried()
            hicache_carry.load(host[:2], torch.tensor([7, 7]))

        def mismatched_slot_counts():
            host, _ = self._carried()
            hicache_carry.load(host, _slots((200, 215)))

        def not_integers():
            host, _ = self._carried()
            hicache_carry.load(host.float(), _slots((200, 216)))

        for scenario, error in (
            (never_backed_up, "RuntimeError"),
            (one_capturer_not_backed_up, "RuntimeError"),
            (repeated_device_slot, "ValueError"),
            (mismatched_slot_counts, "ValueError"),
            (not_integers, "ValueError"),
        ):
            with self.subTest(scenario=scenario.__name__):

                def refused():
                    try:
                        scenario()
                    finally:
                        refused.queued = len(hicache_carry._queue)
                        refused.row_loads = hicache_carry._row_loads

                (raised, kind, _), _ = self._same(refused)
                self.assertEqual((raised, kind), ("raised", error))
                self.assertEqual((refused.queued, refused.row_loads), (0, 0))


class TestQueuedCopies(_DeferredLoadTestCase):
    def test_a_queued_copy_keeps_the_slots_its_load_was_given(self):
        """The caller's index tensors can change once load() has returned."""

        def scenario():
            host, _ = self._carried()
            host, device = host.clone(), _slots((200, 216))
            hicache_carry.load(host, device)
            host.zero_()
            device.zero_()

        self._same(scenario)

    def test_a_load_whose_counter_line_fails_is_queued_and_protected(self):
        """The line is logged last: the load that raises there has stamped its
        slots for the captures in flight, as the load made in place has."""
        raised = []

        def scenario():
            host, rows = self._carried()
            slots = _slots((200, 216))
            outputs = self._output(slots, _rows(16, seed=2))
            try:
                hicache_carry.load(host, slots)
                raised.append(False)
            except OSError:
                raised.append(True)
            for output in outputs:
                output.finalize()
            self._assert_device(slots, rows)

        with mock.patch.object(hicache_carry, "_log_counters", side_effect=OSError):
            self._same(scenario)
        self.assertEqual(raised, [False, True, True, True])


class TestDroppedOutputs(_DeferredLoadTestCase):
    """An output D dropped without finalize() while copies are queued.

    The callback only records D, on whatever thread collects it; the scheduler
    thread releases it at its next settle, after the copies. With the loads in
    place, D is dropped at the same place of the same operations.
    """

    # What waits for D: nothing, a deferred backup, a load that kept a copy of
    # its rows, and such a load into the slots D was to write.
    STATES = ("nothing", "backup", "kept_load", "kept_load_into_its_slots")

    def _prepare(self, state):
        self.loaded_host, _ = self._carried()
        self.slots, self.host = _slots((0, 16)), _slots((500, 516))
        self.stashed, self.stashed_host = _slots((32, 48)), _slots((532, 548))
        self._write(self.slots, _rows(16, seed=2))
        self._write(self.stashed, _rows(16, seed=3))
        written = _slots((300, 316))
        if state == "kept_load_into_its_slots":
            written = self.slots
        self.dropped = [
            TopkCaptureOutput(
                out_cache_loc=written,
                topk=_rows(16, seed=4),
                host_cache=self.experts.host_cache,
            )
        ]
        self.dropped_id = self.dropped[0].carry_output_id
        if state != "nothing":
            with self._stash(self.slots):
                hicache_carry.backup(self.slots, self.host, HOST_ROWS)
        if state.startswith("kept_load"):
            hicache_carry.load(self.loaded_host, self.slots)

    def _drop(self, on_another_thread=False):
        """Drop D where it is collected at once: one warning, and with deferred
        loads nothing but D recorded."""

        def drop():
            self.dropped.clear()
            gc.collect()

        queued = len(hicache_carry._queue)
        with self.assertLogs(hicache_carry.logger, "WARNING") as logs:
            if on_another_thread:
                thread = threading.Thread(target=drop)
                thread.start()
                thread.join()
            else:
                drop()
        (record,) = logs.records
        self.assertIn("was dropped without finalize()", record.getMessage())
        self.assertEqual(record.thread != threading.get_ident(), on_another_thread)
        if hicache_carry._defer_load:
            self.assertEqual(len(hicache_carry._queue), queued)
            self.assertEqual(list(hicache_carry._dropped), [self.dropped_id])
            self.assertIn(self.dropped_id, hicache_carry._outstanding)

    def _assert_released(self):
        self.assertFalse(hicache_carry._dropped)
        self.assertNotIn(self.dropped_id, hicache_carry._outstanding)
        self.assertEqual(set(self.copy_threads), {threading.get_ident()})
        self.assertEqual(hicache_carry._counters.reentry, 0)
        self.assertEqual(hicache_carry._counters.foreign, 0)

    def _compare(self, state, after):
        """Run ``after`` once ``state`` is prepared, in place and deferred."""

        def scenario():
            self._prepare(state)
            self.copy_threads = []
            copy_rows = hicache_carry._copy_rows

            def recorded_copy(*args):
                self.copy_threads.append(threading.get_ident())
                copy_rows(*args)

            with mock.patch.object(hicache_carry, "_copy_rows", recorded_copy):
                after()

        in_place = self._run(scenario, defer=False)
        deferred = self._run(scenario, defer=True)
        # Nothing raised; that nothing is left queued or recorded, the scenario
        # has asserted.
        self.assertIsNone(in_place[0])
        # Also where D was to write the slots a load kept a copy for: D never
        # wrote the rows the deferred backup waited for, so neither run carries
        # them, and both carry the same instead.
        self.assertEqual(in_place, deferred)

    def test_dropped_on_the_scheduler_thread_in_the_middle_of_a_settle(self):
        """D is collected inside the first copy of a settle; in place, before
        the operation whose guard settles."""

        def scenario():
            hicache_carry.load(self.loaded_host, _slots((200, 216)))
            hicache_carry.load(self.loaded_host, _slots((216, 232)))
            copy_rows = hicache_carry._copy_rows
            if not hicache_carry._defer_load:
                self._drop()

            def dropping_copy(*args):
                if self.dropped:
                    self.assertTrue(hicache_carry._settling)
                    self._drop()
                copy_rows(*args)

            with (
                mock.patch.object(hicache_carry, "_copy_rows", dropping_copy),
                mock.patch.object(
                    hicache_carry, "release_output", wraps=hicache_carry.release_output
                ) as release_output,
            ):
                hicache_carry.backup(_slots((400, 416)), _slots((700, 716)), HOST_ROWS)
            # The callback released nothing itself and entered no settle.
            release_output.assert_not_called()
            self.assertEqual(hicache_carry._counters.sites["dropped"][0], 0)
            self.assertFalse(self.dropped)
            self.assertFalse(hicache_carry._queue)
            self._assert_released()

        for state in self.STATES:
            with self.subTest(state=state):
                self._compare(state, scenario)

    def _dropped_on_another_thread(self, case):
        def drop():
            self._drop(on_another_thread=hicache_carry._defer_load)

        hicache_carry.load(self.loaded_host, _slots((200, 216)))
        if case == "between_two_loads":
            drop()
            hicache_carry.load(self.loaded_host, _slots((216, 232)))
        elif case == "before_a_stash":
            drop()
            with self._stash(self.stashed):
                hicache_carry.backup(self.stashed, self.stashed_host, HOST_ROWS)
        elif case == "inside_a_stash":
            with self._stash(self.stashed):
                hicache_carry.backup(self.stashed, self.stashed_host, HOST_ROWS)
                drop()
            # The stash copied at its end, with D released by then. It copied
            # the rows its slots held then, and D wrote none: this is what the
            # carry does today, not a claim that these are the right rows.
            self._assert_settled_at_the_end_of_the_stash(copied=0)
            self.assertEqual(self._waiting_at_the_end_of_the_stash(), (0, 0, 0, 0))
            self.assertTrue(self._stashed_rows_valid().all())
            hicache_carry.load(self.stashed_host, _slots((232, 248)))
        elif case == "inside_a_stash_after_a_load_in_it":
            with self._stash(self.stashed):
                hicache_carry.backup(self.stashed, self.stashed_host, HOST_ROWS)
                hicache_carry.load(self.loaded_host, _slots((232, 248)))
                drop()
            # The load inside the stash keeps it from copying at its end, in
            # place as deferred: its rows stay invalid, and loading them raises.
            # This is what the carry does today, not a claim that it should.
            self._assert_settled_at_the_end_of_the_stash(copied=16)
            self.assertEqual(self._waiting_at_the_end_of_the_stash(), (0, 1, 0, 1))
            self.assertFalse(self._stashed_rows_valid().any())
            with self.assertRaisesRegex(RuntimeError, "never backed up"):
                hicache_carry.load(self.stashed_host, _slots((248, 264)))
        elif case == "before_a_load_of_the_rows_that_waited_for_it":
            drop()
            hicache_carry.load(self.host, _slots((232, 248)))
        self._assert_released()
        hicache_carry.settle("loop")
        self.assertFalse(hicache_carry._queue)

    def _waiting_at_the_end_of_the_stash(self):
        return (
            len(hicache_carry._outstanding),
            len(hicache_carry._waiting),
            len(hicache_carry._waiters),
            len(hicache_carry._deferred),
        )

    def _stashed_rows_valid(self):
        return torch.stack(
            [
                capturer._hicache_carry.valid[self.stashed_host]
                for capturer in (self.experts, self.indexer)
            ]
        )

    def _assert_settled_at_the_end_of_the_stash(self, copied):
        if hicache_carry._defer_load:
            counters = hicache_carry._counters
            self.assertFalse(hicache_carry._queue)
            self.assertFalse(hicache_carry._dropped)
            self.assertEqual(counters.dropped, 1)
            self.assertEqual(
                counters.sites["dropped"][:3], [1, int(copied > 0), copied]
            )

    def test_dropped_on_another_thread(self):
        """D is collected on another thread; the next entry of the scheduler
        thread releases it: a load, the start of a stash, the end of a stash,
        with a copy queued there or none, and a load of the very rows whose
        backup waited for D."""
        for case in (
            "between_two_loads",
            "before_a_stash",
            "inside_a_stash",
            "inside_a_stash_after_a_load_in_it",
            "before_a_load_of_the_rows_that_waited_for_it",
        ):
            for state in self.STATES:
                if case.startswith("before_a_load") and state == "nothing":
                    continue
                with self.subTest(case=case, state=state):
                    self._compare(state, lambda: self._dropped_on_another_thread(case))


class TestSchedulerThread(_DeferredLoads, _DeferredLoadTestCase):
    def test_the_scheduler_thread_is_the_one_of_the_first_guard_or_queued_load(self):
        host, _ = self._carried()
        for enter in (
            lambda: hicache_carry.settle("loop"),
            lambda: hicache_carry.release_output(1),
            lambda: hicache_carry.load(host, _slots((200, 216))),
            hicache_carry.on_flush_cache,
        ):
            hicache_carry._scheduler_thread = None
            enter()
            self.assertEqual(hicache_carry._scheduler_thread, threading.get_ident())

    def test_a_settle_on_another_thread_is_refused(self):
        host, rows = self._carried()
        hicache_carry.load(host, _slots((200, 216)))
        errors = []

        def settle():
            try:
                hicache_carry.settle("loop")
            except RuntimeError as error:
                errors.append(str(error))

        thread = threading.Thread(target=settle)
        thread.start()
        thread.join()

        (error,) = errors
        self.assertIn("off the scheduler thread", error)
        self.assertEqual(hicache_carry._counters.foreign, 1)
        self.assertEqual(len(hicache_carry._queue), 2)
        self._assert_device(_slots((200, 216)), rows)

    def test_a_settle_inside_a_settle_is_refused_and_leaves_the_copy_queued(self):
        host, rows = self._carried()
        hicache_carry.load(host, _slots((200, 216)))

        def settling_copy(*args):
            hicache_carry.settle("loop")

        with mock.patch.object(hicache_carry, "_copy_rows", settling_copy):
            with self.assertRaisesRegex(RuntimeError, "inside a settle"):
                hicache_carry.settle("loop")

        self.assertEqual(hicache_carry._counters.reentry, 1)
        self.assertFalse(hicache_carry._settling)
        self.assertEqual(len(hicache_carry._queue), 2)
        self._assert_device(_slots((200, 216)), rows)


class TestCounters(_DeferredLoads, _DeferredLoadTestCase):
    def setUp(self):
        super().setUp()
        self.host, _ = self._carried()

    def test_a_line_tells_what_was_queued_and_where_it_was_copied(self):
        with _counter_lines() as lines:
            hicache_carry.load(self.host[:4], _slots((200, 204)))
            hicache_carry.load(self.host[:8], _slots((204, 212)))
            hicache_carry.backup(_slots((400, 416)), _slots((700, 716)), HOST_ROWS)
            hicache_carry.load(self.host, _slots((216, 232)))
            self._get_topk(_slots((216, 232)))
            hicache_carry.load(self.host[:2], _slots((232, 234)))

        # A load counts once and its slots once, whatever the capturers; its
        # slots are copied once each of its copies is made.
        self.assertEqual([line["loads"] for line in lines], ["1", "2", "4"])
        self.assertEqual([line["rows"] for line in lines], ["4", "12", "30"])
        self.assertEqual([line["landed_rows"] for line in lines], ["0", "0", "28"])
        self.assertEqual([line["pending_rows"] for line in lines], ["4", "12", "2"])
        last = lines[-1]
        self.assertEqual(
            list(last),
            "tp_rank t idle loads rows items landed_rows pending_rows dropped "
            "reentry foreign".split()
            + [
                f"{site}_{field}"
                for site in hicache_carry._SITES
                for field in ("enter", "nonempty", "rows", "sec")
            ],
        )
        self.assertEqual(
            (last["tp_rank"], last["idle"], last["items"]), ("3", "0", "8")
        )
        self.assertRegex(last["t"], r"^\d+\.\d{3}$")
        self.assertEqual((last["backup_nonempty"], last["backup_rows"]), ("1", "12"))
        self.assertEqual((last["get_topk_enter"], last["get_topk_rows"]), ("1", "16"))
        self.assertEqual(
            (last["dropped"], last["reentry"], last["foreign"]), ("0",) * 3
        )
        self.assertGreater(float(last["backup_sec"]), 0)

    def test_the_first_line_tells_the_interpreter_and_the_threads(self):
        done = threading.Event()
        thread = threading.Thread(target=done.wait, name="a worker=1, idle")
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(done.set)
        with (
            mock.patch.object(hicache_carry.logger, "info", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            hicache_carry.load(self.host[:4], _slots((200, 204)))
        with _counter_lines() as lines:
            # The line that failed to log is not the first one.
            hicache_carry.load(self.host[:4], _slots((204, 208)))
            hicache_carry.load(self.host[:4], _slots((208, 212)))
            hicache_carry.load(self.host[:4], _slots((212, 216)))

        first, second = lines
        self.assertEqual((first["loads"], second["loads"]), ("2", "4"))
        self.assertEqual(list(first)[len(second) :], ["py", "threads", "thread_names"])
        self.assertEqual(list(first)[: len(second)], list(second))
        self.assertEqual(first["py"], "%d.%d" % sys.version_info[:2])
        names = first["thread_names"].split(",")
        self.assertEqual(int(first["threads"]), len(names))
        # A name is one field of the line and one item of the list.
        self.assertIn("a_worker_1__idle", names)
        self.assertIn(threading.current_thread().name, names)

    def test_a_load_that_queues_nothing_is_not_counted(self):
        with _counter_lines() as lines:
            with self.assertRaises(RuntimeError):
                hicache_carry.load(_slots((10, 20)), _slots((0, 10)))
            hicache_carry.load(self.host[:0], _slots((0, 0)))
            # A rank whose capturers keep no rows.
            hicache_carry._capturers.return_value = []
            hicache_carry.load(self.host, _slots((200, 216)))

        self.assertEqual(lines, [])
        self.assertEqual(hicache_carry._counters.loads, 0)
        self.assertFalse(hicache_carry._queue)

    def test_a_loads_slots_are_copied_once_every_copy_of_it_is_made(self):
        hicache_carry.load(self.host, _slots((200, 216)))
        copy_rows = hicache_carry._copy_rows
        copies = []

        def failing_copy(*args):
            copies.append(args)
            if len(copies) == 2:
                raise OSError
            copy_rows(*args)

        with mock.patch.object(hicache_carry, "_copy_rows", failing_copy):
            with self.assertRaises(OSError):
                hicache_carry.settle("loop")

        counters = hicache_carry._counters
        self.assertFalse(hicache_carry._settling)
        self.assertEqual((len(hicache_carry._queue), counters.landed_rows), (1, 0))
        hicache_carry.settle("loop")
        self.assertEqual((len(hicache_carry._queue), counters.landed_rows), (0, 16))
        self.assertEqual(counters.sites["loop"][1:3], [2, 16])

    def test_a_line_is_logged_at_powers_of_two_and_multiples_of_1024_loads(self):
        with _counter_lines() as lines:
            for index in range(3072):
                hicache_carry.load(self.host[:1], _slots((200, 201)))
                if index % 64 == 0:
                    hicache_carry.settle("loop")

        self.assertEqual(
            [int(line["loads"]) for line in lines],
            [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072],
        )
        for line in lines:
            self.assertEqual(line["idle"], "0")
            self.assertEqual(
                int(line["rows"]), int(line["landed_rows"]) + int(line["pending_rows"])
            )

    def test_an_idle_loop_logs_a_line_for_the_loads_since_its_last_one(self):
        now = [1000.0]
        clock = SimpleNamespace(
            time=lambda: now[0], perf_counter=hicache_carry.time.perf_counter
        )

        def loop(has_batch, load=False, after=0.0):
            if load:
                hicache_carry.load(self.host, _slots((200, 216)))
            now[0] += after
            with _counter_lines() as lines:
                hicache_carry.settle_in_loop(has_batch)
            self.assertFalse(hicache_carry._queue)
            return [(line["idle"], line["loads"]) for line in lines]

        with mock.patch.object(hicache_carry, "time", clock), _counter_lines() as all_:
            # Nothing was loaded yet; then the loop is not idle.
            self.assertEqual(loop(False), [])
            self.assertEqual(loop(True, load=True), [])
            # The first idle line, though the last load logged a line itself;
            # it is logged after the settle, with nothing left queued.
            self.assertEqual(loop(False, load=True), [("1", "2")])
            # Not within 10 seconds of the last idle line,
            self.assertEqual(loop(False, load=True, after=5.0), [])
            self.assertEqual(loop(False, after=4.5), [])
            self.assertEqual(loop(False, after=0.5), [("1", "3")])
            # and not without a load since it.
            self.assertEqual(loop(False, after=60.0), [])

        idle = [line for line in all_ if line["idle"] == "1"]
        self.assertEqual([line["pending_rows"] for line in idle], ["0", "0"])
        self.assertEqual([line["landed_rows"] for line in idle], ["32", "48"])
        self.assertEqual([line["t"] for line in idle], ["1000.000", "1010.000"])

    def test_a_dropped_output_is_counted(self):
        output = TopkCaptureOutput(
            out_cache_loc=_slots((300, 316)),
            topk=_rows(16, seed=4),
            host_cache=self.experts.host_cache,
        )
        hicache_carry.load(self.host, _slots((200, 216)))
        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del output
            gc.collect()

        with _counter_lines() as lines:
            hicache_carry.settle_in_loop(False)

        (line,) = lines
        self.assertEqual((line["idle"], line["dropped"]), ("1", "1"))
        self.assertFalse(hicache_carry._dropped)


class TestGuardOnly(_DeferredLoads, _DeferredLoadTestCase):
    """For checks only: the event loop makes no copy, so that every queued copy
    is made by the guard of what reads or writes its rows."""

    DEFER = "guard_only"

    def test_the_loop_makes_no_copy_and_a_guard_makes_them_all(self):
        host, rows = self._carried()
        slots = _slots((200, 216))
        counters = hicache_carry._counters
        # What the test did itself to back the rows up.
        sites = {site: list(stats) for site, stats in counters.sites.items()}
        with _counter_lines() as lines:
            hicache_carry.load(host, slots)
            hicache_carry.settle_in_loop(True)
            hicache_carry.settle_in_loop(False)

            # The loop is not counted as a settle, and logs its idle line.
            self.assertEqual(len(hicache_carry._queue), 2)
            self.assertEqual(counters.sites, sites)
            self.assertEqual(counters.landed_rows, 0)
            self.assertFalse(self.experts.host_cache.buffer[slots].any())
            self.assertEqual(
                [(line["idle"], line["pending_rows"]) for line in lines],
                [("0", "16"), ("1", "16")],
            )
            self.assertEqual(int(lines[-1]["loop_enter"]), sites["loop"][0])

            self.assertTrue(torch.equal(self._get_topk(slots), rows))

        self.assertFalse(hicache_carry._queue)
        self.assertEqual(counters.sites["get_topk"][:3], [1, 1, 16])
        del counters.sites["get_topk"], sites["get_topk"]
        self.assertEqual(counters.sites, sites)
        self.assertEqual(counters.landed_rows, 16)

    def test_the_loop_does_not_release_a_dropped_output_either(self):
        host, _ = self._carried()
        output = TopkCaptureOutput(
            out_cache_loc=_slots((300, 316)),
            topk=_rows(16, seed=4),
            host_cache=self.experts.host_cache,
        )
        hicache_carry.load(host, _slots((200, 216)))
        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del output
            gc.collect()

        hicache_carry.settle_in_loop(False)
        self.assertEqual(len(hicache_carry._dropped), 1)
        self.assertEqual(len(hicache_carry._outstanding), 1)
        # The next load does, as with ``on``.
        hicache_carry.load(host, _slots((216, 232)))
        self.assertFalse(hicache_carry._dropped)
        self.assertFalse(hicache_carry._outstanding)
        self.assertEqual(hicache_carry._counters.sites["dropped"][:3], [1, 1, 16])

    def test_what_is_read_without_a_guard_is_not_what_a_load_in_place_leaves(self):
        """The loop is the only settle between the load and this read."""

        def scenario():
            host, _ = self._carried()
            slots = _slots((200, 216))
            hicache_carry.load(host, slots)
            hicache_carry.settle_in_loop(True)
            return _digest(self.experts.host_cache.buffer[slots])

        in_place = self._run(scenario, defer=False)
        self.assertEqual(in_place, self._run(scenario, defer=True))
        read, kept = self._run(scenario, defer="guard_only")
        self.assertNotEqual(read, in_place[0])
        self.assertEqual(kept, in_place[1])


class TestVerify(_DeferredLoads, _DeferredLoadTestCase):
    """For checks only: a load copies its rows in place and queues its copies
    all the same, and ``settle`` compares the rows where it would copy them."""

    DEFER = "verify"

    def setUp(self):
        super().setUp()
        self.host, self.rows = self._carried()
        self.other, self.other_rows = self._carried(
            device=(116, 132), host=(616, 632), seed=2
        )
        self.slots = _slots((200, 216))

    def _counted(self):
        """The rows compared, those that differed, and those left to a later
        copy into their slot."""
        counters = hicache_carry._counters
        return counters.cmp_rows, counters.diff_rows, counters.skip_rows

    def _settled(self):
        hicache_carry.settle("loop")
        self.assertFalse(hicache_carry._queue)
        return self._counted()

    # Loads of 16 slots for two capturers, and writes past the guards of every
    # row of the first capturer: what one settle counts.

    def test_a_load_left_as_it_is(self):
        hicache_carry.load(self.host, self.slots)
        self.assertEqual(self._settled(), (32, 0, 0))

    def test_a_load_then_a_write_of_its_slots(self):
        hicache_carry.load(self.host, self.slots)
        self.experts.host_cache.buffer[self.slots] += 1
        self.assertEqual(self._settled(), (32, 16, 0))

    def test_a_load_then_a_write_of_its_rows_in_the_store(self):
        hicache_carry.load(self.host, self.slots)
        self.experts._hicache_carry.store[self.host] += 1
        self.assertEqual(self._settled(), (32, 16, 0))

    def test_two_loads_into_the_same_slots_then_a_write_of_them(self):
        hicache_carry.load(self.host, self.slots)
        hicache_carry.load(self.other, self.slots)
        self.experts.host_cache.buffer[self.slots] += 1
        self.assertEqual(self._settled(), (32, 16, 32))

    def test_two_loads_into_the_same_slots_with_a_write_of_them_between(self):
        """Not counted: the second load replaces the rows written, as its
        queued copy does with ``on``."""
        hicache_carry.load(self.host, self.slots)
        self.experts.host_cache.buffer[self.slots] += 1
        hicache_carry.load(self.other, self.slots)
        self.assertEqual(self._settled(), (32, 0, 32))
        self._assert_device(self.slots, self.other_rows)

    def test_a_second_load_into_half_the_slots_of_the_first(self):
        hicache_carry.load(self.host, self.slots)
        hicache_carry.load(self.other, _slots((208, 224)))
        self.assertEqual(self._settled(), (48, 0, 16))

    def test_a_load_copies_in_place_and_the_settle_compares(self):
        counters = hicache_carry._counters
        hicache_carry.load(self.host, self.slots)
        # Read as they are, with no settle.
        for capturer in (self.experts, self.indexer):
            self.assertTrue(
                torch.equal(capturer.host_cache.buffer[self.slots], self.rows)
            )
        self.assertEqual(len(hicache_carry._queue), 2)
        self.assertEqual((counters.loads, counters.rows, counters.items), (1, 16, 2))
        self.assertEqual(self._counted(), (0, 0, 0))

        loop = counters.sites["loop"][0]
        with mock.patch.object(hicache_carry, "_copy_rows") as copy_rows:
            hicache_carry.settle_in_loop(True)

        # Counted where ``on`` copies them: once for each capturer.
        copy_rows.assert_not_called()
        self.assertFalse(hicache_carry._queue)
        self.assertEqual(counters.sites["loop"][:3], [loop + 1, 1, 16])
        self.assertEqual(counters.landed_rows, 16)
        self.assertEqual(self._counted(), (32, 0, 0))

    def test_a_guard_compares_as_the_loop_does(self):
        hicache_carry.load(self.host, self.slots)
        self.assertTrue(torch.equal(self._get_topk(self.slots), self.rows))
        self.assertEqual(hicache_carry._counters.sites["get_topk"][:3], [1, 1, 16])
        self.assertEqual(self._counted(), (32, 0, 0))

    def test_a_row_written_past_the_guards_is_counted(self):
        hicache_carry.load(self.host, self.slots)
        # Neither write makes the queued copies first.
        self.experts.host_cache.buffer[self.slots[:3], 1, 2] += 1
        self.indexer._hicache_carry.store[self.host[14:], 0, 0] += 1
        written = _digest(self.experts.host_cache.buffer)

        hicache_carry.settle("loop")

        self.assertEqual(self._counted(), (32, 5, 0))
        # The rows are only compared: they stay as they were written.
        self.assertEqual(_digest(self.experts.host_cache.buffer), written)
        # Nothing is compared twice.
        hicache_carry.settle("loop")
        self.assertEqual(self._counted(), (32, 5, 0))

    def test_a_slot_loaded_again_is_compared_with_its_last_load(self):
        """With ``on`` the settle leaves in a slot the rows of the last load
        queued for it, and so does a load in place."""
        other, other_rows = self.other, self.other_rows
        self.assertFalse(torch.equal(self.rows[8:], other_rows[:8]))
        hicache_carry.load(self.host, self.slots)
        # Past the guards, and replaced by the next load as it is with ``on``.
        self.experts.host_cache.buffer[self.slots[8:]] += 1
        hicache_carry.load(other[:8], self.slots[8:])
        hicache_carry.settle("loop")

        self._assert_device(self.slots[:8], self.rows[:8])
        self._assert_device(self.slots[8:], other_rows[:8])
        # 8 slots of the first load and 8 of the second, for each capturer.
        self.assertEqual(self._counted(), (32, 0, 16))

        # The slots of one capturer are not the slots of the other.
        hicache_carry._capturers.return_value = [self.experts]
        hicache_carry.load(self.host, self.slots)
        hicache_carry._capturers.return_value = [self.indexer]
        hicache_carry.load(other, self.slots)
        hicache_carry.settle("loop")
        self.assertEqual(self._counted(), (64, 0, 16))

        # A write after the last load of a slot is counted.
        hicache_carry._capturers.return_value = [self.experts, self.indexer]
        hicache_carry.load(self.host, self.slots)
        hicache_carry.load(other[:8], self.slots[8:])
        self.experts.host_cache.buffer[self.slots[6:10]] += 1
        hicache_carry.settle("loop")
        self.assertEqual(self._counted(), (96, 4, 32))

    def test_a_line_tells_the_rows_compared_those_that_differed_and_the_rest(self):
        with _counter_lines() as lines:
            hicache_carry.load(self.host, self.slots)
            hicache_carry.load(self.other[:8], self.slots[8:])
            self.experts.host_cache.buffer[self.slots[0]] += 1
            hicache_carry.settle_in_loop(False)

        first, _, idle = lines
        counted = ["cmp_rows", "diff_rows", "skip_rows"]
        self.assertEqual([first[name] for name in counted], ["0", "0", "0"])
        self.assertEqual([idle[name] for name in counted], ["32", "1", "16"])
        self.assertEqual(list(idle)[-4:], [hicache_carry._SITES[-1] + "_sec", *counted])
        self.assertEqual(list(first)[-6:], [*counted, "py", "threads", "thread_names"])

    def test_a_stash_does_not_copy_at_its_end_with_a_copy_queued(self):
        """As with ``on``: its backup, the end of its outputs, then a copy put
        in the queue with no load, as nothing but a test can."""
        stashed = _slots((300, 316))
        outputs = self._output(stashed, _rows(16, seed=3))
        with self.assertRaisesRegex(
            RuntimeError, "with 1 load row copies still queued"
        ):
            with self._stash(stashed):
                hicache_carry.backup(stashed, _slots((700, 716)), HOST_ROWS)
                for output in outputs:
                    output.finalize()
                hicache_carry._queue.append(
                    (
                        self.experts,
                        self.experts._hicache_carry,
                        self.slots,
                        self.host,
                        16,
                    )
                )


class TestRouteDigest(_DeferredLoadTestCase):
    """For checks only: one line for each finished request with a digest of the
    routing rows returned for it, to compare between the TP ranks."""

    ROWS = np.arange(40, dtype=np.int32).reshape(5, 2, 4)

    @contextlib.contextmanager
    def _lines(self, on=True):
        lines = []
        with (
            mock.patch.object(hicache_carry, "_route_digest", on),
            mock.patch.object(hicache_carry, "_tp_rank", lambda: 3),
            mock.patch.object(hicache_carry.logger, "info") as info,
        ):
            yield lines
        lines += [call.args[0] % call.args[1:] for call in info.call_args_list]

    def _digest_of(self, rows):
        with self._lines() as lines:
            hicache_carry.log_route_digest("a", rows)
        (line,) = lines
        return line.split()[-2]

    def test_nothing_is_logged_or_read_unless_it_is_switched_on(self):
        with self._lines(on=False) as lines:
            # Not even the shape of the rows.
            hicache_carry.log_route_digest("a", object())
        self.assertEqual(lines, [])

    def test_a_line_tells_the_rank_the_rows_their_digest_and_the_request(self):
        rows, kept = self.ROWS.copy(), self.ROWS.copy()
        with self._lines() as lines:
            self.assertIsNone(hicache_carry.log_route_digest("a request", rows))

        digest = hashlib.blake2b(b"(5, 2, 4)" + kept.tobytes(), digest_size=8)
        self.assertEqual(
            lines,
            [
                "HiCache carry route digest: tp_rank=3 rows=5 "
                f"digest={digest.hexdigest()} rid=a request"
            ],
        )
        self.assertEqual(len(digest.hexdigest()), 16)
        self.assertEqual(rows.tobytes(), kept.tobytes())

    def test_the_digest_tells_the_shape_and_every_byte(self):
        rows = self.ROWS
        changed = rows.copy()
        changed[4, 1, 3] += 1
        digests = [
            self._digest_of(rows)
            for rows in (
                rows,
                changed,
                rows.reshape(10, 1, 4),
                rows.reshape(5, 4, 2),
                rows[:0],
                rows[:, :0],
            )
        ]
        self.assertEqual(len(set(digests)), len(digests))
        # The rows as they are indexed, whatever the memory they are in.
        self.assertFalse(rows[::2].flags.c_contiguous)
        self.assertEqual(self._digest_of(rows[::2]), self._digest_of(rows[::2].copy()))

    def test_it_is_logged_right_after_the_rows_of_a_finished_request_are_read(self):
        file = "managers/scheduler_components/batch_result_processor.py"
        function = "_maybe_collect_routed_experts"
        (collect,) = (
            node
            for node in ast.walk(ast.parse((_SRT / file).read_text()))
            if isinstance(node, ast.FunctionDef) and node.name == function
        )
        (at,) = (
            index
            for index, statement in enumerate(collect.body)
            if "get_topk" in ast.unparse(statement)
        )
        self.assertRegex(
            ast.unparse(collect.body[at]),
            r"^req\.routed_experts = capturer\.get_topk\(.*\)\.numpy\(\)$",
        )
        self.assertEqual(
            ast.unparse(collect.body[at + 1]),
            "hicache_carry.log_route_digest(req.rid, req.routed_experts)",
        )
        # It is the only call in the engine.
        self.assertEqual(
            [
                (file, function)
                for file, source in _engine_sources("log_route_digest")
                for function, name, _ in _Scan(source).calls
                if name == "log_route_digest"
            ],
            [(file, "SchedulerBatchResultProcessor." + function)],
        )

    def test_a_finished_request_gets_the_rows_it_gets_without_it(self):
        slots, rows = _slots((40, 56)), _rows(16, seed=5)
        self._write(slots, rows)
        capturer = SimpleNamespace(
            has_host_cache=True, host_cache=self.experts.host_cache
        )
        capturer.get_topk = lambda **kwargs: BaseTopkCapturer.get_topk(
            capturer, **kwargs
        )
        processor = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=slots.reshape(1, -1))
        )
        collect = batch_result_processor.SchedulerBatchResultProcessor
        returned = {}
        for on in (False, True):
            req = SimpleNamespace(
                rid="a request",
                return_routed_experts=True,
                routed_experts_start_len=0,
                origin_input_ids=[0] * 9,
                output_ids_through_stop=[0] * 8,
                kv=SimpleNamespace(req_pool_idx=0),
                routed_experts=None,
                finished_reason=None,
            )
            with (
                mock.patch.object(
                    batch_result_processor,
                    "get_global_experts_capturer",
                    return_value=capturer,
                ),
                mock.patch.object(
                    batch_result_processor,
                    "get_global_routed_experts_forcing",
                    return_value=None,
                ),
                mock.patch.object(batch_result_processor.logger, "warning") as warning,
                self._lines(on) as lines,
            ):
                collect._maybe_collect_routed_experts(processor, req)
            warning.assert_not_called()
            returned[on] = req.routed_experts, lines

        without, lines = returned[False]
        self.assertEqual(lines, [])
        self.assertEqual((without.dtype, without.shape), (np.int32, (16, 3, 4)))
        self.assertEqual(without.tobytes(), rows.numpy().tobytes())
        with_it, lines = returned[True]
        self.assertEqual((with_it.dtype, with_it.shape), (without.dtype, without.shape))
        self.assertEqual(with_it.tobytes(), without.tobytes())
        digest = hashlib.blake2b(b"(16, 3, 4)" + without.tobytes(), digest_size=8)
        self.assertEqual(
            lines,
            [
                "HiCache carry route digest: tp_rank=3 rows=16 "
                f"digest={digest.hexdigest()} rid=a request"
            ],
        )


class TestLoadsInPlace(_DeferredLoadTestCase):
    def test_nothing_is_queued_counted_or_logged(self):
        with _carry_state(defer=False), _counter_lines() as lines:
            host, rows = self._carried()
            slots = _slots((200, 216))
            hicache_carry.load(host, slots)
            self.assertTrue(torch.equal(self.experts.host_cache.buffer[slots], rows))
            hicache_carry.settle_in_loop(False)
            hicache_carry.settle("loop")

            self.assertFalse(hicache_carry._queue)
            self.assertIsNone(hicache_carry._scheduler_thread)
            self.assertEqual(
                vars(hicache_carry._counters), vars(hicache_carry._Counters())
            )
        self.assertEqual(lines, [])


class TestSwitch(CustomTestCase):
    def _read(self, defer_load=None, route_digest=None):
        """What a new process reads from its environment: the module run again
        with the two switches as given, unset when None."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ))
            for switch, value in (
                (envs.SGLANG_HICACHE_CARRY_DEFER_LOAD, defer_load),
                (envs.SGLANG_HICACHE_CARRY_ROUTE_DIGEST, route_digest),
            ):
                os.environ.pop(switch.name, None)
                if value is not None:
                    stack.enter_context(switch.override(value))
            read = runpy.run_path(hicache_carry.__file__)
        return (
            read["_defer_load"],
            read["_guard_only"],
            read["_verify"],
            read["_route_digest"],
        )

    def test_only_off_on_and_the_two_values_for_checks_are_accepted(self):
        switch = envs.SGLANG_HICACHE_CARRY_DEFER_LOAD
        self.assertEqual(self._read(), (False, False, False, False))
        for value, read in (
            ("off", (False, False, False)),
            ("on", (True, False, False)),
            ("guard_only", (True, True, False)),
            ("verify", (True, False, True)),
        ):
            with switch.override(value):
                self.assertEqual(hicache_carry._defer_load_from_env(), value)
            self.assertEqual(self._read(value), (*read, False))
        for value in ("ON", "true", "1", "", "guard-only", "verify ", "off,on"):
            with (
                switch.override(value),
                self.assertRaisesRegex(ValueError, "SGLANG_HICACHE_CARRY_DEFER_LOAD"),
            ):
                hicache_carry._defer_load_from_env()
            # The process does not start.
            with self.assertRaisesRegex(ValueError, "SGLANG_HICACHE_CARRY_DEFER_LOAD"):
                self._read(value)

    def test_the_route_digest_has_a_switch_of_its_own(self):
        for value, read in (
            (None, (False, False, False)),
            ("off", (False, False, False)),
            ("on", (True, False, False)),
            ("guard_only", (True, True, False)),
        ):
            for digest in (False, True):
                self.assertEqual(self._read(value, digest), (*read, digest))


if __name__ == "__main__":
    unittest.main()
