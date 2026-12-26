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
import itertools
import logging
import os
import random
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import test_hicache_carry as carry_tests
import torch

from sglang.srt.environ import envs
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
    """The carry as in a new process, with its loads deferred or copied in place."""
    with contextlib.ExitStack() as stack:
        for name, value in (
            ("_defer_load", defer),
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

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(_carry_state(defer=True))
        super().setUp()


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
            return read, _snapshot(capturers)

    def _same(self, scenario):
        """Run ``scenario`` with its loads copied in place, then deferred: it
        reads the same and the carry keeps the same."""
        in_place = self._run(scenario, defer=False)
        self.assertEqual(in_place, self._run(scenario, defer=True))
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


def _existing_tests_with_deferred_loads():
    for name, case in vars(carry_tests).items():
        if (
            name.startswith("Test")
            and isinstance(case, type)
            and issubclass(case, unittest.TestCase)
        ):
            name += "WithDeferredLoads"
            yield name, type(name, (_DeferredLoads, case), {"__module__": __name__})


# Every test of test_hicache_carry again, with its loads deferred.
globals().update(_existing_tests_with_deferred_loads())


class TestRandomSchedulesWithReaders(_DeferredLoadTestCase):
    """Random schedules with reads and writes of the rows mixed in, run with the
    loads copied in place and deferred. Nothing settles between the events, so
    that copies stay queued until an event's own guard makes them."""

    PARTS, STEPS = 4, 150
    POKES = ("read", "retract", "write", "look", "release", "drop", "grow", "flush")
    WEIGHTS = (4, 3, 3, 3, 2, 2, 1, 1)

    def _trace(self, seed):
        """What every reader got, every row copy in order, and what the carry
        kept at the end of each part of the run."""
        trace, rng = [], random.Random(1000 + seed)
        copy_rows, load = hicache_carry._copy_rows, hicache_carry.load
        loaded = []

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
                else:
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

        def slots():
            """Mostly the slots loaded last: their copy can still be queued."""
            if loaded and rng.random() < 0.6:
                return loaded[-1]
            picked = rng.sample(range(DEVICE_ROWS), rng.randint(1, 12))
            return torch.tensor(picked, dtype=torch.int64)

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

        with (
            mock.patch.object(hicache_carry, "_copy_rows", recorded_copy),
            mock.patch.object(hicache_carry, "load", recorded_load),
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
        sites = collections.Counter()
        for seed in range(6):
            traces = []
            for defer in (False, True):
                with (
                    _carry_state(defer),
                    mock.patch.object(hicache_carry.logger, "warning"),
                ):
                    traces.append(self._trace(seed))
                    for site, stats in hicache_carry._counters.sites.items():
                        sites[site] += stats[1]
            # A dropped output is released at the next settle instead of when it
            # is collected, so the copies of a backup that waited for it move
            # past the events that settle nothing. The copies are compared in
            # their own order, and so is everything else.
            for copies in (True, False):
                in_place, deferred = (
                    [entry for entry in trace if (entry[0] == "copy") == copies]
                    for trace in traces
                )
                for index, (expected, got) in enumerate(zip(in_place, deferred)):
                    self.assertEqual(expected, got, (seed, copies, index))
                self.assertEqual(len(in_place), len(deferred), (seed, copies))
        # Loads piled up unread, and every kind of guard found copies to make.
        self.assertGreaterEqual(self.queued, 6)
        for site in hicache_carry._SITES:
            self.assertGreater(sites[site], 0, site)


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
    # or are the copy itself, in place or queued,
    (
        "state_capturer/hicache_carry.py",
        "load",
    ): "buffer buffer host_cache host_cache store store",
    ("state_capturer/hicache_carry.py", "settle"): "buffer host_cache store",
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
    def _stash_with_a_load(self):
        """A stash that backs up its slots and then loads other rows into them,
        with its outputs still in flight at its end."""
        loaded_host, loaded = self._carried()
        slots, host = _slots((0, 16)), _slots((500, 516))
        final = _rows(16, seed=2)
        outputs = self._output(slots, final)
        with self._stash(slots):
            hicache_carry.backup(slots, host, HOST_ROWS)
            hicache_carry.load(loaded_host, slots)
        at_end = (
            len(hicache_carry._outstanding),
            len(hicache_carry._waiting),
            len(hicache_carry._deferred),
        )
        return outputs, host, final, loaded, at_end

    def _load_the_stashed_rows(self, host, final, loaded):
        slots = _slots((200, 216))
        hicache_carry.load(host, slots)
        hicache_carry.settle("loop")
        buffers = [c.host_cache.buffer[slots] for c in (self.experts, self.indexer)]
        return (
            all(torch.equal(rows, final) for rows in buffers),
            all(torch.equal(rows, loaded) for rows in buffers),
            len(hicache_carry._outstanding),
            len(hicache_carry._waiting),
            len(hicache_carry._deferred),
            len(hicache_carry._reloads),
        )

    def test_a_stash_with_a_load_inside_carries_the_final_rows(self):
        """The deferred backup copies its slots once the outputs have written
        them, and the rows loaded into them are written again after it."""

        def scenario():
            outputs, host, final, loaded, at_end = self._stash_with_a_load()
            for output in outputs:
                output.finalize()
            return at_end, self._load_the_stashed_rows(host, final, loaded)

        read, _ = self._same(scenario)
        self.assertEqual(read, ((2, 2, 1), (True, False, 0, 0, 0, 0)))

    def test_a_stash_with_a_load_inside_whose_outputs_are_dropped(self):
        """With no output to write them, the slots hold the loaded rows when the
        deferred backup copies them."""

        def scenario():
            outputs, host, final, loaded, at_end = self._stash_with_a_load()
            with self.assertLogs(hicache_carry.logger, "WARNING") as logs:
                del outputs
                gc.collect()
            dropped = sum("dropped without finalize()" in m for m in logs.output)
            return at_end, dropped, self._load_the_stashed_rows(host, final, loaded)

        read, _ = self._same(scenario)
        self.assertEqual(read, ((2, 2, 1), 2, (False, True, 0, 0, 0, 0)))

    def test_a_stash_that_copies_at_its_end_finds_no_copy_queued(self):
        """Its backup made the copies queued before it, and a load after its
        backup keeps it from copying at its end."""
        resolve = hicache_carry._resolve
        queued = []

        def recorded_resolve(deferral_id):
            queued.append(len(hicache_carry._queue))
            resolve(deferral_id)

        def scenario():
            loaded_host, _ = self._carried()
            slots, host = _slots((0, 16)), _slots((500, 516))
            final = _rows(16, seed=2)
            outputs = self._output(slots, final)
            hicache_carry.load(loaded_host, _slots((200, 216)))
            with self._stash(slots):
                hicache_carry.backup(slots, host, HOST_ROWS)
                for output in outputs:
                    output.finalize()
            hicache_carry.load(host, _slots((216, 232)))
            return self._get_topk(_slots((216, 232))).equal(final)

        with mock.patch.object(hicache_carry, "_resolve", recorded_resolve):
            read, _ = self._same(scenario)
        self.assertTrue(read)
        self.assertEqual(queued, [0, 0])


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
        if state == "kept_load_into_its_slots":
            # D never wrote the rows the deferred backup waited for, so neither
            # run carries them and what each carries instead is not specified:
            # only that nothing raises and nothing is left queued or recorded,
            # which the scenario has asserted.
            self.assertIsNone(in_place[0])
            self.assertIsNone(deferred[0])
        else:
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
            # The stash copied at its end, with D released by then: as since
            # a stash with no output left in flight at its end copies there.
            # It copied the rows its slots held; D never wrote the final ones.
            self._assert_settled_at_the_end_of_the_stash(copied=0)
            hicache_carry.load(self.stashed_host, _slots((232, 248)))
        elif case == "inside_a_stash_after_a_load_in_it":
            with self._stash(self.stashed):
                hicache_carry.backup(self.stashed, self.stashed_host, HOST_ROWS)
                hicache_carry.load(self.loaded_host, _slots((232, 248)))
                drop()
            # The load inside the stash keeps it from copying at its end, in
            # place as deferred: its rows stay invalid, and loading them raises.
            self._assert_settled_at_the_end_of_the_stash(copied=16)
            with self.assertRaisesRegex(RuntimeError, "never backed up"):
                hicache_carry.load(self.stashed_host, _slots((248, 264)))
        elif case == "before_a_load_of_the_rows_that_waited_for_it":
            drop()
            hicache_carry.load(self.host, _slots((232, 248)))
        self._assert_released()
        hicache_carry.settle("loop")
        self.assertFalse(hicache_carry._queue)

    def _assert_settled_at_the_end_of_the_stash(self, copied):
        if hicache_carry._defer_load:
            counters = hicache_carry._counters
            self.assertFalse(hicache_carry._queue)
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
    def test_only_off_and_on_are_accepted(self):
        switch = envs.SGLANG_HICACHE_CARRY_DEFER_LOAD
        with mock.patch.dict(os.environ):
            os.environ.pop(switch.name, None)
            self.assertIs(hicache_carry._defer_load_from_env(), False)
        for value, deferred in (("off", False), ("on", True)):
            with switch.override(value):
                self.assertIs(hicache_carry._defer_load_from_env(), deferred)
        for value in ("guard_only", "verify", "ON", "true", "1", ""):
            with (
                switch.override(value),
                self.assertRaisesRegex(ValueError, "SGLANG_HICACHE_CARRY_DEFER_LOAD"),
            ):
                hicache_carry._defer_load_from_env()


if __name__ == "__main__":
    unittest.main()
