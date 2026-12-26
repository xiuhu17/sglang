"""Carry captured per-token routing rows with HiCache KV.

The routed-experts and indexer-topk capturers index their host buffer by device KV
slot. HiCache moves KV between device and host slots without recomputing it, so
without this module a host-tier hit reads whatever another request left in the
new device slot.

``backup`` copies a capturer's rows from device slots into a store indexed by host
slot when HiCache writes those slots to host; ``load`` copies them back into the
new device slots when HiCache loads the KV again. A host row only loads after a
successful backup: rows without one raise instead of returning stale routing.

Under overlap or pipeline scheduling a chunk can be stashed (and written through)
before its own forward's capture has been finalized, so its device rows still hold
old data. Inside ``deferring_inflight`` such backups are deferred: the host rows
stay invalid until every capture output still in flight has been finalized, then
copy from the finalized buffer. The stashed node stays on the device meanwhile.

The same schedules free a slot (a finished request's stop-token slot, an aborted
chunk) while the forward that writes it is still in flight. A ``load`` into such a
slot would be overwritten when that forward's capture is finalized, so a load made
while captures are in flight stamps its device slots, and a capture leaves alone
the slots stamped since it was created (``loaded_since``).

A load into a slot that a deferred backup still waits for is the exception: the
backup needs the row the capture in flight writes there. That load keeps a copy of
its rows instead and writes them again once those captures have landed, after the
backup has copied the slot.

With ``SGLANG_HICACHE_CARRY_DEFER_LOAD=on`` a ``load`` validates, stamps and keeps
its copy as before but only queues the row copy. ``settle`` runs the queue in load
order: once per overlap event loop iteration, after the forward has been launched,
and before every read or write of a capturer host buffer or a store. A queued copy
therefore moves past no access to its rows, and every reader gets the rows it gets
with ``off``.

All calls run on the scheduler thread, which also finalizes capture outputs. The
one exception is the callback of an output dropped without ``finalize()``, which
runs wherever the output is collected: with deferred loads it only records the
output, and the scheduler thread releases it at its next ``settle``.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import itertools
import logging
import sys
import threading
import time
import weakref
from typing import TYPE_CHECKING, Iterator, Optional

import torch

from sglang.srt.environ import envs

if TYPE_CHECKING:
    import numpy as np

    from sglang.srt.state_capturer.base import BaseTopkCapturer

logger = logging.getLogger(__name__)

_output_ids = itertools.count(1)
_deferral_ids = itertools.count(1)
# Capture outputs created but not yet finalized -> ``_loads`` at their creation.
_outstanding: dict[int, int] = {}
# deferral id -> output ids it still waits for.
_waiting: dict[int, set[int]] = {}
# output id -> deferrals waiting for it, so a release touches only those.
_waiters: dict[int, set[int]] = {}
# output id -> the finalizer that releases it if its output is dropped unreleased.
_tracked: dict[int, weakref.finalize] = {}
# deferral id -> [(capturer, device slots, host slots)] to copy once it resolves.
_deferred: dict[int, list] = {}
# deferral id -> [(capturer, device slots, rows)] to write again once it resolves.
_reloads: dict[int, list] = {}
# The deferral that backups inside ``deferring_inflight`` join: (id, device slots).
_active: Optional[tuple[int, torch.Tensor]] = None
# Loads that stamped their device slots. Never reset, so that a stamp is never
# newer than a capture created after it.
_loads = 0
# device slot -> ``_loads`` when a load last stamped it; allocated at the first one.
_loaded_at: Optional[torch.Tensor] = None
# Loads that wrote rows, stamped or not: a stash tells from it whether one ran
# inside it. Never reset.
_row_loads = 0
# For the logs: loads that kept a copy, captures that skipped slots, slots skipped.
_kept_loads = 0
_skipping_outputs = 0
_skipped_slots = 0


def _defer_load_from_env() -> str:
    value = envs.SGLANG_HICACHE_CARRY_DEFER_LOAD.get()
    if value not in ("off", "on", "guard_only", "verify"):
        raise ValueError(
            "SGLANG_HICACHE_CARRY_DEFER_LOAD must be 'off', 'on', 'guard_only' or "
            f"'verify', got {value!r}"
        )
    return value


_switch = _defer_load_from_env()
# Whether a load queues its row copy for ``settle`` instead of copying in place.
_defer_load = _switch != "off"
# The other two values are for checks only. ``guard_only``: the event loop does
# not settle, so that every queued copy is made by a guard.
_guard_only = _switch == "guard_only"
# ``verify``: a load copies in place and queues its copy all the same, and
# ``settle`` compares the rows where it would have copied them.
_verify = _switch == "verify"
# For checks only: log a digest of the routing rows returned for each request.
_route_digest = envs.SGLANG_HICACHE_CARRY_ROUTE_DIGEST.get()
# The queued copies, in load order: (capturer, carry, device slots, host slots,
# rows). ``rows`` is the load's slot count on its last copy and 0 on the others.
_queue: collections.deque = collections.deque()
# Outputs dropped without finalize() that ``settle`` has still to release.
_dropped: collections.deque = collections.deque()
_settling = False
# The thread of the first ``settle`` or queued load; every ``settle`` must be on it.
_scheduler_thread: Optional[int] = None

# Where ``settle`` is called from.
_SITES = (
    "loop",
    "backup",
    "release_output",
    "finalize",
    "get_topk",
    "on_forward_end",
    "snapshot_on_retract",
    "on_flush_cache",
    "grow",
    "reset",
    "dropped",
)
_IDLE_LINE_SECONDS = 10.0


class _Counters:
    """What the deferred loads of this process did, for the log. Never reset."""

    def __init__(self):
        # Loads queued, their device slots, and their copies (one per capturer).
        self.loads = self.rows = self.items = 0
        # Slots of the loads whose copies have all been made.
        self.landed_rows = 0
        # Outputs released from ``_dropped``; ``settle`` calls refused.
        self.dropped = self.reentry = self.foreign = 0
        # site -> [calls, calls that found copies queued, slots copied, seconds].
        self.sites = {site: [0, 0, 0, 0.0] for site in _SITES}
        # ``loads`` on the last idle line, and when it was logged.
        self.idle_loads = 0
        self.idle_at: Optional[float] = None
        # ``verify``: rows compared by ``settle``, those that differed, and
        # those left to a later copy into their slot. One capturer's slot is a row.
        self.cmp_rows = self.diff_rows = self.skip_rows = 0
        # Lines logged: the first one tells the interpreter and the threads.
        self.lines = 0


_counters = _Counters()


def _capturers() -> list[BaseTopkCapturer]:
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    result = []
    for capturer in (get_global_experts_capturer(), get_global_indexer_capturer()):
        if capturer is None:
            continue
        if capturer.host_cache is None:
            # Only the output rank keeps routing rows; the others have none to carry.
            continue
        if capturer.host_cache.buffer is None:
            raise RuntimeError(
                f"{capturer.host_cache.name} capturer has no host buffer"
            )
        result.append(capturer)
    return result


# Per host slot besides the rows: ``valid`` (bool) and ``owner`` (int64).
_BOOKKEEPING_BYTES_PER_SLOT = 1 + 8


def _row_bytes(capturer: BaseTopkCapturer) -> int:
    cache = capturer.host_cache
    return (
        cache.num_layers * cache.topk_size * cache.buffer.element_size()
        + _BOOKKEEPING_BYTES_PER_SLOT
    )


def host_bytes_per_token() -> int:
    """Host memory the carry takes per HiCache host slot, for host-pool sizing."""
    return sum(_row_bytes(capturer) for capturer in _capturers())


def allocate(host_size: int) -> None:
    """Allocate every capturer's store for ``host_size`` host slots, when HiCache starts.

    The stores are pageable: they are copied only to and from the capturers' host
    buffers, which are CPU tensors too, so pinning would lock memory for nothing.
    """
    from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

    capturers = _capturers()
    needed = host_size * sum(_row_bytes(capturer) for capturer in capturers)
    if not needed:
        return
    available = host_memory_headroom_bytes()
    if needed > available:
        raise ValueError(
            f"HiCache routing carry needs {needed / 1e9:.2f} GB of host memory for "
            f"{host_size} host slots but only {available / 1e9:.2f} GB is free; "
            "reduce --hicache-ratio or --hicache-size."
        )
    for capturer in capturers:
        _carry(capturer, host_size)
    logger.info(
        "HiCache routing carry: %.2f GB host memory for %d host slots (%s).",
        needed / 1e9,
        host_size,
        ", ".join(capturer.host_cache.name for capturer in capturers),
    )


class _Carry:
    """Host-slot-indexed copy of one capturer's rows, plus which rows are valid."""

    def __init__(self, capturer: BaseTopkCapturer, host_size: int):
        cache = capturer.host_cache
        self.store = torch.zeros(
            (host_size, cache.num_layers, cache.topk_size), dtype=cache.buffer.dtype
        )
        # Distinguishes a backed-up all-zero row from one that was never backed up.
        self.valid = torch.zeros(host_size, dtype=torch.bool)
        # Nonzero: the deferral whose capture this host row still waits for.
        self.owner = torch.zeros(host_size, dtype=torch.int64)

    def grow(self, host_size: int) -> None:
        if self.store.shape[0] >= host_size:
            return
        settle("grow")
        old = self.store.shape[0]
        store = torch.zeros((host_size, *self.store.shape[1:]), dtype=self.store.dtype)
        store[:old].copy_(self.store)
        valid = torch.zeros(host_size, dtype=torch.bool)
        valid[:old].copy_(self.valid)
        owner = torch.zeros(host_size, dtype=torch.int64)
        owner[:old].copy_(self.owner)
        self.store, self.valid, self.owner = store, valid, owner


def _carry(capturer: BaseTopkCapturer, host_size: int) -> _Carry:
    carry = getattr(capturer, "_hicache_carry", None)
    if carry is None:
        carry = capturer._hicache_carry = _Carry(capturer, host_size)
    carry.grow(host_size)
    return carry


def _pair(device_indices, host_indices, device_rows: int, host_rows: int):
    for indices in (device_indices, host_indices):
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("HiCache carry indices must be integer tensors")
    device = device_indices.reshape(-1).to("cpu", torch.int64)
    host = host_indices.reshape(-1).to("cpu", torch.int64)
    if device.numel() != host.numel():
        raise ValueError(
            f"HiCache carry has {device.numel()} device slots for {host.numel()} host slots"
        )
    if ((device < 0) | (device >= device_rows)).any() or (
        (host < 0) | (host >= host_rows)
    ).any():
        raise ValueError("HiCache carry slot index out of bounds")
    return device, host


def _copy_rows(source, source_indices, target, target_indices) -> None:
    """Copy runs of consecutive slots as slices; HiCache pages are mostly contiguous."""
    n = source_indices.numel()
    if n >= 32:
        breaks = (
            torch.nonzero(
                (source_indices[1:] != source_indices[:-1] + 1)
                | (target_indices[1:] != target_indices[:-1] + 1),
                as_tuple=True,
            )[0]
            + 1
        )
        if breaks.numel() + 1 <= n // 32:
            bounds = [0, *breaks.tolist(), n]
            starts = torch.tensor(bounds[:-1], dtype=torch.int64)
            for start, end, src, dst in zip(
                bounds[:-1],
                bounds[1:],
                source_indices[starts].tolist(),
                target_indices[starts].tolist(),
            ):
                target[dst : dst + end - start].copy_(source[src : src + end - start])
            return
    target[target_indices] = source[source_indices].to(target.dtype)


def backup(
    device_indices: torch.Tensor, host_indices: torch.Tensor, host_size: int
) -> None:
    """Copy rows of ``device_indices`` into the carry at ``host_indices``."""
    settle("backup")
    plans = []
    for capturer in _capturers():
        device, host = _pair(
            device_indices, host_indices, capturer.host_cache.buffer.shape[0], host_size
        )
        if device.numel() == 0:
            continue
        if host.unique().numel() != host.numel():
            raise ValueError("HiCache carry backup host slots must be unique")
        pending = torch.zeros(device.numel(), dtype=torch.bool)
        if _active is not None:
            pending = torch.isin(device, _active[1])
        plans.append((capturer, _carry(capturer, host_size), device, host, pending))
    # Invalidate first so a failed copy never exposes the previous rows; a new
    # backup of a host row also cancels an older deferral still targeting it.
    for capturer, carry, device, host, pending in plans:
        carry.valid[host] = False
        carry.owner[host] = 0
        if pending.any():
            carry.owner[host[pending]] = _active[0]
            _deferred.setdefault(_active[0], []).append(
                (capturer, device[pending], host[pending])
            )
    for capturer, carry, device, host, pending in plans:
        ready = ~pending
        if ready.any():
            _copy_rows(
                capturer.host_cache.buffer, device[ready], carry.store, host[ready]
            )
            carry.valid[host[ready]] = True


def load(host_indices: torch.Tensor, device_indices: torch.Tensor) -> None:
    """Copy the carry at ``host_indices`` into the capturer at ``device_indices``."""
    global _row_loads
    if _dropped:
        settle("dropped")
    plans = []
    for capturer in _capturers():
        if device_indices.numel() == 0:
            continue
        carry = getattr(capturer, "_hicache_carry", None)
        if carry is None:
            raise _never_backed_up(capturer)
        device, host = _pair(
            device_indices,
            host_indices,
            capturer.host_cache.buffer.shape[0],
            carry.store.shape[0],
        )
        if device.unique().numel() != device.numel():
            raise ValueError("HiCache carry load device slots must be unique")
        if not carry.valid[host].all():
            raise _never_backed_up(capturer)
        plans.append((capturer, carry, device, host))
    if plans:
        _row_loads += 1
    if not _defer_load or _verify:
        for capturer, carry, device, host in plans:
            _copy_rows(carry.store, host, capturer.host_cache.buffer, device)
    if _defer_load and plans:
        _enqueue(plans)
    if plans and _outstanding:
        _protect_loaded(plans)
    if _defer_load and plans:
        # Last: a line that fails to log leaves the load queued and protected.
        loads = _counters.loads
        if loads & (loads - 1) == 0 or loads % 1024 == 0:
            _log_counters(idle=False, now=time.time())


def _enqueue(plans: list) -> None:
    """Queue the row copies of a validated load for the next ``settle``."""
    global _scheduler_thread
    if _scheduler_thread is None:
        _scheduler_thread = threading.get_ident()
    # Every capturer is indexed by the same device slots.
    rows = plans[0][2].numel()
    for index, (capturer, carry, device, host) in enumerate(plans):
        # Own copies of the slots: ``_pair`` can return views of the caller's
        # tensors. The store is read at ``settle``, since ``grow`` replaces it.
        _queue.append(
            (
                capturer,
                carry,
                device.clone(),
                host.clone(),
                rows if index == len(plans) - 1 else 0,
            )
        )
    counters = _counters
    counters.loads += 1
    counters.rows += rows
    counters.items += len(plans)


def settle(site: str) -> None:
    """Make the queued row copies, then release the outputs that were dropped.

    Called before anything reads or writes a capturer host buffer or a store, so
    that it finds the rows a load made in place would have left. A no-op unless
    loads are deferred.
    """
    global _settling, _scheduler_thread
    if not _defer_load:
        return
    counters = _counters
    thread = threading.get_ident()
    if _scheduler_thread is None:
        _scheduler_thread = thread
    elif thread != _scheduler_thread:
        counters.foreign += 1
        raise RuntimeError(
            f"HiCache carry settle({site}) was called off the scheduler thread"
        )
    if _settling:
        counters.reentry += 1
        raise RuntimeError(f"HiCache carry settle({site}) was called inside a settle")
    stats = counters.sites[site]
    stats[0] += 1
    _settling = True
    try:
        if _queue:
            stats[1] += 1
            started = time.perf_counter()
            try:
                while _queue:
                    capturer, carry, device, host, rows = _queue[0]
                    if _verify:
                        _compare_rows(capturer, carry, device, host)
                    else:
                        _copy_rows(
                            carry.store, host, capturer.host_cache.buffer, device
                        )
                    # Only once it is made, so that a failed copy stays queued.
                    _queue.popleft()
                    counters.landed_rows += rows
                    stats[2] += rows
            finally:
                stats[3] += time.perf_counter() - started
        # After the copies, as when the output had been dropped after those loads.
        while _dropped:
            _release(_dropped.popleft())
            counters.dropped += 1
    finally:
        _settling = False


def _compare_rows(capturer, carry, device, host) -> None:
    """``verify``: count the rows of the first queued copy that the capturer host
    buffer and the store do not both hold. That copy was made in place, and so
    were the copies queued after it: a slot one of those wrote holds its rows,
    and is left to it."""
    counters = _counters
    later = [
        item[2] for item in itertools.islice(_queue, 1, None) if item[0] is capturer
    ]
    if later:
        last = ~torch.isin(device, torch.cat(later))
        counters.skip_rows += device.numel() - int(last.sum())
        device, host = device[last], host[last]
    differs = capturer.host_cache.buffer[device] != carry.store[host]
    counters.cmp_rows += device.numel()
    counters.diff_rows += int(differs.flatten(1).any(dim=1).sum())


def settle_in_loop(has_batch: bool) -> None:
    """The settle of the overlap event loop, once the iteration has launched its
    forward if it has a batch: the copies run while the GPU does."""
    if not _defer_load:
        return
    if not _guard_only:
        settle("loop")
    counters = _counters
    if has_batch or counters.loads == counters.idle_loads:
        return
    now = time.time()
    if counters.idle_at is None or now - counters.idle_at >= _IDLE_LINE_SECONDS:
        _log_counters(idle=True, now=now)


def _tp_rank() -> int:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank


def _log_counters(idle: bool, now: float) -> None:
    """One line of numbers: at 1, 2, 4, ... and every 1024 queued loads, and when
    the loop is idle with loads queued since the last idle line."""
    counters = _counters
    if idle:
        counters.idle_loads, counters.idle_at = counters.loads, now
    fields = [
        f"tp_rank={_tp_rank()}",
        f"t={now:.3f}",
        f"idle={int(idle)}",
        f"loads={counters.loads}",
        f"rows={counters.rows}",
        f"items={counters.items}",
        f"landed_rows={counters.landed_rows}",
        f"pending_rows={sum(item[4] for item in _queue)}",
        f"dropped={counters.dropped + len(_dropped)}",
        f"reentry={counters.reentry}",
        f"foreign={counters.foreign}",
    ]
    for site, (enter, nonempty, rows, seconds) in counters.sites.items():
        fields += [
            f"{site}_enter={enter}",
            f"{site}_nonempty={nonempty}",
            f"{site}_rows={rows}",
            f"{site}_sec={seconds:.6f}",
        ]
    if _verify:
        fields += [
            f"cmp_rows={counters.cmp_rows}",
            f"diff_rows={counters.diff_rows}",
            f"skip_rows={counters.skip_rows}",
        ]
    if not counters.lines:
        names = [
            "".join(c if c.isalnum() or c in "-_.()" else "_" for c in thread.name)
            for thread in threading.enumerate()
        ]
        fields += [
            f"py={sys.version_info[0]}.{sys.version_info[1]}",
            f"threads={len(names)}",
            f"thread_names={','.join(names)}",
        ]
    logger.info("HiCache carry deferred loads: %s", " ".join(fields))
    counters.lines += 1


def log_route_digest(rid: str, rows: np.ndarray) -> None:
    """For checks only: one line with a digest of the routing rows returned for a
    finished request, to compare between the TP ranks. It reads nothing else."""
    if not _route_digest:
        return
    digest = hashlib.blake2b(repr(rows.shape).encode(), digest_size=8)
    digest.update(rows.tobytes())
    logger.info(
        "HiCache carry route digest: tp_rank=%d rows=%d digest=%s rid=%s",
        _tp_rank(),
        rows.shape[0],
        digest.hexdigest(),
        rid,
    )


def _protect_loaded(plans: list) -> None:
    """Keep the rows a load just wrote from the captures still in flight."""
    global _loads, _kept_loads
    # Every capturer is indexed by the same device slots.
    device = plans[0][2]
    stamps = _stamps(max(plan[0].host_cache.buffer.shape[0] for plan in plans))
    stamps[device] = _loads + 1
    if not _reloads and not _awaits_deferred_backup(stamps, _loads + 1):
        _loads += 1
        return
    # A deferred backup waits for the row a capture in flight writes to one of
    # these slots, or an earlier load is still to be written again. Let the
    # captures write the slots, and write the loaded rows again after them, in
    # load order. The host rows can be reused before then, so keep a copy.
    stamps[device] = 0
    deferral_id = next(_deferral_ids)
    _reloads[deferral_id] = [
        (capturer, device, carry.store[host]) for capturer, carry, device, host in plans
    ]
    _wait_for_outstanding(deferral_id)
    _kept_loads += 1
    if _kept_loads & (_kept_loads - 1) == 0:
        logger.info(
            "HiCache carry: a load-back kept a copy of its rows to write again "
            "after the captures in flight (%d such load-backs so far, %d stamped "
            "their slots instead).",
            _kept_loads,
            _loads,
        )


def _stamps(num_rows: int) -> torch.Tensor:
    global _loaded_at
    if _loaded_at is None or _loaded_at.numel() < num_rows:
        stamps = torch.zeros(num_rows, dtype=torch.int64)
        if _loaded_at is not None:
            stamps[: _loaded_at.numel()].copy_(_loaded_at)
        _loaded_at = stamps
    return _loaded_at


def _awaits_deferred_backup(stamps: torch.Tensor, stamp: int) -> bool:
    """Whether a deferred backup still to copy reads a slot stamped ``stamp``."""
    return any(
        bool((stamps[device] == stamp).any())
        for entries in _deferred.values()
        for _, device, _ in entries
    )


def loaded_since(output_id: int, out_cache_loc: torch.Tensor) -> Optional[torch.Tensor]:
    """Which of ``out_cache_loc`` a load has written since the capture output
    ``output_id`` was created, or None when it wrote none of them.

    Such a slot was freed while the forward that writes it was in flight and now
    holds the rows of the request that loaded it, so the capture must skip it.
    """
    global _skipping_outputs, _skipped_slots
    started = _outstanding.get(output_id)
    if started is None or started == _loads or _loaded_at is None:
        return None
    loaded = _loaded_at[out_cache_loc] > started
    skipped = int(loaded.sum())
    if not skipped:
        return None
    _skipping_outputs += 1
    _skipped_slots += skipped
    if _skipping_outputs & (_skipping_outputs - 1) == 0:
        logger.info(
            "HiCache carry: a capture output skipped %d of its %d slots, loaded "
            "back while it was in flight (%d such outputs and %d slots so far, "
            "%d load-backs stamped).",
            skipped,
            out_cache_loc.numel(),
            _skipping_outputs,
            _skipped_slots,
            _loads,
        )
    return loaded


def _never_backed_up(capturer) -> RuntimeError:
    return RuntimeError(
        f"HiCache is loading {capturer.host_cache.name} rows that were never "
        "backed up; they would return another request's routing"
    )


def _hicache_enabled(tree_cache) -> bool:
    return getattr(tree_cache, "cache_controller", None) is not None


def capture_enabled() -> bool:
    """Whether a routing capturer runs; every rank has one, but only the ranks in
    ``_capturers()`` keep its rows."""
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    return (
        get_global_experts_capturer() is not None
        or get_global_indexer_capturer() is not None
    )


def finished_checkpoint_len(req, tree_cache, owned_kv_len: int) -> int:
    """Length of a finished request's record whose captured rows are final.

    Overlap scheduling forwards the stop token once more (the overshoot tick)
    and commits its KV slot at allocation, before that forward's routing is
    written. Checkpointing the slot would back up its unwritten row with the
    page and mark it valid, so a later load from host restores a zero row.
    Every token before the stop token has its routing final once the batch
    that sampled the stop token is processed.
    """
    if not req.finished() or not _hicache_enabled(tree_cache) or not capture_enabled():
        return owned_kv_len
    return min(
        owned_kv_len, len(req.origin_input_ids) + len(req.output_ids_through_stop) - 1
    )


def register_output() -> int:
    """Called when a capture output with a host cache is created ahead of its D2H copy."""
    output_id = next(_output_ids)
    _outstanding[output_id] = _loads
    return output_id


def track_output(output, output_id: int) -> None:
    """Release ``output_id`` if ``output`` is garbage-collected while it still holds it.

    Every path that drops an output should finalize or release it; this keeps a
    missed one from holding every later deferral (and its host rows) forever.
    """
    untrack_output(output_id)
    _tracked[output_id] = weakref.finalize(output, _release_dropped, output_id)


def untrack_output(output_id: int) -> None:
    finalizer = _tracked.pop(output_id, None)
    if finalizer is not None:
        finalizer.detach()


def _release_dropped(output_id: int) -> None:
    _tracked.pop(output_id, None)
    if output_id in _outstanding:
        logger.warning(
            "HiCache carry: capture output %d was dropped without finalize()",
            output_id,
        )
        if _defer_load:
            # This runs on any thread and inside any call of this module, so it
            # touches no rows and no bookkeeping: the next ``settle`` releases it.
            _dropped.append(output_id)
        else:
            release_output(output_id)


def release_output(output_id: int) -> None:
    """Called once a capture output's rows are in the capturer host buffer, or
    once it is dropped and will write none."""
    if not output_id:
        return
    settle("release_output")
    _release(output_id)


def _release(output_id: int) -> None:
    _outstanding.pop(output_id, None)
    # In order, so the latest load into a slot is the last one written again.
    for deferral_id in sorted(_waiters.pop(output_id, ())):
        waiting = _waiting.get(deferral_id)
        if waiting is None:
            continue
        waiting.discard(output_id)
        if not waiting:
            del _waiting[deferral_id]
            _resolve(deferral_id)


def _resolve(deferral_id: int) -> None:
    for capturer, device, host in _deferred.pop(deferral_id, ()):
        carry = capturer._hicache_carry
        owned = carry.owner[host] == deferral_id
        if not owned.any():
            continue
        device, host = device[owned], host[owned]
        _copy_rows(capturer.host_cache.buffer, device, carry.store, host)
        carry.owner[host] = 0
        carry.valid[host] = True
    for capturer, device, rows in _reloads.pop(deferral_id, ()):
        capturer.host_cache.buffer[device] = rows


def _wait_for_outstanding(deferral_id: int) -> None:
    _waiting[deferral_id] = set(_outstanding)
    for output_id in _outstanding:
        _waiters.setdefault(output_id, set()).add(deferral_id)


@contextlib.contextmanager
def deferring_inflight(req, tree_cache, get_req_to_token_pool) -> Iterator[None]:
    """Defer carry backups of ``req``'s rows while capture outputs are in flight.

    A no-op without HiCache: nothing is backed up, and reading the request's
    slots would be a device-to-host sync on every chunk.
    """
    global _active
    if _dropped:
        settle("dropped")
    if not _outstanding or not _hicache_enabled(tree_cache) or not _capturers():
        yield
        return
    pool = get_req_to_token_pool()
    slots = pool.req_to_token[req.kv.req_pool_idx, : req.extend_end].to(
        "cpu", torch.int64
    )
    deferral_id = next(_deferral_ids)
    previous, _active = _active, (deferral_id, slots)
    row_loads = _row_loads
    try:
        yield
    finally:
        _active = previous
        if _dropped:
            settle("dropped")
        if deferral_id in _deferred:
            if _outstanding or _row_loads != row_loads:
                # Also after a load inside the block, which can have replaced
                # the rows the outputs wrote: with no output left to wait for,
                # the host rows stay invalid and a load of them raises.
                _wait_for_outstanding(deferral_id)
            else:
                # Every output in flight ended inside the block: copy now.
                if _defer_load and _queue:
                    # The block's backup made the queued copies and no load ran
                    # inside the block, so none can be queued here. One that
                    # was would still have to write rows that are read here.
                    raise RuntimeError(
                        "HiCache carry stash is about to copy its backup with "
                        f"{len(_queue)} load row copies still queued"
                    )
                _resolve(deferral_id)


def on_flush_cache() -> None:
    """Invalidate every carried row: a flush drops the host KV they went with."""
    settle("on_flush_cache")
    for capturer in _capturers():
        carry = getattr(capturer, "_hicache_carry", None)
        if carry is not None:
            carry.valid.zero_()
            carry.owner.zero_()


def reset() -> None:
    """Forget in-flight bookkeeping, e.g. when the capturers are destroyed."""
    global _active, _loaded_at
    # No queued copy outlives the capturers it writes.
    settle("reset")
    while _dropped:
        _dropped.popleft()
        _counters.dropped += 1
    for finalizer in list(_tracked.values()):
        finalizer.detach()
    _tracked.clear()
    _outstanding.clear()
    _waiting.clear()
    _waiters.clear()
    _deferred.clear()
    _reloads.clear()
    _active = None
    # The next capturers can hold another number of rows. ``_loads`` stays.
    _loaded_at = None
