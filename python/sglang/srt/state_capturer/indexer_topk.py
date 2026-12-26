import atexit
import ctypes
import logging
import mmap
import os
import shutil
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Sequence

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_num_indexer_layers,
    is_deepseek_v4,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import (
    get_exec,
    get_resources,
    get_schedule,
    is_scheduler_io_rank,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)
from sglang.srt.state_capturer import hicache_carry
from sglang.srt.state_capturer.base import (
    _GB,
    BaseHostCache,
    BaseTopkCapturer,
    TopkCaptureOutput,
)
from sglang.srt.state_capturer.indexer_topk_codec import (
    ZSTD,
    decode_indexer_topk,
    is_zstd_indexer_topk,
    load_ef_unpack,
    load_sgit_encode_chunk,
    native_encode_enabled,
)
from sglang.srt.state_capturer.routed_experts_forcing import forces_indexer_topk
from sglang.srt.state_capturer.routed_experts_store import FileRows
from sglang.srt.utils.rl_overhead_timing import timed

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

_FALLOC_FL_KEEP_SIZE = 0x01
_FALLOC_FL_PUNCH_HOLE = 0x02
_DEFAULT_NVME_EVICT_BYTES = 2 * _GB
# Rows gathered at a time: 44 MiB of packed rows for eight layers.
_GATHER_ROWS = 8192
_HOLD_LOG_INTERVAL_SECS = 60
# Set to 1, a run of at least ``_MIN_RUN_ROWS`` consecutive slots is written
# and held with file I/O, which copies the run at once; the mapping takes a
# fault on every page of it. The file and the held files keep the same bytes.
RUN_IO_ENV = "SGLANG_INDEXER_NVME_RUN_IO"
_MIN_RUN_ROWS = 16
# Set to 1, a finished request whose commit just held the rows it returns takes
# them from a mapping of the held file, in place of a second copy of them out
# of the cache.
MAP_HELD_ENV = "SGLANG_INDEXER_NVME_MAP_HELD"
# Set to 1, a decode forward converts the top-k of the index layers of a
# compress ratio to positions at once, at the last of them, in place of once a
# layer: one sort of the page table for the ratio. The rows are the same.
GROUP_DECODE_ENV = "SGLANG_INDEXER_GROUP_DECODE_CONVERSION"
# Set to 1 with it, the forward converts every layer on its own as well and
# counts, on the device, the elements the two conversions differ in: a
# diagnostic, logged from time to time.
CHECK_GROUP_DECODE_ENV = "SGLANG_INDEXER_CHECK_GROUP_DECODE_CONVERSION"
# Set to 1, the scheduler does not wait for the flush of an eviction, which a
# thread runs, and the eviction drops only the blocks of the file that no row
# was written to or read from in the last two rounds, or, where pages are not
# of ``_RANGE_DROP_PAGE_BYTES`` bytes, the file in a round with such a block;
# a write that fills ``SGLANG_INDEXER_NVME_EVICT_BYTES`` while the thread runs
# leaves the round to a later write. The rows are the same: dropping a page
# changes no byte of the file. A cache that carries rows for HiCache, which
# copies rows to and from the buffer itself, evicts as it does without the
# switch.
BACKGROUND_EVICT_ENV = "SGLANG_INDEXER_NVME_BACKGROUND_EVICT"
# A multiple of the page size.
_EVICT_BLOCK_BYTES = 2 * 1024 * 1024
# The page size at which the thread drops the cold blocks, range by range. At
# any other, a round with a cold block drops the file in one call, as the
# eviction without the switch does: a call for a part of a file can leave the
# pages of a folio that reaches past the part.
_RANGE_DROP_PAGE_BYTES = 4096
# How long ``destroy`` waits for the thread.
_EVICT_JOIN_SECS = 30
_EVICTOR_OPS = ("evict_thread", "evict_wait")
_LIBC_FALLOCATE = None


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def run_io_enabled() -> bool:
    return _env_enabled(RUN_IO_ENV)


def map_held_enabled() -> bool:
    return _env_enabled(MAP_HELD_ENV)


def group_decode_enabled() -> bool:
    return _env_enabled(GROUP_DECODE_ENV)


def check_group_decode_enabled() -> bool:
    return _env_enabled(CHECK_GROUP_DECODE_ENV)


def background_evict_enabled() -> bool:
    return _env_enabled(BACKGROUND_EVICT_ENV)


def _block_ranges(blocks: np.ndarray, nbytes: int) -> list[tuple[int, int]]:
    """``(offset, length)`` of each run of consecutive blocks of the ascending
    ``blocks`` of a file of ``nbytes``."""
    if blocks.size == 0:
        return []
    cuts = np.flatnonzero(blocks[1:] - blocks[:-1] != 1) + 1
    firsts = blocks[np.concatenate(([0], cuts))] * _EVICT_BLOCK_BYTES
    ends = (blocks[np.concatenate((cuts, [blocks.size])) - 1] + 1) * _EVICT_BLOCK_BYTES
    ends = np.minimum(ends, nbytes)
    return list(zip(firsts.tolist(), (ends - firsts).tolist()))


def _long_runs(slots: np.ndarray, num_slots: int) -> list[tuple[int, int]]:
    """``[begin, end)`` in ``slots`` of each run of at least ``_MIN_RUN_ROWS``
    consecutive slots of a cache of ``num_slots``."""
    if slots.ndim != 1 or slots.size < _MIN_RUN_ROWS:
        return []
    consecutive = slots[1:] - slots[:-1] == 1
    # A decode forward's slots, one of each request: no run to look for.
    if np.count_nonzero(consecutive) < _MIN_RUN_ROWS - 1:
        return []
    cuts = np.flatnonzero(~consecutive) + 1
    begins = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [slots.size]))
    long = (
        (ends - begins >= _MIN_RUN_ROWS)
        & (slots[begins] >= 0)
        & (slots[ends - 1] < num_slots)
    )
    return list(zip(begins[long].tolist(), ends[long].tolist()))


def _lists_slots(slots: torch.Tensor) -> bool:
    """Whether ``slots`` names its slots one by one, not with a mask."""
    return (
        slots.ndim == 1
        and slots.dtype in (torch.int32, torch.int64)
        and slots.device.type == "cpu"
    )


def _pwrite_all(fd: int, data: np.ndarray, offset: int) -> None:
    view = memoryview(np.ascontiguousarray(data)).cast("B")
    while view:
        written = os.pwrite(fd, view, offset)
        view = view[written:]
        offset += written


def _get_libc_fallocate():
    global _LIBC_FALLOCATE
    if _LIBC_FALLOCATE is False:
        return None
    if _LIBC_FALLOCATE is not None:
        return _LIBC_FALLOCATE
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.fallocate
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_int
        _LIBC_FALLOCATE = fn
        return fn
    except (AttributeError, OSError):
        _LIBC_FALLOCATE = False
        return None


def _proc_kb(path: str, *names: str) -> list[Optional[int]]:
    """The kB the ``/proc`` file ``path`` lists for each of ``names``; None for
    one it does not list."""
    found = {}
    try:
        with open(path) as f:
            for line in f:
                name, _, rest = line.partition(":")
                if name in names:
                    found[name] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return [found.get(name) for name in names]


def _punch_hole_keep_size(fd: int, nbytes: int) -> None:
    if fd < 0 or nbytes <= 0:
        return
    fn = _get_libc_fallocate()
    if fn is None:
        return
    fn(fd, _FALLOC_FL_PUNCH_HOLE | _FALLOC_FL_KEEP_SIZE, 0, nbytes)


class HeldIndexerRows:
    """Rows ``[start, end)`` a request captured before its retracts, as the host
    cache stores them: one file per retract, removed with the request.
    """

    def __init__(self, start: int):
        self.start = start
        self.end = start
        # (first row, file) of each retract's rows.
        self._files: list[tuple[int, str]] = []
        weakref.finalize(self, _remove_files, self._files)

    def extend(self, path: str, num_rows: int) -> None:
        self._files.append((self.end, path))
        self.end += num_rows

    def spans(self, start: int, stop: int) -> Iterator[tuple[str, int, int]]:
        """``(file, offset, count)`` of the rows ``[start, stop)``, in order."""
        ends = [first for first, _ in self._files[1:]] + [self.end]
        for (first, path), end in zip(self._files, ends):
            lo, hi = max(start, first), min(stop, end)
            if lo < hi:
                yield path, lo - first, hi - lo


def _remove_files(files: list[tuple[int, str]]) -> None:
    for _, path in files:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass  # Its directory went first, when the cache was destroyed.


class NvmeMmapHostCache(BaseHostCache):
    """Sparse NVMe file-backed mmap host cache for large indexer top-k pools.

    Unlike BaseHostCache, indexer_topk rows are only indexed on CPU and can span
    hundreds of GiB of virtual KV token slots (e.g. >800 GiB on DeepSeek-V4.1
    hybrid SWA pools). Backing the table with an unpinned sparse file on
    node-local NVMe keeps startup allocation at 0 bytes RSS / 0 disk blocks,
    evicts clean page-cache pages periodically so host RSS stays bounded by a
    few GiB, and punches holes on flush_cache() to release NVMe blocks between
    RL rollout steps.
    """

    def __init__(
        self,
        num_tokens: int,
        num_layers: int,
        topk_size: int,
        name: str,
        dtype: torch.dtype = torch.int32,
        cache_dir: Optional[str] = None,
        evict_interval_bytes: Optional[int] = None,
        background_evict: Optional[bool] = None,
    ):
        self.num_tokens = num_tokens
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._destroyed = False
        # The caches of ``carry_rows``, which follow this one's evictions and flushes.
        self._carries: list[NvmeMmapHostCache] = []
        self._held_dir: Optional[str] = None
        self._num_held_files = 0
        self._num_held_rows = 0
        self._hold_secs = 0.0
        self._hold_logged_at = 0.0
        # Seconds and calls of the other reads and writes of the file.
        self._op_secs = dict.fromkeys(
            ("write_rows", "evict_page_cache", "read_rows", "read_held_rows"), 0.0
        )
        self._op_calls = dict.fromkeys(self._op_secs, 0)
        # The longest call of each, and of ``hold_rows``, since they were logged.
        self._op_longest = dict.fromkeys((*self._op_secs, "hold_rows"), 0.0)
        self._ops_logged_at = time.monotonic()
        self._fd = -1
        self._mm: Optional[mmap.mmap] = None
        self._run_io = run_io_enabled()
        self.maps_held = map_held_enabled()
        self._map_held_failed = False
        self._background_evict = (
            background_evict_enabled() if background_evict is None else background_evict
        )
        # The thread of the round under way or just over, the seconds it took,
        # and what it raised, which stays: the file may not be on disk.
        self._evictor: Optional[threading.Thread] = None
        self._evictor_secs = 0.0
        self._evict_error: Optional[Exception] = None
        self._written_bytes_since_evict = 0
        self._evict_interval_bytes = (
            evict_interval_bytes
            if evict_interval_bytes is not None
            else int(
                os.environ.get(
                    "SGLANG_INDEXER_NVME_EVICT_BYTES", str(_DEFAULT_NVME_EVICT_BYTES)
                )
            )
        )
        root = Path(
            cache_dir
            or os.environ.get(
                "SGLANG_INDEXER_NVME_CACHE_DIR", "/var/tmp/sglang-indexer-cache"
            )
        )
        root.mkdir(parents=True, exist_ok=True)
        self._path = root / f"{name}_{os.getpid()}_{id(self):x}.mmap"

        elem_size = torch.empty((), dtype=dtype).element_size()
        self._nbytes = int(num_tokens) * int(num_layers) * int(topk_size) * elem_size
        if self._nbytes > 0:
            self._fd = os.open(
                str(self._path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600
            )
            os.ftruncate(self._fd, self._nbytes)
            self._mm = mmap.mmap(
                self._fd,
                self._nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self.buffer: Optional[torch.Tensor] = torch.frombuffer(
                self._mm, dtype=dtype
            ).view(num_tokens, num_layers, topk_size)
        else:
            self.buffer = torch.empty(
                (num_tokens, num_layers, topk_size), dtype=dtype, device="cpu"
            )
            self._background_evict = False
        if self._background_evict:
            for op in _EVICTOR_OPS:
                self._op_secs[op] = 0.0
                self._op_calls[op] = 0
                self._op_longest[op] = 0.0
            # Per block of the file, the last round a row in it was written or
            # read; 0 for a block with no page known to be in the page cache.
            self._block_round = np.zeros(
                -(-self._nbytes // _EVICT_BLOCK_BYTES), dtype=np.int32
            )
            self._round = 1
            self._cold_ranges = 0
            self._cold_bytes = 0
            self._drops_file = mmap.PAGESIZE != _RANGE_DROP_PAGE_BYTES

        self_ref = weakref.ref(self)
        atexit.register(lambda: (obj := self_ref()) is not None and obj.destroy())
        logger.info(
            "NvmeMmapHostCache[%s] mapped sparse NVMe file %s: shape=(%d, %d, %d), "
            "virtual_size=%.2f GB, initial_disk_bytes=0",
            self.name,
            self._path,
            num_tokens,
            num_layers,
            topk_size,
            self._nbytes / _GB,
        )
        if self._run_io:
            logger.info(
                "NvmeMmapHostCache[%s] writes and holds runs of %d or more "
                "consecutive slots with file I/O",
                self.name,
                _MIN_RUN_ROWS,
            )
        if self.maps_held:
            logger.info(
                "NvmeMmapHostCache[%s] returns the rows a commit held from a "
                "mapping of their file",
                self.name,
            )
        if self._background_evict and self._drops_file:
            logger.info(
                "NvmeMmapHostCache[%s] flushes in a thread, on Linux %s, and "
                "drops the file, of pages of %d bytes, in a round with a block "
                "of %d bytes untouched for two rounds",
                self.name,
                os.uname().release,
                mmap.PAGESIZE,
                _EVICT_BLOCK_BYTES,
            )
        elif self._background_evict:
            logger.info(
                "NvmeMmapHostCache[%s] flushes in a thread, on Linux %s, and "
                "drops the blocks of %d bytes untouched for two rounds",
                self.name,
                os.uname().release,
                _EVICT_BLOCK_BYTES,
            )

    def _count_op(self, op: str, started: float) -> None:
        """Count a call of ``op`` that began at ``started``, and log the counts
        from time to time: these calls run between the engine's forwards."""
        now = time.monotonic()
        self._op_secs[op] += now - started
        self._op_calls[op] += 1
        self._op_longest[op] = max(self._op_longest[op], now - started)
        if now - self._ops_logged_at >= _HOLD_LOG_INTERVAL_SECS:
            self._ops_logged_at = now
            logger.info(
                "NvmeMmapHostCache[%s] has spent %s",
                self.name,
                ", ".join(
                    f"{secs:.1f} s in {self._op_calls[op]} {op}"
                    for op, secs in self._op_secs.items()
                ),
            )
            # A call that stalls the engine does not show in the totals. The
            # dirty pages are the machine's: a write waits once they pile up.
            # The mapped pages are the scheduler's, of this file and its others.
            dirty, writeback = _proc_kb("/proc/meminfo", "Dirty", "Writeback")
            (mapped,) = _proc_kb("/proc/self/status", "RssFile")
            logger.info(
                "NvmeMmapHostCache[%s] longest calls since the last report: "
                "%s; Dirty %s kB, Writeback %s kB, RssFile %s kB",
                self.name,
                ", ".join(
                    f"{secs:.3f} s {op}" for op, secs in self._op_longest.items()
                ),
                dirty,
                writeback,
                mapped,
            )
            self._op_longest = dict.fromkeys(self._op_longest, 0.0)
            if self._background_evict:
                logger.info(
                    "NvmeMmapHostCache[%s] has unmapped %d ranges of blocks, "
                    "%.2f GB, for its thread to drop in %d rounds",
                    self.name,
                    self._cold_ranges,
                    self._cold_bytes / _GB,
                    self._round - 1,
                )

    # HiCache's host pool holds more slots than the device pool, and this cache
    # is on disk because a row per device slot does not fit host memory.
    carry_in_host_memory = False

    def carry_rows(self, num_rows: int) -> torch.Tensor:
        if self._background_evict:
            # HiCache copies rows to and from the buffers itself: the rounds
            # would not see their blocks, which would stay in the page cache.
            self._drain_evictor()
            self._raise_evict_error()
            self._background_evict = False
            for counts in (self._op_secs, self._op_calls, self._op_longest):
                for op in _EVICTOR_OPS:
                    del counts[op]
            logger.info(
                "NvmeMmapHostCache[%s] carries rows for HiCache, and evicts in "
                "the scheduler as without %s",
                self.name,
                BACKGROUND_EVICT_ENV,
            )
        carry = NvmeMmapHostCache(
            num_rows,
            self.num_layers,
            self.topk_size,
            f"{self.name}_hicache",
            dtype=self.buffer.dtype,
            cache_dir=str(self._path.parent),
            evict_interval_bytes=self._evict_interval_bytes,
            # Its rows come and go past ``write_rows`` as well, and it evicts
            # and flushes when this cache does.
            background_evict=False,
        )
        self._carries.append(carry)
        return carry.buffer

    @timed(lambda self: f"capture.write_rows.{self.name}")
    def write_rows(self, out_cache_loc: torch.Tensor, topk: torch.Tensor) -> None:
        if self.buffer is None or out_cache_loc.numel() == 0:
            return
        if self._background_evict:
            self._raise_evict_error()
        started = time.monotonic()
        if not self._write_runs(out_cache_loc, topk):
            self.buffer[out_cache_loc] = topk
        if self._background_evict:
            self._touch(out_cache_loc)
        self._count_op("write_rows", started)
        self._written_bytes_since_evict += topk.numel() * topk.element_size()
        if (
            self._evict_interval_bytes > 0
            and self._written_bytes_since_evict >= self._evict_interval_bytes
        ):
            self.evict_page_cache()

    def _write_runs(self, slots: torch.Tensor, rows: torch.Tensor) -> bool:
        """Write the rows of the long runs of ``slots`` to the file, whose pages
        the mapping shares, and the other rows through the mapping; False, with
        nothing written, if there is no such run, the rows are not the file's
        bytes as they are, or the order of the writes shows in the result."""
        if (
            not self._run_io
            or self._fd < 0
            or not _lists_slots(slots)
            or rows.dtype != self.buffer.dtype
            or rows.shape != (slots.numel(), *self.buffer.shape[1:])
            or rows.device.type != "cpu"
        ):
            return False
        slots_np = slots.numpy()
        num_slots = self.num_tokens
        runs = _long_runs(slots_np, num_slots)
        if not runs:
            return False
        rest = np.ones(slots_np.size, dtype=bool)
        for begin, end in runs:
            rest[begin:end] = False
        if rest.any():
            others = slots_np[rest]
            # The mapping takes all of a call that it raises on part way, and of
            # one that writes a slot of a run again, where the later row stays.
            if others.min() < -num_slots or others.max() >= num_slots:
                return False
            others = np.where(others < 0, others + num_slots, others)
            firsts = np.array([int(slots_np[begin]) for begin, _ in runs])
            order = np.argsort(firsts)
            firsts = firsts[order]
            lasts = firsts + np.array([end - begin for begin, end in runs])[order]
            # Of the runs that start at or before a slot, the furthest end.
            lasts = np.maximum.accumulate(lasts)
            run = np.searchsorted(firsts, others, side="right") - 1
            if np.any((run >= 0) & (others < lasts[run])):
                return False
            keep = torch.from_numpy(rest)
            self.buffer[slots[keep]] = rows[keep]
        rows_np = rows.numpy()
        row_bytes = self._nbytes // self.num_tokens
        for begin, end in runs:
            _pwrite_all(self._fd, rows_np[begin:end], int(slots_np[begin]) * row_bytes)
        return True

    def _hold_runs(self, f, cache_pool_idx: torch.Tensor) -> None:
        """Write the rows of ``cache_pool_idx`` to ``f`` in order: a long run
        from the mapping as it is, and the rows between runs gathered."""
        runs = []
        if self._run_io and self._fd >= 0 and _lists_slots(cache_pool_idx):
            runs = _long_runs(cache_pool_idx.numpy(), self.num_tokens)
        done = 0
        for begin, end in runs:
            self._hold_gathered(f, cache_pool_idx[done:begin])
            first = int(cache_pool_idx[begin])
            f.write(self.buffer[first : first + end - begin].numpy())
            done = end
        self._hold_gathered(f, cache_pool_idx[done:])

    def _hold_gathered(self, f, cache_pool_idx: torch.Tensor) -> None:
        for start in range(0, cache_pool_idx.numel(), _GATHER_ROWS):
            span = cache_pool_idx[start : start + _GATHER_ROWS]
            f.write(self.buffer.index_select(0, span).numpy())

    def read_rows(self, cache_pool_idx: torch.Tensor) -> torch.Tensor:
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        if self._background_evict:
            self._raise_evict_error()
        started = time.monotonic()
        out = self.buffer.index_select(0, cache_pool_idx)
        if self._background_evict:
            self._touch(cache_pool_idx)
        self._count_op("read_rows", started)
        return out

    def hold_rows(self, cache_pool_idx: torch.Tensor) -> str:
        """Copy the stored rows of ``cache_pool_idx`` to a file of their own, next
        to the cache's, and return it; the caller removes the file.

        The file is written here and never again: ``map_held_rows`` maps it,
        and a mapping shows a later write to its file and faults past a
        truncation of it."""
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        if self._background_evict:
            self._raise_evict_error()
        if self._held_dir is None:
            self._held_dir = tempfile.mkdtemp(
                prefix=f"{self._path.stem}_held_", dir=self._path.parent
            )
        self._num_held_files += 1
        path = os.path.join(self._held_dir, f"{self._num_held_files}.rows")
        started = time.monotonic()
        with open(path, "wb") as f:
            self._hold_runs(f, cache_pool_idx)
        if self._background_evict:
            self._touch(cache_pool_idx)
        # The copy runs in the scheduler, once per retracted request and, with
        # routed-experts forcing, once per finished request of a session.
        now = time.monotonic()
        self._num_held_rows += cache_pool_idx.numel()
        self._hold_secs += now - started
        self._op_longest["hold_rows"] = max(
            self._op_longest["hold_rows"], now - started
        )
        if now - self._hold_logged_at >= _HOLD_LOG_INTERVAL_SECS:
            self._hold_logged_at = now
            logger.info(
                "NvmeMmapHostCache[%s] has held %d rows (%.2f GB) in %d files, "
                "in %.1f s",
                self.name,
                self._num_held_rows,
                self._num_held_rows * (self._nbytes // max(self.num_tokens, 1)) / _GB,
                self._num_held_files,
                self._hold_secs,
            )
        return path

    def read_held_rows(
        self, path: str, offset: int, count: int, out: torch.Tensor
    ) -> None:
        """Read rows ``[offset, offset + count)`` of a ``hold_rows`` file into
        ``out``, as ``read_rows`` returns them."""
        started = time.monotonic()
        row_bytes = self.num_layers * self.topk_size * out.element_size()
        with open(path, "rb") as f:
            f.seek(offset * row_bytes)
            if f.readinto(out[:count].numpy()) != count * row_bytes:
                raise ValueError(f"{path} holds fewer than {offset + count} rows")
        self._count_op("read_held_rows", started)

    def map_held_rows(
        self, path: str, offset: int, count: int
    ) -> Optional[torch.Tensor]:
        """Rows ``[offset, offset + count)`` of a ``hold_rows`` file as
        ``read_rows`` returns them, without a copy: a private mapping of the
        file, which keeps its rows after the file is removed and is unmapped
        with the last reference to the tensor. None if the file cannot be
        mapped or holds fewer rows."""
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        try:
            rows = torch.from_file(
                path,
                shared=False,
                size=(offset + count) * self.num_layers * self.topk_size,
                dtype=self.buffer.dtype,
            )
        except RuntimeError as error:
            if not self._map_held_failed:
                self._map_held_failed = True
                logger.warning(
                    "NvmeMmapHostCache[%s] could not map held rows, and copies "
                    "them out of the cache instead: %s",
                    self.name,
                    error,
                )
            return None
        return rows.view(-1, self.num_layers, self.topk_size)[offset:]

    def _touch(self, slots: torch.Tensor) -> None:
        """Note the blocks of the rows of ``slots``, just written or read, as in
        the page cache this round; every block, if ``slots`` is a mask."""
        if not _lists_slots(slots):
            self._block_round[:] = self._round
            return
        row_bytes = self._nbytes // self.num_tokens
        first = slots.numpy().astype(np.int64)
        # A negative slot counts from the end, as the buffer takes it.
        first = np.where(first < 0, first + self.num_tokens, first) * row_bytes
        # The block of a row's first byte, of each block further, and of its
        # last byte: a row shorter than a block is in one block or two.
        for offset in (*range(0, row_bytes, _EVICT_BLOCK_BYTES), row_bytes - 1):
            self._block_round[(first + offset) // _EVICT_BLOCK_BYTES] = self._round

    def _cold_blocks(self) -> np.ndarray:
        """The blocks last touched two rounds ago or earlier, ascending."""
        return np.flatnonzero(
            (self._block_round > 0) & (self._block_round <= self._round - 2)
        )

    def _raise_evict_error(self) -> None:
        if self._evict_error is not None:
            raise self._evict_error

    def _drain_evictor(self, timeout: Optional[float] = None) -> bool:
        """Wait for the thread of the round under way, if there is one, and
        count it; False if it still runs after ``timeout`` seconds."""
        if self._evictor is None:
            return True
        if self._evictor.is_alive():
            started = time.monotonic()
            self._evictor.join(timeout)
            self._count_op("evict_wait", started)
            if self._evictor.is_alive():
                return False
        self._evictor = None
        self._op_secs["evict_thread"] += self._evictor_secs
        self._op_calls["evict_thread"] += 1
        self._op_longest["evict_thread"] = max(
            self._op_longest["evict_thread"], self._evictor_secs
        )
        return True

    def _evict_in_background(self) -> bool:
        """Start a round: unmap the cold blocks, and leave it to a thread to
        flush the file and free their pages. With the thread of the last round
        still running, do nothing, and leave the bytes written to start the
        round at a later write. False if no thread starts."""
        if self._evictor is not None and self._evictor.is_alive():
            return True
        started = time.monotonic()
        self._drain_evictor()
        self._raise_evict_error()
        cold = self._cold_blocks()
        ranges = _block_ranges(cold, self._nbytes)
        # Here and not in the thread, and before it frees the pages: no other
        # thread then writes through the mapping while its pages are unmapped,
        # as when the scheduler evicts.
        for offset, length in ranges:
            self._mm.madvise(mmap.MADV_DONTNEED, offset, length)
        # What the thread frees: the cold blocks, or the file they are in.
        drops = [(0, self._nbytes)] if ranges and self._drops_file else ranges
        evictor = threading.Thread(
            target=self._flush_and_drop,
            args=(self._fd, drops),
            name=f"{self.name}-evictor",
            daemon=True,
        )
        try:
            evictor.start()
        except RuntimeError:
            # The scheduler evicts as without the switch: every page goes.
            self._block_round[:] = 0
            return False
        self._evictor = evictor
        self._written_bytes_since_evict = 0
        self._block_round[cold] = 0
        self._round += 1
        self._cold_ranges += len(ranges)
        self._cold_bytes += sum(length for _, length in ranges)
        self._count_op("evict_page_cache", started)
        return True

    def _flush_and_drop(self, fd: int, ranges: list[tuple[int, int]]) -> None:
        """The thread of a round: flush the file, then free the pages of
        ``ranges`` that are clean and unmapped. A row the scheduler has written
        to or read from a range since is dirty or mapped, or on disk; nothing
        is freed once the flush fails."""
        started = time.monotonic()
        try:
            os.fdatasync(fd)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                for offset, length in ranges:
                    os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception as error:
            self._evict_error = error
        self._evictor_secs = time.monotonic() - started

    def evict_page_cache(self) -> None:
        if (
            self._background_evict
            and self._mm is not None
            and self._evict_in_background()
        ):
            return
        self._written_bytes_since_evict = 0
        # HiCache copies rows to and from them only as this cache takes rows.
        for carry in self._carries:
            carry.evict_page_cache()
        if self._fd < 0 or self._mm is None or self._nbytes <= 0:
            return
        started = time.monotonic()
        os.fdatasync(self._fd)
        self._mm.madvise(mmap.MADV_DONTNEED)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(self._fd, 0, self._nbytes, os.POSIX_FADV_DONTNEED)
        self._count_op("evict_page_cache", started)

    def on_flush_cache(self) -> None:
        if self._background_evict:
            # No round is under way past a flush, which drops every page.
            self._drain_evictor()
            self._raise_evict_error()
            self._block_round[:] = 0
        self._written_bytes_since_evict = 0
        # A flush drops the host KV their rows went with.
        for carry in self._carries:
            carry.on_flush_cache()
        if self._fd < 0 or self._mm is None or self._nbytes <= 0:
            return
        _punch_hole_keep_size(self._fd, self._nbytes)
        self._mm.madvise(mmap.MADV_DONTNEED)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(self._fd, 0, self._nbytes, os.POSIX_FADV_DONTNEED)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self.buffer = None
        evicting = self._background_evict and not self._drain_evictor(_EVICT_JOIN_SECS)
        if self._background_evict and self._evict_error is not None:
            logger.warning(
                "NvmeMmapHostCache[%s] could not evict: %r",
                self.name,
                self._evict_error,
            )
        for carry in self._carries:
            carry.destroy()
        if self._held_dir is not None:
            shutil.rmtree(self._held_dir, ignore_errors=True)
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass
        if evicting:
            # The thread keeps the descriptor: closed, the number could be
            # another file's by the time the thread frees pages of it.
            logger.warning(
                "NvmeMmapHostCache[%s] leaves its file open: the eviction "
                "under way has taken more than %d s",
                self.name,
                _EVICT_JOIN_SECS,
            )
            return
        if self._fd >= 0 and self._nbytes > 0:
            _punch_hole_keep_size(self._fd, self._nbytes)
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def _load_indexer_ef():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "indexer_ef",
        cuda_files=["deepseek_v4/indexer_ef.cuh"],
        cuda_wrappers=[
            ("pack", "pack_indexer_ef"),
            ("unpack_device", "unpack_indexer_ef"),
        ],
        cpp_files=["deepseek_v4/indexer_ef.h"],
        cpp_wrappers=[("check", "indexer_ef::check")],
    )


class _EliasFanoHostCache(NvmeMmapHostCache):
    """Keep only the D2H payload and mmap packed. The scheduler hands the rows
    out packed: the device unpacks those it forces, and the encoder those a
    request returns, so SGIT still receives sorted int32 rows."""

    # A fixed 512-byte low plane and 192-byte select bitmap, addressed in
    # int32 words to keep the same scatter/gather width as the plain cache.
    WORDS = (512 + 192) // 4

    def __init__(self, num_tokens: int, num_layers: int, codec):
        self._codec = codec
        super().__init__(num_tokens, num_layers, self.WORDS, "indexer_topk_ef")

    def pack_rows(self, rows: torch.Tensor) -> torch.Tensor:
        # Unsigned sort puts negative padding last without reserving a valid
        # int32 key. The kernel undoes the sign flip and normalizes padding.
        keys = (rows ^ torch.iinfo(torch.int32).min).sort(dim=-1).values
        packed = rows.new_empty((*rows.shape[:-1], self.WORDS))
        if rows.numel():
            self._codec.pack(keys.view(-1, 512), packed.view(-1, self.WORDS))
        return packed


class IndexerTopkCapturer(BaseTopkCapturer):
    # The Elias-Fano codec when rows are stored packed.
    _ef = None
    # Whether a decode forward converts its top-k once a compress ratio
    # (GROUP_DECODE_ENV): the attention backend's.
    groups_decode = False
    # The elements CHECK_GROUP_DECODE_ENV compared and those that differed, on
    # the device.
    decode_conversion_check: Optional[torch.Tensor] = None

    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
        use_ef: bool = False,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk
        self.sort_rows = (
            getattr(get_exec().features, "indexer_topk_encoding", "base64_int32")
            == ZSTD
        )

        draft_tokens = max_speculative_num_draft_tokens() or 1
        chunked = get_schedule().chunked_prefill_size or 0
        max_batch_size = max(
            max_prefill_buffer_tokens(),
            chunked,
            max_running_requests * draft_tokens,
        )

        # Every attention-TP rank attends the same top-k, by rank 0's broadcast or by
        # scoring a replicated indexer identically; only the scheduler I/O rank's
        # rows reach the client, so only it keeps device/host capture buffers.
        keeps_rows = is_scheduler_io_rank()
        # Every rank unpacks the forced rows it receives.
        if use_ef and self.sort_rows:
            self._ef = _load_indexer_ef()
        nvme_host_cache = None
        if keeps_rows:
            if self._ef is not None:
                nvme_host_cache = _EliasFanoHostCache(
                    num_tokens, num_indexer_layers, self._ef
                )
                # Built now: the processes that encode this rank's rows load it
                # at their first request.
                load_ef_unpack()
            else:
                nvme_host_cache = NvmeMmapHostCache(
                    num_tokens, num_indexer_layers, index_topk, "indexer_topk"
                )
            # Likewise the kernel that encodes them as zstd chunks.
            if self.sort_rows and native_encode_enabled():
                load_sgit_encode_chunk()
        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            allocate_host_cache=False,
            allocate_device_cache=keeps_rows,
            host_cache=nvme_host_cache,
        )
        self.groups_decode = keeps_rows and group_decode_enabled()
        # By compress ratio, what the index layers of a decode forward selected
        # and its last index layer of the ratio is to convert.
        self.unconverted_decode_topk: dict[int, list] = {}
        if self.groups_decode:
            logger.info(
                "IndexerTopkCapturer converts the decode top-k of the index layers "
                "of a compress ratio at once"
            )
            if check_group_decode_enabled():
                self.decode_conversion_check = torch.zeros(
                    2, dtype=torch.int64, device=device
                )
                self._check_logged_at = time.monotonic()
                logger.info(
                    "IndexerTopkCapturer also converts the decode top-k of every "
                    "index layer on its own, and counts the elements that differ"
                )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        if self.device_cache is None:
            return
        super().capture(layer_id, topk_indices)

    def on_forward_end(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
        no_copy_to_cpu: bool = False,
    ) -> Optional[TopkCaptureOutput]:
        if self.groups_decode:
            if left := {
                ratio: len(kept)
                for ratio, kept in self.unconverted_decode_topk.items()
                if kept
            }:
                # The device cache has the rows of an earlier step in their place.
                raise RuntimeError(
                    "a forward ended with the decode top-k of index layers left to "
                    f"convert (layers by compress ratio: {left})"
                )
            self._log_decode_conversion_check()
        return super().on_forward_end(
            forward_batch, can_run_graph, cuda_graph_batch, no_copy_to_cpu
        )

    def _log_decode_conversion_check(self) -> None:
        check = self.decode_conversion_check
        now = time.monotonic()
        if check is None or now - self._check_logged_at < _HOLD_LOG_INTERVAL_SECS:
            return
        self._check_logged_at = now
        # Waits for the forward that has just been launched.
        compared, differing = check.tolist()
        (logger.error if differing else logger.info)(
            "IndexerTopkCapturer decode conversion check: %d elements compared, "
            "%d differ",
            compared,
            differing,
        )

    @timed("indexer.hold")
    def hold(self, slots: torch.Tensor) -> FileRows:
        """The stored rows of ``slots`` in a file of their own, removed with the
        last reference to them."""
        cache = self.host_cache
        return FileRows.of_file(
            cache.hold_rows(slots),
            dtype=cache.buffer.numpy().dtype,
            shape=(slots.numel(), cache.num_layers, cache.topk_size),
        )

    @property
    def stored_topk_size(self) -> int:
        """Columns of a row as the host cache stores it."""
        return self.index_topk if self._ef is None else _EliasFanoHostCache.WORDS

    @timed("indexer.read_held")
    def read_held(
        self, spans: Sequence[tuple[str, int, int]], *, pin_memory: bool = False
    ) -> torch.Tensor:
        """The rows of the ``(file, first row, rows)`` spans of ``hold`` files, in
        order, as the host cache stores them: ``unpack_held`` takes them on the
        device."""
        num_rows = sum(count for _, _, count in spans)
        rows = torch.empty(
            (num_rows, self.num_indexer_layers, self.stored_topk_size),
            dtype=torch.int32,
            pin_memory=pin_memory,
        )
        filled = 0
        for path, offset, count in spans:
            self.host_cache.read_held_rows(
                path, offset, count, out=rows[filled : filled + count]
            )
            filled += count
        if self._ef is not None and num_rows:
            # The device unpack cannot raise on a missing or corrupt row.
            self._ef.check(rows.view(-1, rows.shape[-1]))
        return rows

    def unpack_held(self, stored: torch.Tensor) -> torch.Tensor:
        """``read_held`` rows on the device as their ``[rows, layers, topk]``
        top-k."""
        if self._ef is None:
            return stored
        topk = stored.new_empty((*stored.shape[:-1], self.index_topk))
        if stored.numel():
            self._ef.unpack_device(
                stored.view(-1, stored.shape[-1]), topk.view(-1, self.index_topk)
            )
        return topk

    @timed("indexer.snapshot_on_retract")
    def snapshot_on_retract(self, req: "Req", *, req_to_token: torch.Tensor) -> None:
        """Hold the rows a retracted request captured past its held rows, so that it
        returns the rows of the forwards that produced its tokens rather than those
        of the re-prefill, which attends its own top-k.

        Not where forcing holds the rows: that re-prefill attends them, and so
        captures them again. Runs before the request releases its KV slots, which
        index the host cache.
        """
        if not req.return_indexer_topk or not self.has_host_cache:
            return
        if forces_indexer_topk(req):
            return
        if not req.kv.holds_kv or not req.output_ids:
            return
        # Skip the last kept token's row: under overlap scheduling its forward may
        # still be in flight, with its capture not written yet.
        end = min(
            req.kv.kv_committed_len, len(req.origin_input_ids) + len(req.output_ids) - 1
        )
        held = req.held_indexer_topk
        start = req.routed_experts_start_len if held is None else held.end
        if end <= start:
            return
        slots = req_to_token[req.kv.req_pool_idx, start:end].to("cpu", torch.int64)
        if held is None:
            held = req.held_indexer_topk = HeldIndexerRows(start)
        held.extend(self.host_cache.hold_rows(slots), end - start)

    @timed("indexer.get_topk")
    def get_topk(
        self,
        req_pool_idx: int,
        seqlen: int,
        req_to_token_pool: ReqToTokenPool,
        start_len: int = 0,
        held: Optional[HeldIndexerRows] = None,
        committed: Optional[FileRows] = None,
    ) -> torch.Tensor:
        """Rows ``[start_len, seqlen - 1)``: those of ``held``, which starts at
        ``start_len``, then the live rows past its end.

        ``committed`` is the file the request's commit has just copied its live
        rows up to ``seqlen - 1`` to. Where those are the rows to return, under
        ``SGLANG_INDEXER_NVME_MAP_HELD`` they are a mapping of that file.

        As the host cache stores them: ``unpack_indexer_rows`` takes Elias-Fano
        rows where they are encoded.
        """
        if (
            committed is not None
            and held is None
            and len(committed) == seqlen - 1 - start_len
            and self.host_cache.maps_held
        ):
            rows = self._map_committed(committed)
            if rows is not None:
                return self._as_sent(rows)
        split = start_len
        if held is not None:
            split = max(start_len, min(held.end, seqlen - 1))
        live = super().get_topk(req_pool_idx, seqlen, req_to_token_pool, split)
        if split == start_len:
            return self._as_sent(live)
        num_held = split - start_len
        rows = live.new_empty((num_held + live.shape[0], *live.shape[1:]))
        filled = 0
        for path, offset, count in held.spans(start_len, split):
            self.host_cache.read_held_rows(
                path, offset, count, out=rows[filled : filled + count]
            )
            filled += count
        if filled != num_held:
            raise ValueError(f"held rows cover {filled} of {num_held} positions")
        rows[num_held:] = live
        return self._as_sent(rows)

    @timed("indexer.map_held")
    def _map_committed(self, rows: FileRows) -> Optional[torch.Tensor]:
        return self.host_cache.map_held_rows(*rows.span)

    def _as_sent(self, rows: torch.Tensor) -> torch.Tensor:
        """Elias-Fano words leave as ``uint32``, which tells them from top-k rows."""
        return rows if self._ef is None else rows.view(torch.uint32)

    def _canonicalize_rows(self, slice_gpu: torch.Tensor) -> torch.Tensor:
        if isinstance(self.host_cache, _EliasFanoHostCache):
            return self.host_cache.pack_rows(slice_gpu)
        if not self.sort_rows or slice_gpu.numel() == 0:
            return slice_gpu
        pad = torch.iinfo(torch.int32).max
        masked = slice_gpu.masked_fill(slice_gpu < 0, pad)
        ordered = torch.sort(masked, dim=-1).values
        return ordered.masked_fill_(ordered == pad, -1)


def get_global_indexer_capturer() -> Optional[IndexerTopkCapturer]:
    return get_resources().indexer_capturer


def set_global_indexer_capturer(capturer: Optional[IndexerTopkCapturer]):
    get_resources().indexer_capturer = capturer


def destroy_global_indexer_capturer():
    # Its in-flight outputs will never be finalized.
    hicache_carry.reset()
    if (capturer := get_resources().indexer_capturer) is not None:
        capturer.destroy()
    get_resources().indexer_capturer = None


def maybe_capture_indexer_topk(
    layer_id: int, topk_indices: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Capture topk for layer_id if a capturer is set; pass through unchanged."""
    if topk_indices is None:
        return None
    if (cap := get_global_indexer_capturer()) is not None:
        cap.capture(layer_id=layer_id, topk_indices=topk_indices)
    return topk_indices


def extract_indexer_topk_from_meta_info(data):
    indexer_topk_b64 = data["meta_info"].get("indexer_topk", None)
    if indexer_topk_b64 is None:
        return None
    if is_zstd_indexer_topk(indexer_topk_b64):
        return decode_indexer_topk(indexer_topk_b64).reshape(-1)
    return np.frombuffer(
        pybase64.b64decode(indexer_topk_b64.encode("utf-8")), dtype=np.int32
    )


def create_indexer_capturer(
    *,
    model_config: ModelConfig,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:
    enable = get_exec().features.enable_return_indexer_topk
    if enable and device != "cuda" and device != "npu":
        logger.warning(
            "indexer-topk capture is not wired for %s backend. Disabling capturer.",
            device,
        )
        return None

    hf_text_config = model_config.hf_text_config
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    # DSV4 captures request-local indices, not physical KV pool addresses.
    # The pool can have many more than 256K slots.
    use_ef = (
        enable
        and device == "cuda"
        and torch.version.cuda is not None
        and is_deepseek_v4(hf_text_config)
        and index_topk == 512
        and 0 < model_config.context_len <= 262144
    )
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
        use_ef=use_ef,
    )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
    use_ef: bool = False,
) -> Optional[IndexerTopkCapturer]:
    if not enable:
        return None
    if num_indexer_layers <= 0:
        logger.warning("No indexer layers found, IndexerTopkCapturer disabled")
        return None
    if index_topk <= 0:
        logger.warning(
            "Invalid index_topk=%s, IndexerTopkCapturer disabled", index_topk
        )
        return None
    return IndexerTopkCapturer(
        num_tokens=num_tokens,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        max_running_requests=max_running_requests,
        device=device,
        use_ef=use_ef,
    )
