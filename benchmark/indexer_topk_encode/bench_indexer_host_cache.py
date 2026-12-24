"""Scheduler cost of keeping indexer top-k rows in ``NvmeMmapHostCache``.

Writes, holds and reads the rows of one request as the scheduler does, on one
thread, with runs of consecutive slots going through the mapping (the default)
and through file I/O (``SGLANG_INDEXER_NVME_RUN_IO=1``), checks both leave the
same bytes in the cache's file and in the held files, and reports the time of
each step with the file's pages new, cached, written back and evicted.

    python benchmark/indexer_topk_encode/bench_indexer_host_cache.py \\
        --dir /path/on/the/engine/disk --json /tmp/indexer_host_cache.json

``--rows`` is the rows a request returns (60000: a first turn that returns its
whole prompt), ``--prefill-rows`` the rows of one prefill forward, and
``--run-rows`` the length of the runs of consecutive slots a request holds: 0
gives it one run, as an allocator that has freed nothing does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.state_capturer import indexer_topk as mod

LAYERS, EF_WORDS = 8, 176
DECODE_ROWS, DECODE_STEPS = 80, 200


def request_slots(
    num_rows: int, run_rows: int, num_slots: int, seed: int
) -> torch.Tensor:
    """The slots of a request: runs of ``run_rows`` consecutive slots, placed
    at random among ``num_slots``."""
    if run_rows <= 0:
        return torch.arange(num_rows)
    rng = np.random.default_rng(seed)
    num_runs = -(-num_rows // run_rows)
    starts = rng.choice(num_slots // run_rows, size=num_runs, replace=False)
    slots = (starts[:, None] * run_rows + np.arange(run_rows)).reshape(-1)
    return torch.from_numpy(slots[:num_rows])


def timed_ms(fn) -> float:
    started = time.perf_counter()
    fn()
    return (time.perf_counter() - started) * 1e3


def bench_arm(args, run_io: bool) -> dict:
    with patch.dict(os.environ, {mod.RUN_IO_ENV: "1" if run_io else "0"}):
        cache = mod.NvmeMmapHostCache(
            args.slots,
            LAYERS,
            EF_WORDS,
            "bench",
            cache_dir=args.dir,
            evict_interval_bytes=0,
        )
    rng = np.random.default_rng(args.seed)
    rows = torch.from_numpy(
        rng.integers(
            0, 2**31 - 1, size=(args.prefill_rows, LAYERS, EF_WORDS), dtype=np.int32
        )
    )
    slots = request_slots(args.rows, args.run_rows, args.slots, args.seed)
    decode_slots = request_slots(
        DECODE_ROWS + DECODE_STEPS, 1, args.slots, args.seed + 1
    )
    out: dict = {}

    def prefill() -> float:
        """Milliseconds a prefill forward's ``write_rows`` takes."""
        total, calls = 0.0, 0
        for start in range(0, args.rows, args.prefill_rows):
            loc = slots[start : start + args.prefill_rows]
            total += timed_ms(lambda: cache.write_rows(loc, rows[: loc.numel()]))
            calls += 1
        return total / calls

    def hold() -> tuple[float, str]:
        path = []
        ms = timed_ms(lambda: path.append(cache.hold_rows(slots)))
        with open(path[0], "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        os.remove(path[0])
        return ms, digest

    out["prefill_write_new_ms"] = prefill()
    out["prefill_write_cached_ms"] = prefill()
    os.fdatasync(cache._fd)
    out["prefill_write_written_back_ms"] = prefill()
    out["evict_ms"] = timed_ms(cache.evict_page_cache)
    out["prefill_write_evicted_ms"] = prefill()

    out["hold_cached_ms"], held = hold()
    out["read_cached_ms"] = timed_ms(lambda: cache.read_rows(slots))
    cache.evict_page_cache()
    out["hold_evicted_ms"], held_evicted = hold()
    cache.evict_page_cache()
    out["read_evicted_ms"] = timed_ms(lambda: cache.read_rows(slots))
    assert held == held_evicted

    # Decode forwards: a row for each running request, in slots of their own.
    out["decode_write_ms"] = (
        sum(
            timed_ms(
                lambda: cache.write_rows(
                    decode_slots[step : step + DECODE_ROWS], rows[:DECODE_ROWS]
                )
            )
            for step in range(DECODE_STEPS)
        )
        / DECODE_STEPS
    )

    digest = hashlib.sha256()
    step = 64 << 20
    for offset in range(0, cache._nbytes, step):
        digest.update(os.pread(cache._fd, step, offset))
    out["file_sha256"] = digest.hexdigest()
    out["held_sha256"] = held
    cache.destroy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", required=True, help="where the cache's file goes")
    parser.add_argument("--rows", type=int, default=60000)
    parser.add_argument("--prefill-rows", type=int, default=3250)
    parser.add_argument("--run-rows", type=int, nargs="+", default=[0, 256, 8])
    parser.add_argument("--slots", type=int, default=1_500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write the report here")
    args = parser.parse_args()
    # As the scheduler: the model runner sets one thread before the first forward.
    torch.set_num_threads(1)

    row_bytes = LAYERS * EF_WORDS * 4
    report = {
        "rows": args.rows,
        "prefill_rows": args.prefill_rows,
        "request_mb": round(args.rows * row_bytes / 1e6, 1),
        "prefill_mb": round(args.prefill_rows * row_bytes / 1e6, 1),
        "min_run_rows": mod._MIN_RUN_ROWS,
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "cases": [],
    }
    run_rows_cases, base = args.run_rows, argparse.Namespace(**vars(args))
    for run_rows in run_rows_cases:
        base.run_rows = run_rows
        mapping = bench_arm(base, run_io=False)
        run_io = bench_arm(base, run_io=True)
        for key in ("file_sha256", "held_sha256"):
            assert mapping.pop(key) == run_io.pop(key), f"{key} differs"
        report["cases"].append(
            {"run_rows": run_rows, "mapping": mapping, "run_io": run_io}
        )
        print(f"run_rows={run_rows}: same bytes in the file and the held file")
        print(f"  {'step':<32}{'mapping ms':>12}{'run I/O ms':>12}")
        for key in mapping:
            print(f"  {key[:-3]:<32}{mapping[key]:>12.2f}{run_io[key]:>12.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
