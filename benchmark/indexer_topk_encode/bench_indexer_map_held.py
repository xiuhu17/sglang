"""Scheduler cost of returning the indexer rows a request's commit has held.

A finished request of a routed-experts-forcing session copies its rows to a
file and returns the same rows. This returns them as a copy out of the cache
(the default) and as a mapping of that file
(``SGLANG_INDEXER_NVME_MAP_HELD=1``), sends each to another process as the
scheduler sends an output's rows, checks the receiver gets the same frames
either way, and reports the scheduler thread's time in each step, the time
until the receiver has the rows, and the page faults of the sending process.

    python benchmark/indexer_topk_encode/bench_indexer_map_held.py \\
        --dir /path/on/the/engine/disk --json /tmp/indexer_map_held.json

``--rows`` is the rows a request returns (60000: a first turn that returns its
whole prompt) and ``--run-rows`` the length of the runs of consecutive slots it
holds: 0 gives it one run.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import zmq
from bench_indexer_host_cache import EF_WORDS, LAYERS, request_slots

from sglang.srt.managers.io_struct import sock_send
from sglang.srt.state_capturer import indexer_topk as mod
from sglang.srt.state_capturer.base import BaseTopkCapturer

# Binds, and for each message prints when it had every frame and their digest.
_RECEIVER = """
import hashlib, json, sys, time, zmq
pull = zmq.Context().socket(zmq.PULL)
pull.bind(sys.argv[1])
print("ready", flush=True)
while True:
    frames = pull.recv_multipart(copy=False)
    done = time.time()
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.buffer)
    print(json.dumps({"done": done, "frames": len(frames),
                      "sha256": digest.hexdigest()}), flush=True)
"""


def minor_faults() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def respond(capturer, pool, slots, push, receiver, maps_held: bool) -> dict:
    """One finished request: its commit holds the rows, its response collects
    and sends them."""
    cache = capturer.host_cache
    cache.maps_held = maps_held
    started = time.perf_counter()
    committed = capturer.hold(slots)
    hold_ms = (time.perf_counter() - started) * 1e3

    faults, wall, started = minor_faults(), time.time(), time.perf_counter()
    rows = capturer.get_topk(
        req_pool_idx=0,
        seqlen=slots.numel() + 1,
        req_to_token_pool=pool,
        committed=committed,
    )
    collected = time.perf_counter()
    sock_send(push, [rows.numpy()], out_of_band=True)
    sent = time.perf_counter()
    del rows
    reply = json.loads(receiver.stdout.readline())
    out = {
        "hold_ms": hold_ms,
        "collect_ms": (collected - started) * 1e3,
        "send_call_ms": (sent - collected) * 1e3,
        "delivered_ms": (reply["done"] - wall) * 1e3,
        "minor_faults": minor_faults() - faults,
        "sha256": reply["sha256"],
        "frames": reply["frames"],
    }
    del committed
    gc.collect()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", required=True, help="where the cache's file goes")
    parser.add_argument("--rows", type=int, default=60000)
    parser.add_argument("--run-rows", type=int, nargs="+", default=[0, 256, 8])
    parser.add_argument("--slots", type=int, default=1_500_000)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write the report here")
    args = parser.parse_args()
    # As the scheduler: the model runner sets one thread before the first forward.
    torch.set_num_threads(1)

    ipc_dir = tempfile.TemporaryDirectory()
    endpoint = f"ipc://{ipc_dir.name}/rows"
    receiver = subprocess.Popen(
        [sys.executable, "-c", _RECEIVER, endpoint], stdout=subprocess.PIPE, text=True
    )
    assert receiver.stdout.readline().strip() == "ready"
    push = zmq.Context().socket(zmq.PUSH)
    push.connect(endpoint)

    row_bytes = LAYERS * EF_WORDS * 4
    report = {
        "rows": args.rows,
        "request_mb": round(args.rows * row_bytes / 1e6, 1),
        "reps": args.reps,
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "cases": [],
    }
    rng = np.random.default_rng(args.seed)
    stored = torch.from_numpy(
        rng.integers(0, 2**31 - 1, size=(args.rows, LAYERS, EF_WORDS), dtype=np.int32)
    )
    for run_rows in args.run_rows:
        with patch.dict(os.environ, {mod.MAP_HELD_ENV: "1"}):
            cache = mod.NvmeMmapHostCache(
                args.slots,
                LAYERS,
                EF_WORDS,
                "bench",
                cache_dir=args.dir,
                evict_interval_bytes=0,
            )
        capturer = mod.IndexerTopkCapturer.__new__(mod.IndexerTopkCapturer)
        BaseTopkCapturer.__init__(
            capturer,
            args.slots,
            1,
            LAYERS,
            EF_WORDS,
            "cpu",
            "bench",
            allocate_device_cache=False,
            host_cache=cache,
        )
        slots = request_slots(args.rows, run_rows, args.slots, args.seed)
        pool = SimpleNamespace(req_to_token=slots[None, :])
        cache.write_rows(slots, stored)

        arms = {"copied": [], "mapped": []}
        for _ in range(args.reps):
            for arm, maps_held in (("copied", False), ("mapped", True)):
                arms[arm].append(
                    respond(capturer, pool, slots, push, receiver, maps_held)
                )
        digests = {r["sha256"] for runs in arms.values() for r in runs}
        assert len(digests) == 1, "the receiver got other frames"
        assert {r["frames"] for runs in arms.values() for r in runs} == {3}
        case = {"run_rows": run_rows}
        print(f"run_rows={run_rows}: the receiver got the same frames")
        print(f"  {'median of ' + str(args.reps):<24}{'copied':>12}{'mapped':>12}")
        for key in (
            "hold_ms",
            "collect_ms",
            "send_call_ms",
            "delivered_ms",
            "minor_faults",
        ):
            values = {
                arm: statistics.median(r[key] for r in runs)
                for arm, runs in arms.items()
            }
            for arm, value in values.items():
                case.setdefault(arm, {})[key] = value
                case[arm][key + "_all"] = [r[key] for r in arms[arm]]
            print(f"  {key:<24}{values['copied']:>12.2f}{values['mapped']:>12.2f}")
        report["cases"].append(case)
        capturer.destroy()
    receiver.kill()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
