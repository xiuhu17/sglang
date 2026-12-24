"""Device time of a decode forward's capture of the indexer top-k, without an engine.

A decode forward of a server that returns the indexer top-k converts what each
index layer selected from pool slots to positions of its request and writes them
to the capturer's device cache, in the decode CUDA graph: a layer at a time (the
default) or the index layers of a compress ratio at once
(``SGLANG_INDEXER_GROUP_DECODE_CONVERSION=1``). This captures one decode step of
``--rows`` requests both ways, checks they leave the same device cache, records
each in a CUDA graph and reports the device time of a replay. ``masks_per_layer``,
``sorts_per_layer`` and ``sorts_grouped`` are parts of the conversions alone, to
tell the sorts of the page tables from the small kernels around them.

    python benchmark/indexer_topk_encode/bench_decode_capture_conversion.py \\
        --json /tmp/decode_capture_conversion.json

It needs one GPU for under a minute, and no model. Without CUDA it only runs
each on the CPU and compares the two captures.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    _decode_capture_groups,
)
from sglang.srt.state_capturer import indexer_topk
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.indexer_topk import IndexerTopkCapturer

# The compress ratio of each index layer of the model, in the order a forward
# runs them: the capture slot of a layer is its place here.
COMPRESS_RATIOS = (2, 2, 2, 1, 1, 1, 1, 1)
TOPK = 512
PAGE_SIZE = 64
# The rows of a server's device cache.
CACHE_ROWS = 8192
POOL_PAGES = 200_000


def make_step(rows: int, widths: dict, device: str, seed: int):
    """A decode step of ``rows`` requests: the page table and lengths of each
    compress ratio, and what each index layer selected as pool slots."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(40_000, 142_000, (rows,), generator=g)
    metadata, tables = {}, {}
    for ratio in sorted(set(COMPRESS_RATIOS)):
        width = widths[ratio]
        seq_lens = (tokens // ratio).clamp_max(width * PAGE_SIZE)
        table = torch.stack(
            [torch.randperm(POOL_PAGES - 1, generator=g)[:width] for _ in range(rows)]
        )
        # A request's pages past its length are zero.
        used = (seq_lens[:, None] + PAGE_SIZE - 1) // PAGE_SIZE
        table[torch.arange(width)[None, :] >= used] = 0
        tables[ratio] = (table, seq_lens)
        metadata[ratio] = SimpleNamespace(
            compressed_seq_lens=seq_lens.to(torch.int32).to(device),
            page_table=table.to(torch.int32).to(device),
            compressed_page_size=PAGE_SIZE,
        )
    selected = []
    for ratio in COMPRESS_RATIOS:
        table, seq_lens = tables[ratio]
        positions = (torch.rand(rows, TOPK, generator=g) * seq_lens[:, None]).long()
        slots = table.gather(1, positions // PAGE_SIZE) * PAGE_SIZE
        slots = slots + positions % PAGE_SIZE
        slots[:, -7:] = -1  # padding
        slots[:, 0] = (POOL_PAGES - 1) * PAGE_SIZE + 3  # of no page of the request
        selected.append(slots.to(torch.int32).to(device))
    return metadata, selected


class Rank:
    """The attention backend of a rank that keeps the captured rows, and its
    capturer."""

    def __init__(self, groups: bool, device: str):
        layers = range(len(COMPRESS_RATIOS))
        self.backend = object.__new__(DeepseekV4AttnBackend)
        self.backend._indexer_capturer_slots = {layer: layer for layer in layers}
        self.backend._decode_capture_groups = _decode_capture_groups(
            layers, COMPRESS_RATIOS, layers
        )
        self.capturer = IndexerTopkCapturer.__new__(IndexerTopkCapturer)
        BaseTopkCapturer.__init__(
            self.capturer,
            PAGE_SIZE,
            CACHE_ROWS,
            len(COMPRESS_RATIOS),
            TOPK,
            device,
            "bench",
            allocate_host_cache=False,
        )
        self.capturer.groups_decode = groups
        self.capturer.unconverted_decode_topk = {}
        self.rows = self.capturer.device_cache.buffer

    def capture(self, metadata, selected):
        with patch.object(
            indexer_topk, "get_global_indexer_capturer", return_value=self.capturer
        ):
            for layer, ratio in enumerate(COMPRESS_RATIOS):
                self.backend._capture_low_ratio_decode_topk(
                    layer,
                    SimpleNamespace(
                        out_page_indices=selected[layer],
                        paged_metadata=metadata[ratio],
                        compress_ratio=ratio,
                    ),
                )


def masked_table(metadata):
    """What a conversion sorts: the kernels of ``_page_indices_to_raw_indices``
    before its sort."""
    seq_lens = metadata.compressed_seq_lens.reshape(-1)
    table = metadata.page_table[: seq_lens.shape[0]]
    valid_pages = (seq_lens[:, None] + PAGE_SIZE - 1) // PAGE_SIZE
    cols = torch.arange(table.shape[1], device=table.device, dtype=torch.int32)
    return torch.where(
        cols.unsqueeze(0) < valid_pages, table, torch.iinfo(torch.int32).max
    )


def masks_per_layer(metadata, selected):
    for ratio in COMPRESS_RATIOS:
        masked_table(metadata[ratio])


def sorts_per_layer(metadata, selected):
    for ratio in COMPRESS_RATIOS:
        masked_table(metadata[ratio]).sort(dim=-1)


def sorts_grouped(metadata, selected):
    for ratio in sorted(set(COMPRESS_RATIOS)):
        masked_table(metadata[ratio]).sort(dim=-1)


def _p50(xs):
    return round(statistics.median(xs), 4)


def time_cuda(fn, args, replays: int) -> dict:
    for _ in range(3):  # what the first calls set up stays out of the graph
        fn(*args)
    torch.cuda.synchronize()
    eager = []
    for _ in range(50):
        started = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        eager.append((time.perf_counter() - started) * 1e3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(*args)
    torch.cuda.synchronize()
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    device_ms, wall_ms = [], []
    for _ in range(replays):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - started) * 1e3)
        device_ms.append(start.elapsed_time(end))
    # Replays queued one behind the other, as the forwards of a server are.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return {
        "graph_replay_device_ms_p50": _p50(device_ms),
        "graph_replay_device_ms_mean": round(statistics.fmean(device_ms), 4),
        "graph_replay_wall_ms_p50": _p50(wall_ms),
        "graph_replays_queued_device_ms_each": round(
            start.elapsed_time(end) / replays, 4
        ),
        "eager_wall_ms_p50": _p50(eager),
    }


def time_cpu(fn, args) -> dict:
    eager = []
    for _ in range(20):
        started = time.perf_counter()
        fn(*args)
        eager.append((time.perf_counter() - started) * 1e3)
    return {"eager_wall_ms_p50": _p50(eager)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 80])
    parser.add_argument(
        "--widths",
        nargs="+",
        default=["4096:2048", "2560:1280", "1024:512"],
        help="the pages of a request's page table as <ratio 1>:<ratio 2>: 4096:2048 "
        "is a context of 262144 tokens",
    )
    parser.add_argument("--replays", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write the report here")
    args = parser.parse_args()

    cuda = args.device.startswith("cuda")
    report = {
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "torch": torch.__version__,
        "compress_ratios": list(COMPRESS_RATIOS),
        "replays": args.replays,
        "results": [],
    }
    for widths in args.widths:
        width1, width2 = (int(width) for width in widths.split(":"))
        for rows in args.rows:
            step = make_step(rows, {1: width1, 2: width2}, args.device, args.seed)
            per_layer = Rank(groups=False, device=args.device)
            grouped = Rank(groups=True, device=args.device)
            variants = {
                "per_layer": per_layer.capture,
                "grouped": grouped.capture,
                "masks_per_layer": masks_per_layer,
                "sorts_per_layer": sorts_per_layer,
                "sorts_grouped": sorts_grouped,
            }
            entry = {"rows": rows, "width_ratio1": width1, "width_ratio2": width2}
            for name, fn in variants.items():
                entry[name] = (
                    time_cuda(fn, step, args.replays) if cuda else time_cpu(fn, step)
                )
            entry["grouped_cache_equals_per_layer"] = bool(
                torch.equal(per_layer.rows, grouped.rows)
            )
            entry["rows_with_positions"] = int(
                (per_layer.rows[:rows] >= 0).any(dim=-1).all(dim=-1).sum()
            )
            report["results"].append(entry)
    text = json.dumps(report, indent=1)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
