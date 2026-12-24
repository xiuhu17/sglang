"""Host cost of encoding returned indexer top-k rows (``--indexer-topk-encoding zstd``).

Encodes synthetic rows as the detokenizer does, with the chunk kernel
(``SGLANG_INDEXER_TOPK_NATIVE_ENCODE=1``, the default) and without it (``=0``),
checks both give the same bytes and decode to the rows, and reports for each the
time of one request, the requests and rows a second the detokenizer's encode
threads sustain, and the response bytes.

    python benchmark/indexer_topk_encode/bench_indexer_topk_encode.py \
        --rows 80000 1500 --churn 195 --json /tmp/indexer_topk_encode.json

A request of 80000 rows is a first turn that returns its whole prompt; 1500 rows
is a later turn that returns only the rows after ``routed_experts_start_len``.
``--churn`` is how many of a row's 512 entries differ from the row before it: it
sets the compressed bytes per row, so pick the value that reproduces the bytes
per row of the workload being modelled.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pybase64

from sglang.srt.state_capturer import indexer_topk_codec as codec

EF_TOP_K = 512
EF_WORDS = 176


def synth_rows(
    num_rows: int, num_layers: int, top_k: int, churn: int, start: int, seed: int
) -> np.ndarray:
    """Canonical ``int32 [num_rows, num_layers, top_k]``: row ``t`` selects among
    positions ``0..start + t``, keeps all but ``churn`` entries of row ``t - 1``,
    and always selects the newest position."""
    rng = np.random.default_rng(seed)
    out = np.full((num_rows, num_layers, top_k), -1, dtype=np.int32)
    total = start + num_rows
    member = np.zeros((num_layers, total), dtype=bool)
    cur = np.empty((num_layers, top_k), dtype=np.int32)
    filled = False
    for t in range(num_rows):
        visible = start + t + 1
        if visible <= top_k:
            out[t, :, :visible] = np.arange(visible, dtype=np.int32)
            continue
        if not filled:
            first = np.sort(
                rng.random((num_layers, visible - 1)).argpartition(top_k - 1)[
                    :, : top_k - 1
                ]
            ).astype(np.int32)
            cur[:, : top_k - 1] = first
            cur[:, top_k - 1] = visible - 1
            np.put_along_axis(member, cur.astype(np.int64), True, axis=1)
            filled = True
            out[t] = cur
            continue
        for layer in range(num_layers):
            row = cur[layer]
            cand = rng.integers(0, visible - 1, size=2 * churn + 8)
            cand = cand[~member[layer, cand]]
            cand = cand[np.sort(np.unique(cand, return_index=True)[1])][: churn - 1]
            drop = rng.permutation(top_k)[: cand.size + 1]
            member[layer, row[drop]] = False
            row[drop[:-1]] = cand
            row[drop[-1]] = visible - 1
            member[layer, row] = True
            row.sort()
        out[t] = cur
    return out


def ef_pack(rows: np.ndarray) -> np.ndarray:
    """Canonical ``int32 [..., 512]`` rows as the ``uint32 [..., 176]`` Elias-Fano
    words the scheduler sends: 512 low bytes, then a 1536-bit bitmap whose i-th
    set bit is at ``(value >> 8) + i``, with padding as ``value >> 8 == 1024``."""
    flat = rows.reshape(-1, EF_TOP_K)
    out = np.empty((flat.shape[0], EF_WORDS), dtype=np.uint32)
    ramp = np.arange(EF_TOP_K, dtype=np.int64)
    for begin in range(0, flat.shape[0], 16384):
        block = flat[begin : begin + 16384]
        valid = block >= 0
        low = np.where(valid, block & 0xFF, 0).astype(np.uint8)
        position = np.where(valid, block >> 8, 1024).astype(np.int64) + ramp
        bits = np.zeros((block.shape[0], 1536), dtype=np.uint8)
        np.put_along_axis(bits, position, 1, axis=1)
        bitmap = np.packbits(bits, axis=1, bitorder="little")
        out[begin : begin + 16384] = np.concatenate([low, bitmap], axis=1).view("<u4")
    return out.reshape(*rows.shape[:-1], EF_WORDS)


def make_encoder(native: bool) -> codec.IndexerTopkEncoder:
    os.environ[codec.NATIVE_ENCODE_ENV] = "1" if native else "0"
    return codec.IndexerTopkEncoder(codec.ZSTD)


def time_one(fn, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        begin = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - begin)
    return statistics.median(samples)


def measure(name, encoder, sent, repeat, concurrent, requests) -> dict:
    num_rows = sent.shape[0]
    wire = encoder.encode_bytes(sent)
    encode_s = time_one(lambda: encoder.encode_bytes(sent), repeat)
    base64_s = time_one(lambda: pybase64.b64encode_as_string(wire), repeat)
    # The detokenizer encodes ``concurrent`` requests at a time on its row-encode
    # threads; each fans its chunks out to the encoder's pool.
    with ThreadPoolExecutor(concurrent) as pool:
        begin = time.perf_counter()
        sizes = list(pool.map(lambda _: len(encoder.encode(sent)), range(requests)))
        elapsed = time.perf_counter() - begin
    return {
        "impl": name,
        "rows": num_rows,
        "encode_ms": round(encode_s * 1e3, 2),
        "base64_ms": round(base64_s * 1e3, 2),
        "us_per_row": round((encode_s + base64_s) / num_rows * 1e6, 2),
        "requests_per_s": round(requests / elapsed, 3),
        "rows_per_s": round(requests * num_rows / elapsed),
        "wire_bytes": len(wire),
        "response_bytes": sizes[0],
        "response_bytes_per_row": round(sizes[0] / num_rows, 1),
    }


def legacy_stages(sent: np.ndarray, repeat: int) -> dict:
    """Where the NumPy encode's time goes, for one request."""
    unpacked = codec.unpack_indexer_rows(sent)
    stages = {
        "unpack_ms": time_one(lambda: codec.unpack_indexer_rows(sent), repeat),
        "canonicalize_ms": time_one(
            lambda: codec.canonicalize_indexer_rows(unpacked), repeat
        ),
    }
    return {key: round(value * 1e3, 2) for key, value in stages.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[80000, 1500])
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--churn", type=int, default=195)
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="rows before the returned ones; default 0 for the largest --rows "
        "(a first turn) and that many for the others (a later turn)",
    )
    parser.add_argument(
        "--int32",
        action="store_true",
        help="send top-k rows rather than their Elias-Fano words",
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--concurrent",
        type=int,
        default=2,
        help="requests encoding at once: the detokenizer's row-encode threads",
    )
    parser.add_argument("--min-requests", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    results = []
    first_turn = max(args.rows)
    for num_rows in args.rows:
        start = args.start
        if start is None:
            start = 0 if num_rows == first_turn else first_turn
        rows = synth_rows(num_rows, args.layers, EF_TOP_K, args.churn, start, args.seed)
        sent = rows if args.int32 else ef_pack(rows)
        requests = max(args.min_requests, min(2000, 200000 // num_rows))
        legacy, native = make_encoder(False), make_encoder(True)
        if codec.load_sgit_encode_chunk() is None:
            raise SystemExit("the chunk kernel did not load")
        # Not encode_bytes: it encodes with NumPy the rows the kernel refuses,
        # and the comparison below would then compare NumPy with itself.
        wire = native._encode_native(sent)
        if wire is None:
            raise SystemExit(f"{num_rows} rows: the chunk kernel left them to NumPy")
        if wire != legacy.encode_bytes(sent):
            raise SystemExit(f"{num_rows} rows: the two encoders' bytes differ")
        if not np.array_equal(codec.decode_indexer_topk_bytes(wire), rows):
            raise SystemExit(f"{num_rows} rows: the bytes do not decode to the rows")
        for name, encoder in (("numpy", legacy), ("native", native)):
            result = measure(
                name, encoder, sent, args.repeat, args.concurrent, requests
            )
            result["start"] = start
            if name == "numpy":
                result.update(legacy_stages(sent, args.repeat))
            results.append(result)
            print(json.dumps(result), flush=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
