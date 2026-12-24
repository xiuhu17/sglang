"""Diagnostic: what the index layers of every attention-TP rank select.

A replicated indexer scores and selects on each attention-TP rank by itself,
and nothing compares what the ranks selected: only the scheduler I/O rank's
rows reach the client. With ``SGLANG_DEBUG_DSV4_INDEXER_RANK_DIGEST_DIR`` set to
a directory, every rank captures its own rows on the device, where the index
layers of a CUDA graph write them too, and after each forward appends to
``<directory>/rank<tp rank>.bin`` the digests of the rows it would have
returned, which are request-local positions and so comparable between ranks.
The attention-TP ranks of a group run the same forwards in the same order, so
the n-th record of each of their files is of one forward. A record marks the
rows that routed-experts forcing gave their top-k and the layers whose
selection the ranks shared by row shards: those are one selection by
construction. It has every row's position, input token and request too, which
tell where the same tokens ran again. ``read_rank_digest`` reads a file back.

It syncs with the device and writes a file in every forward, and the ranks that
keep no rows capture them: never with a throughput measurement.
"""

import logging
import os
import struct
import time
from typing import NamedTuple, Optional

import numpy as np
import torch

from sglang.srt.runtime_context import get_parallel
from sglang.srt.state_capturer.indexer_topk import (
    RANK_DIGEST_DIR_ENV,
    IndexerTopkCapturer,
)

logger = logging.getLogger(__name__)

# How many of a forward's last rows are also written whole, every index of
# them: the rows of a decode step, the highest positions of an extend. 0 by
# default, which writes digests only.
RANK_DIGEST_FULL_ROWS_ENV = "SGLANG_DEBUG_DSV4_INDEXER_RANK_DIGEST_FULL_ROWS"

FILE_MAGIC = b"SGIXRKD1"
RECORD_MAGIC = b"FWRD"
# magic, header bytes, tp rank, attention TP rank and size, attention DP rank,
# attention CP rank, pipeline rank, index layers, top-k, whether the rank keeps
# the rows that reach the client, digests of a row, whether the rows that reach
# the client are sorted first, whether they are stored as Elias-Fano words. The
# digests are of the rows before either.
_FILE_HEADER = struct.Struct("<8sI6iIIIIII")
# magic, forward, forward mode, whether a CUDA graph ran it, the graph's batch
# (-1 without one), rows, rows written whole, time. Then uint8 [layers] layer
# flags, uint8 [rows] row flags, int32 [rows] request pool indices, int32
# [rows] input ids, int64 [rows] positions, int64 [rows, layers, digests],
# int32 [rows written whole, layers, topk].
_RECORD_HEADER = struct.Struct("<4sqiiqIIq")

# A row's digests, int64 each. Of the set of its indices: how many, the sum and
# the sum of squares of (index + 1), and the sum of a 64-bit mix of (index + 1),
# which, unlike the power sums, no exchange of a few indices preserves. Of their
# order: the sum of (index + 1) * (column + 1), which some reorderings preserve
# ([0, 2, 1] and [1, 0, 2]), and the sum of a mix of each index with its column,
# which none does. Empty columns hold -1 and add 0.
DIGESTS = ("count", "sum", "sum_squares", "order_sum", "set_hash", "order_hash")
SET_DIGESTS = ("count", "sum", "sum_squares", "set_hash")
# Layer flag: the attention-TP ranks shared one selection of the layer by row
# shards in the forward.
LAYER_ROW_SHARD = 1
# Row flag: routed-experts forcing gave the row the top-k a replay holds for
# it, which every rank receives from one, in place of a selection.
ROW_FORCED = 1

_MIX_A = -7046029254386353131  # 0x9E3779B97F4A7C15
_MIX_B = -4658895280553007687  # 0xBF58476D1CE4E5B9
# Rows digested at a time: every int64 temporary of them takes 1 MiB a layer.
_DIGEST_ROWS = 256


def _mix(v: torch.Tensor) -> torch.Tensor:
    """A 64-bit mix of each int64 of ``v``; 0 stays 0."""
    z = v * _MIX_A
    z = z ^ ((z >> 32) & 0xFFFFFFFF)
    z = z * _MIX_B
    return z ^ ((z >> 29) & 0x7FFFFFFFF)


def row_digests(rows: torch.Tensor) -> torch.Tensor:
    """``DIGESTS`` of every row and layer: int64 ``[rows, layers, digests]`` of
    the captured int32 ``[rows, layers, topk]``, on its device."""
    columns = torch.arange(1, rows.shape[-1] + 1, device=rows.device)
    out = torch.empty(
        (*rows.shape[:2], len(DIGESTS)), dtype=torch.int64, device=rows.device
    )
    for start in range(0, rows.shape[0], _DIGEST_ROWS):
        chunk = rows[start : start + _DIGEST_ROWS].to(torch.int64)
        valid = chunk >= 0
        v = (chunk + 1) * valid
        digests = out[start : start + _DIGEST_ROWS]
        digests[..., 0] = valid.sum(-1)
        digests[..., 1] = v.sum(-1)
        digests[..., 2] = (v * v).sum(-1)
        digests[..., 3] = (v * columns).sum(-1)
        digests[..., 4] = _mix(v).sum(-1)
        digests[..., 5] = _mix((v + (columns << 32)) * valid).sum(-1)
    return out


def _per_row(values: Optional[torch.Tensor], num_rows: int, dtype: str) -> np.ndarray:
    """A forward's per-row ``values`` of its first ``num_rows`` rows, -1 where it
    has none."""
    out = np.full(num_rows, -1, dtype=dtype)
    if values is not None:
        values = values.reshape(-1)[:num_rows].cpu().numpy()
        out[: values.shape[0]] = values
    return out


def _row_requests(forward_batch, num_rows: int) -> np.ndarray:
    """The request pool index of every row, -1 where the forward does not tell:
    it tells the rows of one request from another's, in this forward and over
    the forwards that extend and then decode it."""
    out = np.full(num_rows, -1, dtype="<i4")
    requests = forward_batch.req_pool_indices
    if requests is None:
        return out
    requests = requests.reshape(-1).cpu().numpy()
    if (lens := forward_batch.extend_seq_lens) is None:
        # A decode step: a row a request.
        rows = np.ones_like(requests)
    else:
        rows = lens.reshape(-1).cpu().numpy()
    if rows.shape == requests.shape and int(rows.sum()) == num_rows:
        out[:] = np.repeat(requests, rows)
    return out


class RankDigestRecord(NamedTuple):
    """One forward of one rank."""

    forward: int
    mode: int  # ForwardMode
    can_run_graph: bool
    cuda_graph_batch: int  # -1 without one
    time_ns: int
    layer_flags: np.ndarray  # uint8 [layers]
    row_flags: np.ndarray  # uint8 [rows]
    requests: np.ndarray  # int32 [rows], -1 where the forward does not tell
    input_ids: np.ndarray  # int32 [rows], -1 where the forward has none
    positions: np.ndarray  # int64 [rows], -1 where the forward has none
    digests: np.ndarray  # int64 [rows, layers, len(DIGESTS)]
    full_rows: np.ndarray  # int32 [last rows, layers, topk]


def read_rank_digest(path: str) -> tuple[dict, list[RankDigestRecord], bool]:
    """A rank's file: its header, its records, and whether it ends within a
    record, as the file of a killed server may."""
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(FILE_MAGIC) or len(data) < _FILE_HEADER.size:
        raise ValueError(f"{path} is not an indexer rank digest")
    fields = _FILE_HEADER.unpack_from(data)
    names = (
        "tp_rank",
        "attn_tp_rank",
        "attn_tp_size",
        "attn_dp_rank",
        "attn_cp_rank",
        "pp_rank",
        "num_layers",
        "topk",
        "keeps_rows",
        "num_digests",
        "sorts_rows",
        "elias_fano",
    )
    header = dict(zip(names, fields[2:]))
    if header["num_digests"] != len(DIGESTS):
        raise ValueError(f"{path} has {header['num_digests']} digests a row")
    layers, topk = header["num_layers"], header["topk"]
    records, offset = [], fields[1]
    while offset < len(data):
        if offset + _RECORD_HEADER.size > len(data):
            return header, records, True
        (magic, forward, mode, graph, graph_batch, rows, full, time_ns) = (
            _RECORD_HEADER.unpack_from(data, offset)
        )
        if magic != RECORD_MAGIC:
            raise ValueError(f"{path} has no record at byte {offset}")
        offset += _RECORD_HEADER.size
        sizes = (
            layers,
            rows,
            rows * 4,
            rows * 4,
            rows * 8,
            rows * layers * len(DIGESTS) * 8,
            full * layers * topk * 4,
        )
        if offset + sum(sizes) > len(data):
            return header, records, True
        parts = []
        dtypes = ("u1", "u1", "<i4", "<i4", "<i8", "<i8", "<i4")
        for size, dtype in zip(sizes, dtypes):
            count = size // np.dtype(dtype).itemsize
            parts.append(np.frombuffer(data, dtype, count, offset))
            offset += size
        records.append(
            RankDigestRecord(
                forward=forward,
                mode=mode,
                can_run_graph=bool(graph),
                cuda_graph_batch=graph_batch,
                time_ns=time_ns,
                layer_flags=parts[0],
                row_flags=parts[1],
                requests=parts[2],
                input_ids=parts[3],
                positions=parts[4],
                digests=parts[5].reshape(rows, layers, len(DIGESTS)),
                full_rows=parts[6].reshape(full, layers, topk),
            )
        )
    return header, records, False


class RankDigestIndexerTopkCapturer(IndexerTopkCapturer):
    """The indexer capturer of a rank under ``RANK_DIGEST_DIR_ENV``: it captures
    on every rank, and writes the digests of each forward's rows before it
    stores them, if the rank stores them at all."""

    _captures_on_every_rank = True
    _digest_file = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parallel = get_parallel()
        self.start_rank_digest(
            os.environ[RANK_DIGEST_DIR_ENV],
            full_rows=int(os.environ.get(RANK_DIGEST_FULL_ROWS_ENV, "0")),
            tp_rank=parallel.tp_rank,
            attn_tp_rank=parallel.attn_tp_rank,
            attn_tp_size=parallel.attn_tp_size,
            attn_dp_rank=parallel.attn_dp_rank,
            attn_cp_rank=parallel.attn_cp_rank,
            pp_rank=parallel.pp_rank,
        )

    def start_rank_digest(
        self,
        digest_dir: str,
        *,
        full_rows: int,
        tp_rank: int,
        attn_tp_rank: int,
        attn_tp_size: int,
        attn_dp_rank: int = 0,
        attn_cp_rank: int = 0,
        pp_rank: int = 0,
    ) -> None:
        if full_rows < 0:
            raise ValueError(f"{RANK_DIGEST_FULL_ROWS_ENV}={full_rows} is negative")
        os.makedirs(digest_dir, exist_ok=True)
        path = os.path.join(digest_dir, f"rank{tp_rank}.bin")
        try:
            # A file a start before this one left has other forwards in it.
            self._digest_file = open(path, "xb")
        except FileExistsError:
            raise RuntimeError(
                f"{path} exists: give every server start a {RANK_DIGEST_DIR_ENV} "
                "of its own"
            ) from None
        self._digest_full_rows = full_rows
        self._digest_forward = 0
        self._digest_layer_flags = np.zeros(self.num_layers, dtype=np.uint8)
        self._digest_file.write(
            _FILE_HEADER.pack(
                FILE_MAGIC,
                _FILE_HEADER.size,
                tp_rank,
                attn_tp_rank,
                attn_tp_size,
                attn_dp_rank,
                attn_cp_rank,
                pp_rank,
                self.num_layers,
                self.topk_size,
                int(self.has_host_cache),
                len(DIGESTS),
                int(self.sort_rows),
                int(self._ef is not None),
            )
        )
        self._digest_file.flush()
        logger.warning(
            "Diagnostic %s: attention-TP rank %d of %d (tp rank %d) writes the "
            "digests of the indexer rows of every forward to %s, and the last "
            "%d rows of each whole. Every forward syncs and writes a file: "
            "throughput measured in this server means nothing.",
            RANK_DIGEST_DIR_ENV,
            attn_tp_rank,
            attn_tp_size,
            tp_rank,
            path,
            full_rows,
        )

    def note_row_shard(self, layer_id: int) -> None:
        self._digest_layer_flags[layer_id] |= LAYER_ROW_SHARD

    def on_forward_end(
        self,
        forward_batch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
        no_copy_to_cpu: bool = False,
    ):
        self._write_rank_digest(forward_batch, can_run_graph, cuda_graph_batch)
        if not self.has_host_cache:
            # This rank captured its rows only for the digest.
            return None
        return super().on_forward_end(
            forward_batch=forward_batch,
            can_run_graph=can_run_graph,
            cuda_graph_batch=cuda_graph_batch,
            no_copy_to_cpu=no_copy_to_cpu,
        )

    def _write_rank_digest(
        self, forward_batch, can_run_graph: bool, cuda_graph_batch: Optional[int]
    ) -> None:
        # The rows BaseTopkCapturer.on_forward_end stores, as the index layers
        # left them: before _canonicalize_rows sorts or packs them.
        rows = self._get_local_slice(forward_batch, can_run_graph, cuda_graph_batch)
        if (virtual := forward_batch.out_cache_loc_virtual) is not None:
            rows = rows[: virtual.shape[0]]
        num_rows = rows.shape[0]
        digests = row_digests(rows).cpu().numpy()
        full = rows[num_rows - min(self._digest_full_rows, num_rows) :].cpu().numpy()
        row_flags = np.zeros(num_rows, dtype=np.uint8)
        forced = forward_batch.forced_routes
        if forced is not None and forced.forced_rows is not None:
            row_flags[forced.forced_rows.cpu().numpy()] |= ROW_FORCED
        f = self._digest_file
        f.write(
            _RECORD_HEADER.pack(
                RECORD_MAGIC,
                self._digest_forward,
                int(forward_batch.forward_mode),
                int(bool(can_run_graph)),
                -1 if cuda_graph_batch is None else int(cuda_graph_batch),
                num_rows,
                full.shape[0],
                time.time_ns(),
            )
        )
        f.write(self._digest_layer_flags.tobytes())
        f.write(row_flags.tobytes())
        f.write(_row_requests(forward_batch, num_rows).tobytes())
        f.write(_per_row(forward_batch.input_ids, num_rows, "<i4").tobytes())
        f.write(_per_row(forward_batch.positions, num_rows, "<i8").tobytes())
        f.write(digests.astype("<i8", copy=False).tobytes())
        f.write(full.astype("<i4", copy=False).tobytes())
        # A killed server leaves whole records.
        f.flush()
        self._digest_forward += 1
        self._digest_layer_flags[:] = 0

    def destroy(self):
        if self._digest_file is not None:
            self._digest_file.close()
            self._digest_file = None
        super().destroy()
