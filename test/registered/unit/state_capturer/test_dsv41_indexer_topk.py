"""Unit tests for DeepSeek-V4.1 indexer top-k layer mapping, slot translation, and SGIT codec."""

import importlib.util
import os
import sys
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zstandard

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CODEC_PATH = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/state_capturer/indexer_topk_codec.py"
)
_SPEC = importlib.util.spec_from_file_location("indexer_topk_codec", _CODEC_PATH)
_CODEC = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _CODEC
_SPEC.loader.exec_module(_CODEC)


class TestDSV41IndexerTopkCodec(unittest.TestCase):
    def test_empty_and_partial_rows_roundtrip(self):
        enc = _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)
        empty = np.empty((0, 8, 512), dtype=np.int32)
        payload = enc.encode(empty)
        self.assertTrue(_CODEC.is_zstd_indexer_topk(payload))
        decoded = _CODEC.decode_indexer_topk(payload)
        self.assertEqual(decoded.shape, (0, 8, 512))

        rows = np.full((130, 8, 512), -1, dtype=np.int32)
        rng = np.random.default_rng(7)
        for t in range(130):
            for l_idx in range(8):
                ratio = 2 if l_idx < 4 else 1
                vis = (t + 1) // ratio
                k = min(512, vis)
                if k > 0:
                    vals = rng.choice(vis, size=k, replace=False).astype(np.int32)
                    rng.shuffle(vals)
                    rows[t, l_idx, :k] = vals

        payload = enc.encode(rows)
        _, num_layers, top_k, chunks = _CODEC.unpack_sgit_chunks(enc.encode_bytes(rows))
        self.assertEqual((num_layers, top_k), (8, 512))
        self.assertEqual(
            [c for c, _ in chunks], [_CODEC.CHUNK_ROWS, _CODEC.CHUNK_ROWS, 2]
        )
        np.testing.assert_array_equal(
            _CODEC.decode_indexer_topk(payload),
            _CODEC.canonicalize_indexer_rows(rows),
        )

    def test_parallel_chunks_match_a_serial_encode(self):
        rng = np.random.default_rng(11)
        num_rows, num_layers, top_k = 64 * 40 + 5, 8, 512
        rows = np.full((num_rows, num_layers, top_k), -1, dtype=np.int32)
        # Each row keeps most of the row before it, as captured rows do.
        current = np.sort(
            rng.choice(60_000, size=(num_layers, top_k), replace=False), axis=-1
        )
        for t in range(num_rows):
            for l_idx in range(num_layers):
                keep = current[l_idx][rng.random(top_k) < 0.7]
                fresh = np.setdiff1d(rng.choice(60_000, size=top_k), keep)
                merged = np.concatenate([keep, fresh[: top_k - keep.size]])
                current[l_idx, : merged.size] = np.sort(merged)
                rows[t, l_idx, : merged.size] = current[l_idx, : merged.size]

        enc = _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)
        canonical = _CODEC.canonicalize_indexer_rows(rows)
        for count in (1, 63, 64, 65, 129, num_rows):
            compressor = zstandard.ZstdCompressor(level=1)
            serial = _CODEC._HEADER.pack(
                b"SGIT", 1, 0, num_layers, top_k, _CODEC.CHUNK_ROWS, count
            ) + b"".join(
                _CODEC.encode_indexer_chunk(
                    canonical[start : min(start + _CODEC.CHUNK_ROWS, count)],
                    compressor,
                )
                for start in range(0, count, _CODEC.CHUNK_ROWS)
            )
            # Twice: worker threads reuse their compressors across requests.
            self.assertEqual(enc.encode_bytes(rows[:count]), serial)
            self.assertEqual(enc.encode_bytes(rows[:count]), serial)
        np.testing.assert_array_equal(
            _CODEC.decode_indexer_topk(enc.encode(rows)), canonical
        )

    def test_packed_rows_are_unpacked_before_they_are_encoded(self):
        """The scheduler sends an Elias-Fano row as its uint32 words."""

        def unpack(words, topk):
            topk.copy_(words[:, :1] + torch.arange(512, dtype=torch.int32))

        words = np.arange(3 * 2 * 176, dtype=np.uint32).reshape(3, 2, 176)
        topk = (words[..., :1] + np.arange(512)).astype(np.int32)
        with patch.object(_CODEC, "_ef_unpack", unpack):
            np.testing.assert_array_equal(_CODEC.unpack_indexer_rows(words), topk)
            for encoding in (_CODEC.BASE64_INT32, _CODEC.ZSTD):
                enc = _CODEC.IndexerTopkEncoder(encoding)
                self.assertEqual(enc.encode(words), enc.encode(topk))
                self.assertEqual(enc.encode(torch.from_numpy(words)), enc.encode(topk))
        # Neither top-k rows nor zero rows load the codec.
        self.assertIs(_CODEC.unpack_indexer_rows(topk), topk)
        self.assertEqual(_CODEC.unpack_indexer_rows(words[:0]).shape, (0, 2, 512))
        with pytest.raises(ValueError, match="176 words wide"):
            _CODEC.unpack_indexer_rows(np.zeros((1, 2, 0), dtype=np.uint32))
        with pytest.raises(ValueError, match="176 words wide"):
            _CODEC.IndexerTopkEncoder().encode(topk.astype(np.uint32))

    def test_base64_int32_not_misdetected_as_sgit(self):
        enc = _CODEC.IndexerTopkEncoder(_CODEC.BASE64_INT32)
        rows = np.zeros((4, 8, 16), dtype=np.int32)
        self.assertFalse(_CODEC.is_zstd_indexer_topk(enc.encode(rows)))

    def test_rejects_duplicate_and_invalid_negative_ids(self):
        bad_neg = np.array([[[-2, -1]]], dtype=np.int32)
        with pytest.raises(ValueError, match="outside"):
            _CODEC.canonicalize_indexer_rows(bad_neg)

        dup = np.array([[[5, 5, -1]]], dtype=np.int32)
        with pytest.raises(ValueError, match="duplicate"):
            _CODEC.canonicalize_indexer_rows(dup)


def _captured_rows(seed, num_rows, num_layers=2, start=500, max_id=None):
    """Canonical int32 [num_rows, num_layers, 512] as captured: row t selects
    among ``start + t + 1`` positions, all of them while there are at most 512,
    and keeps most of the row before it."""
    rng = np.random.default_rng(seed)
    rows = np.full((num_rows, num_layers, 512), -1, dtype=np.int32)
    for layer in range(num_layers):
        current = np.empty(0, dtype=np.int64)
        for t in range(num_rows):
            visible = start + t + 1
            if visible <= 512:
                current = np.arange(visible)
            else:
                keep = current[rng.random(current.size) < 0.8]
                fresh = np.setdiff1d(
                    rng.choice(max_id or visible, size=512, replace=False), keep
                )
                rng.shuffle(fresh)
                current = np.sort(np.concatenate([keep, fresh[: 512 - keep.size]]))
            rows[t, layer, : current.size] = current
    return rows


def _ef_words(rows):
    """Canonical int32 [..., 512] rows as the uint32 [..., 176] Elias-Fano words
    the scheduler sends: 512 low bytes, then a 1536-bit bitmap whose i-th set
    bit is at ``(value >> 8) + i``, with padding as ``value >> 8 == 1024``."""
    flat = rows.reshape(-1, 512)
    valid = flat >= 0
    low = np.where(valid, flat & 0xFF, 0).astype(np.uint8)
    position = np.where(valid, flat >> 8, 1024).astype(np.int64) + np.arange(512)
    bits = np.zeros((flat.shape[0], 1536), dtype=np.uint8)
    np.put_along_axis(bits, position, 1, axis=1)
    bitmap = np.packbits(bits, axis=1, bitorder="little")
    words = np.concatenate([low, bitmap], axis=1).view("<u4")
    return words.reshape(*rows.shape[:-1], 176)


def _encoder(native):
    with patch.dict(os.environ, {_CODEC.NATIVE_ENCODE_ENV: "1" if native else "0"}):
        return _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)


class TestIndexerTopkChunkKernel(unittest.TestCase):
    """The chunk kernel encodes the bytes the NumPy encode does."""

    def _kernel_encoder(self):
        if _CODEC.load_sgit_encode_chunk() is None:
            self.skipTest("the host JIT toolchain is unavailable")
        return _encoder(native=True)

    def _assert_kernel_matches_numpy(self, sent, rows):
        kernel, numpy_only = self._kernel_encoder(), _encoder(native=False)
        expected = numpy_only.encode_bytes(sent)
        with patch.object(kernel, "_encode_numpy", side_effect=AssertionError):
            # Twice: worker threads reuse their payload buffers and compressors.
            self.assertEqual(kernel.encode_bytes(sent), expected)
            self.assertEqual(kernel.encode_bytes(sent), expected)
        np.testing.assert_array_equal(_CODEC.decode_indexer_topk_bytes(expected), rows)

    def test_one_chunk_and_chunk_boundaries(self):
        rows = _captured_rows(0, 200)
        # A layer without a selection yet, one that then loses it, and a row
        # that shares nothing with the row before it.
        rows[:3, 1] = -1
        rows[70, 0] = -1
        rows[128, 1] = np.arange(1000, 1512)
        words = _ef_words(rows)
        for count in (1, 2, 63, 64, 65, 127, 128, 129, 200):
            with self.subTest(count=count):
                self._assert_kernel_matches_numpy(rows[:count], rows[:count])
                self._assert_kernel_matches_numpy(words[:count], rows[:count])
        self._assert_kernel_matches_numpy(torch.from_numpy(rows), rows)
        self._assert_kernel_matches_numpy(torch.from_numpy(words), rows)
        # A view that is not contiguous.
        self._assert_kernel_matches_numpy(rows[::2], rows[::2])

    def test_other_shapes_and_the_largest_ids(self):
        # Ids up to the largest an Elias-Fano row holds, then the largest valid.
        rows = _captured_rows(1, 70, num_layers=3, start=300_000, max_id=1 << 18)
        rows[-1, :, -1] = (1 << 18) - 1
        self._assert_kernel_matches_numpy(_ef_words(rows), rows)
        rows[-1, :, -1] = (1 << 30) - 1
        self._assert_kernel_matches_numpy(rows, rows)
        narrow = np.sort(_captured_rows(2, 66, num_layers=5)[..., :13], axis=-1)
        narrow[:, :, 11:] = -1
        self._assert_kernel_matches_numpy(narrow, narrow)
        one = np.arange(3, dtype=np.int32).reshape(3, 1, 1) - 1
        self._assert_kernel_matches_numpy(one, one)

    def test_rows_left_to_numpy(self):
        kernel, numpy_only = self._kernel_encoder(), _encoder(native=False)
        rows = _captured_rows(3, 150)
        unsorted = rows.copy()
        unsorted[140, 1] = unsorted[140, 1, ::-1]  # In the third chunk.
        padded_first = rows.copy()
        padded_first[2, 0, 0] = -1
        for name, sent in (
            ("no rows", rows[:0]),
            ("no rows packed", _ef_words(rows)[:0]),
            ("unsorted", unsorted),
            ("padding before an id", padded_first),
            ("int64", rows.astype(np.int64)),
        ):
            with self.subTest(name):
                self.assertEqual(
                    kernel.encode_bytes(sent), numpy_only.encode_bytes(sent)
                )
        duplicate = rows.copy()
        duplicate[100, 0, 7] = duplicate[100, 0, 6]
        below = rows.copy()
        below[100, 0, 0] = -2
        above = rows.copy()
        above[100, 0, -1] = 1 << 30
        unwritten = _ef_words(rows)
        unwritten[100, 1] = 0
        for name, sent, error in (
            ("duplicate", duplicate, "duplicate valid indices"),
            ("below", below, "outside"),
            ("above", above, "outside"),
            ("unwritten packed row", unwritten, "Invalid indexer EF row"),
            ("2D", rows[0], "must be 3D"),
            ("packed width", rows.astype(np.uint32), "176 words wide"),
        ):
            with self.subTest(name):
                messages = []
                for encoder in (kernel, numpy_only):
                    with pytest.raises(Exception, match=error) as raised:
                        encoder.encode_bytes(sent)
                    messages.append((raised.type, str(raised.value)))
                self.assertEqual(messages[0], messages[1])

    def test_requests_encoding_at_once_keep_their_own_bytes(self):
        """The detokenizer encodes several requests at a time on one encoder."""
        kernel, numpy_only = self._kernel_encoder(), _encoder(native=False)
        requests = [
            _ef_words(_captured_rows(seed, count))
            for seed, count in enumerate((300, 1, 64, 129, 5, 200, 65, 2))
        ]
        expected = [numpy_only.encode(sent) for sent in requests]
        with ThreadPoolExecutor(4) as pool:
            for _ in range(3):
                self.assertEqual(list(pool.map(kernel.encode, requests)), expected)

    def test_encodes_with_numpy_when_the_kernel_does_not_load(self):
        rows = _captured_rows(4, 70)
        expected = _encoder(native=False).encode_bytes(rows)
        with (
            patch.object(_CODEC, "_sgit_encode_chunk", None),
            patch.object(_CODEC, "_sgit_encode_chunk_failed", False),
            patch(
                "sglang.kernels.jit.utils.load_jit", side_effect=OSError("no compiler")
            ) as load_jit,
        ):
            encoder = _encoder(native=True)
            with self.assertLogs(_CODEC.logger, level="WARNING") as logs:
                self.assertEqual(encoder.encode_bytes(rows), expected)
            # It is neither built nor reported again.
            self.assertEqual(encoder.encode_bytes(rows), expected)
            self.assertIsNone(_CODEC.load_sgit_encode_chunk())
        self.assertEqual(load_jit.call_count, 1)
        self.assertEqual(len(logs.records), 1)

    def test_the_switch_encodes_with_numpy_alone(self):
        rows = _captured_rows(5, 70)
        with patch.object(_CODEC, "load_sgit_encode_chunk", side_effect=AssertionError):
            for value in ("0", "false"):
                with patch.dict(os.environ, {_CODEC.NATIVE_ENCODE_ENV: value}):
                    encoder = _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)
                np.testing.assert_array_equal(
                    _CODEC.decode_indexer_topk(encoder.encode(rows)), rows
                )
            # Neither does the base64_int32 format use the kernel.
            encoder = _CODEC.IndexerTopkEncoder(_CODEC.BASE64_INT32)
            self.assertEqual(encoder.encode_bytes(rows), rows.tobytes())


class TestPageIndicesToRawIndices(unittest.TestCase):
    def test_translates_slots_with_zero_padded_unused_pages(self):
        page_size = 64
        page_table = torch.tensor(
            [
                [5, 0, 9, 0, 0],
                [2, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        compressed_seq_lens = torch.tensor([130, 10], dtype=torch.int32)
        out_page_indices = torch.tensor(
            [
                [0 * 64 + 7, 9 * 64 + 1, 5 * 64 + 63, -1],
                [2 * 64 + 9, 2 * 64 + 11, 0 * 64 + 0, -1],
            ],
            dtype=torch.int32,
        )
        metadata = types.SimpleNamespace(
            compressed_seq_lens=compressed_seq_lens,
            page_table=page_table,
            compressed_page_size=page_size,
        )

        seq_lens = metadata.compressed_seq_lens.reshape(-1)
        rows = seq_lens.shape[0]
        table = metadata.page_table[:rows]
        num_pages = table.shape[1]
        valid_pages = (seq_lens[:, None] + page_size - 1) // page_size
        cols = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)
        masked_table = torch.where(
            cols < valid_pages, table, torch.iinfo(torch.int32).max
        )
        sorted_pages, orig_p = masked_table.sort(dim=-1)
        clamped = out_page_indices.clamp_min(0)
        phys_pages = torch.div(clamped, page_size, rounding_mode="floor")
        in_page = clamped % page_size
        found = torch.searchsorted(sorted_pages, phys_pages).clamp_max(num_pages - 1)
        logical_page = orig_p.gather(1, found)
        raw_pos = logical_page * page_size + in_page
        valid = (
            (out_page_indices >= 0)
            & (sorted_pages.gather(1, found) == phys_pages)
            & (raw_pos < seq_lens[:, None])
        )
        raw = torch.where(valid, raw_pos.to(torch.int32), -1)

        expected = torch.tensor(
            [
                [1 * 64 + 7, 2 * 64 + 1, 0 * 64 + 63, -1],
                [0 * 64 + 9, -1, -1, -1],
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(raw, expected)


if __name__ == "__main__":
    unittest.main()
