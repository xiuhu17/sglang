#pragma once

#include <sgl_kernel/tensor.h>

#include <tvm/ffi/container/tensor.h>

#include "indexer_ef.h"
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sglang::indexer_sgit {

static_assert(std::endian::native == std::endian::little, "SGIT payloads are little-endian");

inline constexpr int32_t kMaxIndexId = (1 << 30) - 1;
inline constexpr int64_t kMaxChunkRows = 64;
inline constexpr int64_t kEfWords = 176;
inline constexpr int64_t kEfTopK = 512;

// The valid entries of a canonical row: strictly ascending ids in
// [0, kMaxIndexId], then only -1. -1 if the row is not canonical.
inline int64_t count_canonical(const int32_t* row, int64_t top_k) {
  int64_t n = 0;
  int32_t prev = -1;
  for (; n < top_k; ++n) {
    const int32_t v = row[n];
    if (v == -1) break;
    if (v <= prev || v > kMaxIndexId) return -1;
    prev = v;
  }
  for (int64_t i = n; i < top_k; ++i) {
    if (row[i] != -1) return -1;
  }
  return n;
}

// Byte plane b of ``count`` little-endian u32s, for b = 0..3.
inline uint8_t* byte_shuffle(const uint32_t* values, int64_t count, uint8_t* dst) {
  for (int b = 0; b < 4; ++b) {
    const int shift = 8 * b;
    for (int64_t i = 0; i < count; ++i)
      dst[i] = static_cast<uint8_t>(values[i] >> shift);
    dst += count;
  }
  return dst;
}

// The uncompressed SGIT v1 payload of rows [row_begin, row_begin + chunk_rows),
// byte for byte what indexer_topk_codec.encode_indexer_chunk compresses:
//   u16 keyframe counts [L], byte-shuffled keyframe gap-deltas,
//   retention bitmaps [L * (c - 1), ceil(K / 8)], u16 added counts [L * (c - 1)],
//   byte-shuffled gap-deltas of the added entries.
// ``rows`` is [num_rows * L, K] top-k, or with ``packed`` [num_rows * L, 176]
// Elias-Fano words. Returns the payload's bytes, or -1 if a row is not canonical
// or does not unpack: the caller then encodes as it did without this kernel,
// which sorts such rows or raises on them.
inline int64_t encode_chunk(
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView out,
    int64_t row_begin,
    int64_t chunk_rows,
    int64_t num_layers,
    int64_t packed) {
  using namespace host;
  SymbolicSize total{"rows"}, width{"width"}, capacity{"capacity"};
  TensorMatcher({total, width}).with_dtype<int32_t>().with_device<kDLCPU>().verify(rows);
  TensorMatcher({capacity}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(out);
  const int64_t w = width.unwrap();
  const int64_t top_k = packed ? kEfTopK : w;
  const int64_t c = chunk_rows;
  const int64_t num = num_layers;
  RuntimeCheck(!packed || w == kEfWords, "packed indexer rows must be ", kEfWords, " words wide, got ", w);
  RuntimeCheck(c >= 1 && c <= kMaxChunkRows, "chunk row count must be in 1..", kMaxChunkRows, ", got ", c);
  RuntimeCheck(num >= 1 && top_k >= 1 && top_k <= 0xFFFF, "invalid indexer shape (", c, ", ", num, ", ", top_k, ")");
  RuntimeCheck(
      row_begin >= 0 && row_begin <= total.unwrap() / num - c,
      "rows [",
      row_begin,
      ", ",
      row_begin + c,
      ") exceed the ",
      total.unwrap(),
      " row-layers given");

  const int64_t steps = num * (c - 1);
  const int64_t bitmap_bytes = (top_k + 7) / 8;
  const int64_t max_bytes = num * (2 + 4 * top_k) + steps * (bitmap_bytes + 2 + 4 * top_k);
  RuntimeCheck(capacity.unwrap() >= max_bytes, "output of ", capacity.unwrap(), " bytes is under ", max_bytes);

  thread_local std::vector<int32_t> unpacked;
  thread_local std::vector<uint32_t> deltas;
  unpacked.resize(2 * top_k);
  deltas.resize((steps > num ? steps : num) * top_k);

  auto decode_row = indexer_ef::decode;
#if defined(__x86_64__)
  if (packed && __builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("popcnt"))
    decode_row = indexer_ef::decode_avx512;
#endif
  const auto* base = static_cast<const int32_t*>(rows.data_ptr());
  // The canonical row (t, layer) and its valid count, unpacked into ``buf`` if packed.
  const auto load = [&](int64_t t, int64_t layer, int32_t* buf, int64_t* count) -> const int32_t* {
    const int32_t* src = base + ((row_begin + t) * num + layer) * w;
    if (packed) {
      if (!decode_row(reinterpret_cast<const uint32_t*>(src), buf)) {
        *count = -1;
        return buf;
      }
      src = buf;
    }
    *count = count_canonical(src, top_k);
    return src;
  };

  auto* dst = static_cast<uint8_t*>(out.data_ptr());

  // 1. Keyframe row t = 0 of every layer.
  auto* kf_counts = dst;
  int64_t num_kf = 0;
  for (int64_t layer = 0; layer < num; ++layer) {
    int64_t n;
    const int32_t* row = load(0, layer, unpacked.data(), &n);
    if (n < 0) return -1;
    const auto n16 = static_cast<uint16_t>(n);
    std::memcpy(kf_counts + 2 * layer, &n16, 2);
    int32_t prev = -1;
    for (int64_t i = 0; i < n; ++i) {
      deltas[num_kf++] = static_cast<uint32_t>(row[i] - prev - 1);
      prev = row[i];
    }
  }
  dst = byte_shuffle(deltas.data(), num_kf, dst + 2 * num);
  if (c == 1) return dst - static_cast<uint8_t*>(out.data_ptr());

  // 2. Rows 1..c-1, layer-major: which entries of row t - 1 row t retains, and
  //    the entries it adds.
  auto* bitmaps = dst;
  auto* added_counts = bitmaps + steps * bitmap_bytes;
  std::memset(bitmaps, 0, steps * bitmap_bytes);
  int64_t num_added = 0;
  int32_t* prev_buf = unpacked.data();
  int32_t* curr_buf = unpacked.data() + top_k;
  for (int64_t layer = 0; layer < num; ++layer) {
    int64_t num_prev;
    const int32_t* prev = load(0, layer, prev_buf, &num_prev);
    for (int64_t t = 1; t < c; ++t) {
      int64_t num_curr;
      const int32_t* curr = load(t, layer, curr_buf, &num_curr);
      if (num_curr < 0) return -1;
      const int64_t step = layer * (c - 1) + (t - 1);
      uint8_t* bitmap = bitmaps + step * bitmap_bytes;
      uint32_t* added = deltas.data() + num_added;
      int64_t i = 0, j = 0, n = 0;
      int32_t last = -1;
      // Both rows ascend, so one merge finds the common and the new entries.
      while (i < num_prev && j < num_curr) {
        const int32_t a = prev[i], b = curr[j];
        bitmap[i >> 3] |= static_cast<uint8_t>((a == b) << (i & 7));
        added[n] = static_cast<uint32_t>(b - last - 1);
        const bool is_new = b < a;
        n += is_new;
        last = is_new ? b : last;
        i += a <= b;
        j += b <= a;
      }
      for (; j < num_curr; ++j) {
        added[n++] = static_cast<uint32_t>(curr[j] - last - 1);
        last = curr[j];
      }
      const auto n16 = static_cast<uint16_t>(n);
      std::memcpy(added_counts + 2 * step, &n16, 2);
      num_added += n;
      if (packed) {
        std::swap(prev_buf, curr_buf);
        prev = prev_buf;
      } else {
        prev = curr;
      }
      num_prev = num_curr;
    }
  }
  dst = byte_shuffle(deltas.data(), num_added, added_counts + 2 * steps);
  return dst - static_cast<uint8_t*>(out.data_ptr());
}

}  // namespace sglang::indexer_sgit
