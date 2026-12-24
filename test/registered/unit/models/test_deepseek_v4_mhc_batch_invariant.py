"""Batch-invariant mode keeps mHC post and combine-norm results independent of the row count."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.layernorm import hc_combine_norm as combine_norm
from sglang.kernels.ops.layernorm import mhc as mhc_kernels
from sglang.kernels.ops.layernorm import mhc_post_combine_norm_prefill as prefill_kernel
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Both sides of every row threshold the mHC kernels are selected by.
ROWS = (1, 8, 48, 49, 256, 257, 384, 385, 1024, 1025, 4095, 4096, 8192)

CFG = mhc.HcConfig(
    mult=4,
    sinkhorn_iters=4,
    eps=1e-5,
    rms_eps=1e-6,
    hidden=5120,
    pre_from_prev=True,
    cp_prefill=False,
)


# A Blackwell (sm100) host; every platform bit `post` and `_post_fusion` read.
PLATFORM = SimpleNamespace(
    is_blackwell=True, is_sm100=True, is_sm90=False, is_sm120=False
)


class _Launch:
    """Stands in for a Triton kernel: records the grid and launch options."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, kwargs["num_warps"]))


def _combine_norm_launches(rows: int, batch_invariant: bool, x=None):
    grid_split, prefill = _Launch(), _Launch()
    with (
        patch.object(
            combine_norm,
            "is_batch_invariant_mode_enabled",
            return_value=batch_invariant,
        ),
        patch.object(combine_norm, "_hc_combine_norm", grid_split),
        patch.object(combine_norm, "_hc_combine_norm_prefill", prefill),
    ):
        combine_norm.hc_combine_norm(
            torch.empty((rows, 20480), dtype=torch.bfloat16) if x is None else x,
            torch.empty((rows, 4)),
            torch.empty(5120, dtype=torch.bfloat16),
            1e-6,
        )
    return grid_split.calls, prefill.calls


def _post_kernel(rows: int, batch_invariant: bool) -> str:
    """Name of the kernel one sublayer boundary runs its post through."""
    kernels = {
        "split_h": Mock(return_value=torch.empty(0)),
        "generic": Mock(return_value=torch.empty(0)),
        "decode_fused": Mock(return_value=(torch.empty(0), torch.empty(0), None, None)),
        "prefill_fused": Mock(return_value=(torch.empty(0), torch.empty(0))),
    }
    boundary = mhc.HcNextBoundary(
        norm=SimpleNamespace(
            weight=torch.empty(5120, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        accepts_mxfp8=False,
        norm_fusable=True,
        extend=True,
    )
    with (
        patch.object(
            mhc, "is_batch_invariant_mode_enabled", return_value=batch_invariant
        ),
        patch.object(mhc, "get_platform", return_value=PLATFORM),
        patch.object(mhc, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)),
        patch.object(mhc, "mhc_post_split_h", kernels["split_h"]),
        patch.object(mhc_kernels, "mhc_post", kernels["generic"]),
        patch.object(mhc, "mhc_post_combine_norm_decode", kernels["decode_fused"]),
        patch.object(
            prefill_kernel, "mhc_post_combine_norm_prefill", kernels["prefill_fused"]
        ),
    ):
        mhc._post_fusion(
            SimpleNamespace(cfg=CFG),
            torch.empty((rows, 5120), dtype=torch.bfloat16),
            torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
            (torch.empty((rows, 4)), torch.empty((rows, 4)), torch.empty((rows, 4, 4))),
            boundary,
        )
    called = [name for name, kernel in kernels.items() if kernel.called]
    assert len(called) == 1, called
    return called[0]


class TestMhcKernelChoiceBatchInvariant(unittest.TestCase):
    def test_combine_norm_keeps_the_eight_warp_kernel_at_every_row_count(self):
        for rows in ROWS:
            with self.subTest(rows=rows):
                grid_split, prefill = _combine_norm_launches(rows, True)
                self.assertEqual(prefill, [])
                self.assertEqual([warps for _, warps in grid_split], [8])

    def test_combine_norm_default_still_switches_at_4096_rows(self):
        for rows in ROWS:
            with self.subTest(rows=rows):
                grid_split, prefill = _combine_norm_launches(rows, False)
                if rows >= 4096:
                    self.assertEqual((grid_split, prefill), ([], [((rows,), 4)]))
                else:
                    self.assertEqual(prefill, [])
                    self.assertEqual([warps for _, warps in grid_split], [8])

    def test_combine_norm_refuses_rows_past_the_grid_split_32_bit_offsets(self):
        # Shape and strides only: this many rows of 20480 would be 4 GiB.
        rows = 2**31 // 20480 + 1
        unallocated = SimpleNamespace(
            shape=(rows, 20480),
            dtype=torch.bfloat16,
            device="cpu",
            stride=lambda dim: (20480, 1)[dim],
        )
        with self.assertRaisesRegex(AssertionError, "grid-split"):
            _combine_norm_launches(rows, True, unallocated)

    def test_post_switches_only_between_the_bitwise_equal_kernels(self):
        """Neither fused kernel runs; `split_h` and the generic post give the same bits."""
        for rows in ROWS:
            with self.subTest(rows=rows):
                self.assertEqual(
                    _post_kernel(rows, True), "split_h" if rows <= 384 else "generic"
                )

    def test_post_default_selection_is_unchanged(self):
        for rows in ROWS:
            with self.subTest(rows=rows):
                expected = (
                    "decode_fused"
                    if rows <= mhc.DECODE_POST_COMBINE_MAX_ROWS
                    else "prefill_fused"
                    if rows >= 4096
                    else "generic"
                )
                self.assertEqual(_post_kernel(rows, False), expected)

    def test_plain_post_keeps_the_narrow_batch_kernel_in_both_modes(self):
        """`post` itself, which the decode fusion hides above at these rows."""
        for rows, batch_invariant, expected in (
            (384, False, "split_h"),
            (385, False, "generic"),
            (384, True, "split_h"),
            (385, True, "generic"),
        ):
            split_h, generic = Mock(), Mock()
            with (
                self.subTest(rows=rows, batch_invariant=batch_invariant),
                patch.object(
                    mhc,
                    "is_batch_invariant_mode_enabled",
                    return_value=batch_invariant,
                ),
                patch.object(mhc, "get_platform", return_value=PLATFORM),
                patch.object(mhc, "mhc_post_split_h", split_h),
                patch.object(mhc_kernels, "mhc_post", generic),
            ):
                mhc.post(
                    CFG,
                    torch.empty((rows, 5120), dtype=torch.bfloat16),
                    torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                    torch.empty((rows, 4)),
                    torch.empty((rows, 4, 4)),
                )
            self.assertEqual(
                (split_h.called, generic.called),
                (expected == "split_h", expected == "generic"),
            )


if __name__ == "__main__":
    unittest.main()
