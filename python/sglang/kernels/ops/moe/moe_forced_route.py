"""Routed-experts forcing of one MoE gate's output in a single launch.

``apply_forced_routing`` in ``sglang.srt.state_capturer.routed_experts_forcing``
is the reference: over twenty launch-latency-bound eager kernels per MoE layer
of every forward that recomputes held rows. This kernel makes the same decision
per row (replace a masked row whose forced experts are not the gate's, as
multisets) and writes the same ids. A replaced row's weights are the reference's
formula in fp32, evaluated in this kernel's order: they agree with the eager
ones to rounding, not bit for bit. Every other row and every fused shared-expert
column is copied through unchanged.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# The gates whose weights depend only on the chosen experts' own logits.
_SCORING_FUNC_MAP = {"sigmoid": 0, "sqrtsoftplus": 1}
# The ones ``covered`` hands to the kernel. ``tl.sigmoid`` lowers the fp32 exp
# to ``x * log2(e)`` and an approximate ``ex2`` where ``torch.sigmoid`` takes
# the exact one, so a replaced sigmoid row's weights drift from the eager ones
# as ``|logit|`` grows: up to 29 fp32 steps measured (sqrtsoftplus, on
# ``libdevice.exp``: 5). Sigmoid gates therefore keep the eager path.
_COVERED_SCORING_FUNCS = ("sqrtsoftplus",)
_LOGIT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_BLOCK_M = 16


@triton.jit
def _forced_route_kernel(
    logits_ptr,  # [M, N] raw router logits, fp32/fp16/bf16
    ids_ptr,  # [M, K_TOTAL] int32, the gate's ids
    weights_ptr,  # [M, K_TOTAL] fp32, the gate's weights
    forced_ptr,  # [M, K] int32, the forced routed experts
    mask_ptr,  # [M] uint8, nonzero where the row is forced
    out_ids_ptr,  # [M, K_TOTAL] int32
    out_weights_ptr,  # [M, K_TOTAL] fp32
    M,
    num_experts,
    routed_scaling_factor,
    stride_lm,
    stride_ln,
    stride_im,
    stride_ik,
    stride_wm,
    stride_wk,
    stride_fm,
    stride_fk,
    stride_mask,
    K: tl.constexpr,  # routed experts per row
    K_TOTAL: tl.constexpr,  # K plus the fused shared-expert columns
    BLOCK_K: tl.constexpr,  # >= K_TOTAL, power of 2
    BLOCK_M: tl.constexpr,  # rows per program
    SCORING_FUNC: tl.constexpr,  # 0 = sigmoid, 1 = sqrtsoftplus
    RENORMALIZE: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    live_m = offs_m < M
    rows = offs_m.to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)  # [BLOCK_K]
    routed_k = offs_k < K
    total_k = offs_k < K_TOTAL

    gate_mask = live_m[:, None] & total_k[None, :]
    gate_ids = tl.load(
        ids_ptr + rows[:, None] * stride_im + offs_k[None, :] * stride_ik,
        mask=gate_mask,
        other=-1,
    )
    gate_weights = tl.load(
        weights_ptr + rows[:, None] * stride_wm + offs_k[None, :] * stride_wk,
        mask=gate_mask,
        other=0.0,
    )
    forced = tl.load(
        forced_ptr + rows[:, None] * stride_fm + offs_k[None, :] * stride_fk,
        mask=live_m[:, None] & routed_k[None, :],
        other=-1,
    )
    forcing = tl.load(mask_ptr + rows * stride_mask, mask=live_m, other=0) != 0

    # The forced and the gate's routed experts are the same multiset iff every
    # forced id occurs as often among the gate's as among the forced ones.
    routed_j = routed_k[None, None, :]
    among_forced = (forced[:, :, None] == forced[:, None, :]) & routed_j
    among_gate = (forced[:, :, None] == gate_ids[:, None, :]) & routed_j
    uneven = tl.sum(among_forced.to(tl.int32), axis=2) != tl.sum(
        among_gate.to(tl.int32), axis=2
    )
    differs = tl.max((uneven & routed_k[None, :]).to(tl.int32), axis=1) > 0
    take = (forcing & differs)[:, None] & routed_k[None, :]  # [BLOCK_M, BLOCK_K]

    # Only a replaced row reads its logits. An id outside the experts reads
    # none and poisons its weight: the eager gather asserts on the device there.
    in_range = (forced >= 0) & (forced < num_experts)
    read = take & in_range
    logits = tl.load(
        logits_ptr
        + rows[:, None] * stride_lm
        + tl.where(read, forced, 0).to(tl.int64) * stride_ln,
        mask=read,
        other=0.0,
    ).to(tl.float32)
    if SCORING_FUNC == 0:
        scores = tl.sigmoid(logits)
    else:
        # torch.nn.functional.softplus (beta 1, threshold 20), then sqrt.
        scores = libdevice.sqrt(
            tl.where(logits > 20.0, logits, libdevice.log1p(libdevice.exp(logits)))
        )
    scores = tl.where(read, scores, 0.0)
    if RENORMALIZE:
        total = tl.sum(scores, axis=1)[:, None]
        scores = scores / tl.where(total > 0.0, total, 1.0)
        if APPLY_SCALE:
            scores = scores * routed_scaling_factor
    scores = tl.where(in_range, scores, float("nan"))

    tl.store(
        out_ids_ptr + rows[:, None] * K_TOTAL + offs_k[None, :],
        tl.where(take, forced, gate_ids),
        mask=gate_mask,
    )
    tl.store(
        out_weights_ptr + rows[:, None] * K_TOTAL + offs_k[None, :],
        tl.where(take, scores, gate_weights),
        mask=gate_mask,
    )


def covered(
    *,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    router_logits: torch.Tensor,
    forced_ids: torch.Tensor,
    mask: torch.Tensor,
    scoring_func: str,
) -> bool:
    """Whether :func:`moe_forced_route` serves this gate output. Metadata only."""
    return (
        scoring_func in _COVERED_SCORING_FUNCS
        and topk_ids.is_cuda
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and forced_ids.dtype == torch.int32
        and mask.dtype == torch.bool
        and router_logits.dtype in _LOGIT_DTYPES
        and topk_ids.dim() == router_logits.dim() == forced_ids.dim() == 2
        and mask.dim() == 1
        and topk_ids.shape == topk_weights.shape
        and topk_ids.shape[1] >= forced_ids.shape[1]
        and router_logits.shape[0] == forced_ids.shape[0] == topk_ids.shape[0]
    )


def moe_forced_route(
    *,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    router_logits: torch.Tensor,
    forced_ids: torch.Tensor,
    mask: torch.Tensor,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: Optional[float],
    apply_routed_scaling_factor_on_output: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``apply_forced_routing`` for the inputs :func:`covered` accepts: new
    ``(ids, weights)``; the inputs are left as they are."""
    num_rows, k_total = topk_ids.shape
    out_ids = torch.empty_like(topk_ids, memory_format=torch.contiguous_format)
    out_weights = torch.empty_like(topk_weights, memory_format=torch.contiguous_format)
    if num_rows == 0:
        return out_ids, out_weights
    apply_scale = (
        apply_routed_scaling_factor_on_output and routed_scaling_factor is not None
    )
    _forced_route_kernel[(triton.cdiv(num_rows, _BLOCK_M),)](
        router_logits,
        topk_ids,
        topk_weights,
        forced_ids,
        mask.view(torch.uint8),
        out_ids,
        out_weights,
        num_rows,
        router_logits.shape[1],
        float(routed_scaling_factor) if apply_scale else 1.0,
        router_logits.stride(0),
        router_logits.stride(1),
        topk_ids.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        forced_ids.stride(0),
        forced_ids.stride(1),
        mask.stride(0),
        K=forced_ids.shape[1],
        K_TOTAL=k_total,
        BLOCK_K=triton.next_power_of_2(k_total),
        BLOCK_M=_BLOCK_M,
        SCORING_FUNC=_SCORING_FUNC_MAP[scoring_func],
        RENORMALIZE=bool(renormalize),
        APPLY_SCALE=bool(renormalize and apply_scale),
        num_warps=1,
    )
    return out_ids, out_weights
