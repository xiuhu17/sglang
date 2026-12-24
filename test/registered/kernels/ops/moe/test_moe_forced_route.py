"""The one-launch forced gate must agree with the eager reference."""

from __future__ import annotations

import os
import sys

import pytest
import torch

from sglang.kernels.ops.moe import moe_forced_route as fused_op
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.state_capturer.routed_experts_forcing import apply_forced_routing
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=8, stage="base-b-kernel-unit", runner_config="1-gpu-small")

INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERPRETED else "cuda"
NUM_EXPERTS, TOPK = 384, 6
# The interpreter has no libdevice, which sqrtsoftplus goes through.
SCORING_FUNCS = [
    "sigmoid",
    pytest.param(
        "sqrtsoftplus",
        marks=pytest.mark.skipif(INTERPRETED, reason="libdevice needs a device"),
    ),
]
needs_cuda = pytest.mark.skipif(INTERPRETED, reason="needs a CUDA device")


def _gate(logits: torch.Tensor, num_shared: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-in gate output: the top logits, arbitrary weights, shared columns."""
    num_rows = logits.shape[0]
    ids = logits.float().topk(TOPK, dim=-1).indices.to(torch.int32)
    shared = torch.arange(num_shared, dtype=torch.int32, device=logits.device)
    ids = torch.cat([ids, (NUM_EXPERTS + shared).expand(num_rows, -1)], dim=1)
    weights = torch.rand(num_rows, TOPK + num_shared, device=logits.device)
    return ids, weights


def _forced(gate_ids: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Rows in turn: other experts, the gate's reordered, the gate's as they are."""
    forced = gate_ids[:, :TOPK].clone()
    other = torch.rand(
        forced[::3].shape[0], NUM_EXPERTS, device=forced.device, generator=generator
    )
    forced[::3] = other.topk(TOPK, dim=-1).indices.to(torch.int32)
    forced[1::3] = forced[1::3].flip(-1)
    return forced


def _case(num_rows: int, dtype: torch.dtype, num_shared: int, seed: int = 0) -> dict:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    # Logits on both sides of the softplus threshold of 20.
    logits = torch.randn(num_rows, NUM_EXPERTS, device=DEVICE, generator=g) * 12
    logits = logits.to(dtype)
    ids, weights = _gate(logits, num_shared)
    mask = torch.rand(num_rows, device=DEVICE, generator=g) < 0.7
    forced = _forced(ids, g)
    # Unforced rows are zero, as ForcingBatch holds them.
    forced[~mask] = 0
    return dict(
        topk_ids=ids,
        topk_weights=weights,
        router_logits=logits,
        forced_ids=forced,
        mask=mask,
    )


def _check_against_eager(inputs: dict, **gate) -> torch.Tensor:
    """Compare the two paths on ``inputs``; returns the rows the reference replaced."""
    before = {name: tensor.clone() for name, tensor in inputs.items()}
    eager_ids, eager_weights = apply_forced_routing(**inputs, **gate, fused=False)
    ids, weights = fused_op.moe_forced_route(**inputs, **gate)
    for name, tensor in inputs.items():
        assert torch.equal(tensor, before[name]), f"{name} was written"

    assert ids.dtype == eager_ids.dtype and weights.dtype == eager_weights.dtype
    assert torch.equal(ids, eager_ids)
    replaced = (eager_ids != inputs["topk_ids"]).any(-1)
    # Rows the reference leaves alone are the gate's, bit for bit.
    assert torch.equal(weights[~replaced], inputs["topk_weights"][~replaced])
    num_routed = inputs["forced_ids"].shape[1]
    assert torch.equal(weights[:, num_routed:], inputs["topk_weights"][:, num_routed:])
    torch.testing.assert_close(weights, eager_weights, rtol=2e-6, atol=0)
    return replaced


@pytest.mark.parametrize("scoring_func", SCORING_FUNCS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "renormalize,scale,on_output",
    [(True, 2.5, True), (True, 2.5, False), (True, None, True), (False, None, False)],
)
@pytest.mark.parametrize("num_shared", [0, 1])
def test_matches_eager_reference(
    scoring_func, dtype, renormalize, scale, on_output, num_shared
) -> None:
    if not renormalize and num_shared:
        pytest.skip("forcing does not mirror shared experts without renormalize")
    replaced = _check_against_eager(
        _case(1029, dtype, num_shared),
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=on_output,
    )
    # A third of the rows hold other experts; the mask forces 0.7 of them.
    assert 150 < int(replaced.sum()) < 330


@pytest.mark.parametrize("num_rows", [0, 1, 15, 16, 17])
def test_row_counts_around_a_block(num_rows: int) -> None:
    _check_against_eager(
        _case(num_rows, torch.float32, 1),
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    )


def test_strided_inputs() -> None:
    """Forced rows arrive as one layer's slice of ``[tokens, layers, top_k]``."""
    inputs = _case(203, torch.bfloat16, 1)
    layers = torch.zeros((203, 3, TOPK), dtype=torch.int32, device=DEVICE)
    layers[:, 1] = inputs["forced_ids"]
    inputs["forced_ids"] = layers[:, 1]
    for name in ("topk_ids", "topk_weights", "router_logits"):
        wide = inputs[name].repeat_interleave(2, dim=1)
        wide[:, 1::2] = 0
        inputs[name] = wide[::1, ::2]
    inputs["mask"] = inputs["mask"].repeat_interleave(2)[::2]
    assert not inputs["router_logits"].is_contiguous()
    _check_against_eager(
        inputs,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.5,
        apply_routed_scaling_factor_on_output=True,
    )


def test_repeated_ids_compare_as_multisets() -> None:
    """A repeated id never passes for the gate's set, on either side."""
    inputs = _case(4, torch.float32, 0)
    gate = inputs["topk_ids"]
    forced = gate.clone()
    forced[0, 1] = forced[0, 0]  # forced repeats one of the gate's experts
    gate[1, 1] = gate[1, 0]  # the gate's row repeats one of the forced experts
    forced[2] = forced[2, 0]  # all the same expert
    gate[3, 1], forced[3, 1] = gate[3, 0], forced[3, 0]  # the same repeat in both
    inputs["forced_ids"] = forced
    inputs["mask"] = torch.ones(4, dtype=torch.bool, device=DEVICE)
    replaced = _check_against_eager(
        inputs,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    )
    assert replaced.tolist() == [True, True, True, False]


def test_id_outside_the_experts_poisons_its_weight() -> None:
    """The eager gather asserts on the device; the kernel must not read there."""
    inputs = _case(8, torch.float32, 0)
    inputs["mask"][:] = True
    inputs["forced_ids"][2, 3] = NUM_EXPERTS
    inputs["forced_ids"][5, 0] = -1
    ids, weights = fused_op.moe_forced_route(
        **inputs,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    )
    assert torch.equal(ids[2], inputs["forced_ids"][2])
    bad = torch.zeros_like(weights, dtype=torch.bool)
    bad[2, 3] = bad[5, 0] = True
    assert torch.equal(weights.isnan(), bad)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forced_rows_weigh_like_the_sqrtsoftplus_log1p_gate(dtype) -> None:
    """Forcing the experts of the DeepSeek-V4.1 gate, in another order so that
    every row is replaced, must give the gate's own weights for them."""
    g = torch.Generator(device=DEVICE).manual_seed(0)
    logits = (torch.randn(4096, NUM_EXPERTS, device=DEVICE, generator=g) * 12).to(dtype)
    bias = torch.randn(NUM_EXPERTS, device=DEVICE, generator=g) * 0.1
    gate = dict(
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.5,
        apply_routed_scaling_factor_on_output=True,
    )
    weights, ids = moe_fused_gate(
        logits, bias, topk=TOPK, sqrtsoftplus_log1p=True, **gate
    )
    stale_ids, _ = _gate(-logits.float(), 0)

    forced_ids, forced_weights = fused_op.moe_forced_route(
        topk_ids=stale_ids,
        topk_weights=torch.zeros_like(weights),
        router_logits=logits,
        forced_ids=ids,
        mask=torch.ones(4096, dtype=torch.bool, device=DEVICE),
        **gate,
    )

    assert torch.equal(forced_ids, ids)
    torch.testing.assert_close(forced_weights, weights, rtol=2e-6, atol=0)


@needs_cuda
def test_apply_forced_routing_takes_the_kernel_only_where_it_covers() -> None:
    inputs = _case(64, torch.bfloat16, 1)
    gate = dict(
        renormalize=True,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    )
    assert fused_op.covered(**inputs, scoring_func="sqrtsoftplus")
    ids, weights = apply_forced_routing(
        **inputs, scoring_func="sqrtsoftplus", **gate, fused=True
    )
    kernel_ids, kernel_weights = fused_op.moe_forced_route(
        **inputs, scoring_func="sqrtsoftplus", **gate
    )
    assert torch.equal(ids, kernel_ids) and torch.equal(weights, kernel_weights)

    # softmax weights depend on every logit of the row: the reference serves it.
    assert not fused_op.covered(**inputs, scoring_func="softmax")
    ids, weights = apply_forced_routing(
        **inputs, scoring_func="softmax", **gate, fused=True
    )
    eager_ids, eager_weights = apply_forced_routing(
        **inputs, scoring_func="softmax", **gate, fused=False
    )
    assert torch.equal(ids, eager_ids) and torch.equal(weights, eager_weights)

    # sigmoid weights are too far from the eager ones on a B200: the reference too.
    assert not fused_op.covered(**inputs, scoring_func="sigmoid")
    ids, weights = apply_forced_routing(
        **inputs, scoring_func="sigmoid", **gate, fused=True
    )
    eager_ids, eager_weights = apply_forced_routing(
        **inputs, scoring_func="sigmoid", **gate, fused=False
    )
    assert torch.equal(ids, eager_ids) and torch.equal(weights, eager_weights)

    wide_ids = dict(inputs, forced_ids=inputs["forced_ids"].long())
    assert not fused_op.covered(**wide_ids, scoring_func="sqrtsoftplus")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
