"""Load-time prewarm of the fused mHC mix-stats kernels leaves nothing to compile while serving."""

import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.layernorm.mhc as kernels_mhc
from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=150, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HIDDEN = 5120
HC_MULT = 4
CFG = mhc.HcConfig(HC_MULT, 20, 1e-6, 1e-6, HIDDEN, True, False)
# Row counts the prewarm list does not name, on both sides of every tile boundary.
ROWS_NOT_IN_THE_LIST = (
    *(2, 3, 5, 7, 8, 9, 15, 31, 32, 33, 48, 63, 64, 255, 256, 1000),
    *(2047, 2048, 2050, 2063, 2080, 4096, 4097, 8192, 8193),
)


def _hc(device, seed: int = 0) -> mhc.HcSubLayer:
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = HC_MULT * HIDDEN
    mix = (2 + HC_MULT) * HC_MULT
    return mhc.HcSubLayer(
        CFG,
        (torch.randn((mix, k), generator=g) / k**0.5).to(device),
        torch.tensor([0.5, 0.25, 0.25], device=device),
        (torch.randn((mix,), generator=g) * 0.1).to(device),
        None,
    )


def test_prewarm_rows_name_every_row_count_class():
    """Triton's own key for an integer argument, crossed with the row tile."""
    libtriton = pytest.importorskip("triton._C.libtriton")
    from triton.backends.compiler import BaseBackend

    def row_class(rows: int):
        key = libtriton.native_specialize_impl(BaseBackend, rows, False, True, True)
        return kernels_mhc._block_m_for(rows), key

    named = {row_class(rows) for rows in deepseek_v4._HC_MIX_STATS_PREWARM_ROWS}
    assert {row_class(rows) for rows in range(1, 1 << 17)} == named


def test_prewarm_runs_every_hyper_connection_at_every_row_count(monkeypatch):
    calls = []
    monkeypatch.setattr(mhc, "mix_stats", lambda hc, x: calls.append((hc, x)))
    deepseek_v4._prewarm_hc_mix_stats([])
    assert calls == []

    hcs = [_hc("cpu", 0), _hc("cpu", 1)]
    deepseek_v4._prewarm_hc_mix_stats(hcs)
    rows = deepseek_v4._HC_MIX_STATS_PREWARM_ROWS
    assert [(x.shape[0], hc) for hc, x in calls] == [
        (r, hc) for r in rows for hc in hcs
    ]
    for _, x in calls:
        assert x.shape[1:] == (HC_MULT, HIDDEN) and x.dtype == torch.bfloat16
        assert x.device == hcs[0].fn.device and not x.any()


class _Layer(deepseek_v4.DeepseekV4DecoderLayer):
    """A decoder layer reduced to what the prewarm reads."""

    def __init__(self, fn, with_hc: bool):
        torch.nn.Module.__init__(self)
        self.hc_attn_fn = fn
        self.hc_mult, self.hidden_size = 2, 8
        self.hc_attn_scale = self.hc_attn_base = None
        self.rms_norm_eps = self.hc_eps = 1e-6
        self.hc_sinkhorn_iters = 1
        self.input_layernorm = SimpleNamespace(
            weight=SimpleNamespace(data=None), variance_epsilon=1e-6
        )
        self.attn_hc = self.ffn_hc = None
        if with_hc:
            self.attn_hc = mhc.HcSubLayer(CFG, fn, None, None, None)
            self.ffn_hc = mhc.HcSubLayer(CFG, fn, None, None, None)


def _fake_tensor(device_type: str):
    return SimpleNamespace(
        is_cuda=device_type == "cuda", device=SimpleNamespace(type=device_type)
    )


@pytest.fixture
def prewarm(monkeypatch):
    """Run _prewarm_mhc_kernels over stand-in layers; report which stages it reached."""
    seen = SimpleNamespace(mix_stats=[], tilelang=0, barriers=0)

    def tilelang(**kwargs):
        seen.tilelang += 1

    def barrier():
        seen.barriers += 1

    monkeypatch.setattr(deepseek_v4, "_prewarm_hc_mix_stats", seen.mix_stats.append)
    monkeypatch.setattr(kernels_mhc, "prewarm_mhc_pre", tilelang)
    monkeypatch.setattr(kernels_mhc, "mhc_post", tilelang)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        deepseek_v4,
        "get_parallel",
        lambda: SimpleNamespace(tp_group=SimpleNamespace(barrier=barrier)),
    )

    def run(layers, tilelang_pre: bool):
        causal_lm = deepseek_v4.DeepseekV4ForCausalLM
        model = SimpleNamespace(
            _mhc_prewarmed_at_load=False,
            _prewarm_tilelang_mhc=causal_lm._prewarm_tilelang_mhc,
            model=SimpleNamespace(layers=layers),
        )
        with envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(tilelang_pre):
            causal_lm._prewarm_mhc_kernels(model)
            # One shot: weight updates reload without compiling again.
            causal_lm._prewarm_mhc_kernels(model)
        return seen

    return run


def test_mix_stats_prewarm_does_not_depend_on_the_tilelang_switch(prewarm):
    fn = _fake_tensor("cuda")
    layers = [
        torch.nn.Identity(),  # a pipeline-parallel placeholder
        _Layer(fn, with_hc=True),
        _Layer(fn, with_hc=False),
        _Layer(fn, with_hc=True),
    ]
    seen = prewarm(layers, tilelang_pre=False)
    wanted = [layers[1].attn_hc, layers[1].ffn_hc, layers[3].attn_hc, layers[3].ffn_hc]
    assert len(seen.mix_stats) == 1
    assert [id(hc) for hc in seen.mix_stats[0]] == [id(hc) for hc in wanted]
    assert (seen.tilelang, seen.barriers) == (0, 1)


@pytest.mark.parametrize(
    "fn,with_hc",
    [
        (_fake_tensor("cuda"), False),  # no hyper-connections to predict through
        (_fake_tensor("cpu"), True),
        (_fake_tensor("meta"), True),  # a weight-update replica
    ],
)
def test_nothing_to_prewarm_returns_before_the_barrier(prewarm, fn, with_hc):
    seen = prewarm([_Layer(fn, with_hc)], tilelang_pre=False)
    assert (seen.mix_stats, seen.tilelang, seen.barriers) == ([], 0, 0)


def test_tilelang_prewarm_still_runs_without_hyper_connections(prewarm):
    seen = prewarm([_Layer(torch.zeros(1), with_hc=False)], tilelang_pre=True)
    assert (seen.mix_stats, seen.tilelang, seen.barriers) == ([[]], 2, 1)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability()[0] != 10,
    reason="counts the specializations datacenter Blackwell compiles",
)
def test_prewarm_leaves_no_row_count_to_compile(monkeypatch):
    kernels = (
        kernels_mhc._hc_mix_stats_partial_kernel,
        kernels_mhc._hc_mix_reduce_sinkhorn_kernel,
    )
    for kernel in kernels:
        # Forget what earlier tests in this process compiled.
        monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))

    def compiled():
        device = torch.cuda.current_device()
        return [len(kernel.device_caches[device][0]) for kernel in kernels]

    hcs = [_hc("cuda", 0), _hc("cuda", 1)]
    assert compiled() == [0, 0]
    deepseek_v4._prewarm_hc_mix_stats(hcs)
    # Six (tile, row class) pairs for the projection, three row classes for the reduce.
    assert compiled() == [6, 3]

    g = torch.Generator(device="cuda").manual_seed(0)
    for rows in ROWS_NOT_IN_THE_LIST:
        x = torch.randn(
            (rows, HC_MULT, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g
        )
        for hc in hcs:
            pre, post, comb = mhc.mix_stats(hc, x)
            assert pre.shape == post.shape == (rows, HC_MULT)
            assert comb.shape == (rows, HC_MULT, HC_MULT)
        assert compiled() == [6, 3], f"{rows} rows compiled a new specialization"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
