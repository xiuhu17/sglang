"""Compensated-mHC weight splits follow online weight updates: a refresh rewrites
them in the tensors captured CUDA graphs read, and only the direct format, which
skips the refresh, is refused."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import configurer
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
    _direct_weight_update_error,
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_mhc as model_mhc
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

MIX, K = 24, 20480
PART_FIELDS = (
    "_hc_attn_tf32_parts",
    "_hc_ffn_tf32_parts",
    "_hc_attn_bf16_parts",
    "_hc_ffn_bf16_parts",
)


def _layer(weight: torch.Tensor) -> SimpleNamespace:
    norm = SimpleNamespace(weight=torch.ones(K // 4))
    scale, base = torch.ones(3), torch.zeros(MIX)
    layer = SimpleNamespace(
        input_layernorm=norm,
        post_attention_layernorm=norm,
        config=SimpleNamespace(model_type="deepseek_v41"),
        hc_pre_from_prev_sublayer=True,
        hc_attn_fn=weight.clone(),
        hc_ffn_fn=-weight,
        hc_attn_scale=scale,
        hc_ffn_scale=scale,
        hc_attn_base=base,
        hc_ffn_base=base,
        hc_cfg=model_mhc.HcConfig(4, 20, 1e-6, 1e-6, K // 4, True, False),
        hc_mult=4,
        hc_sinkhorn_iters=20,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
    )
    layer._init_hyper_connections = lambda: (
        deepseek_v4.DeepseekV4DecoderLayerBase._init_hyper_connections(layer)
    )
    return layer


def _refresh(layer: SimpleNamespace, *, sm100: bool, prenorm: bool = True) -> None:
    deep_gemm = SimpleNamespace(tf32_hc_prenorm_gemm=lambda *args: None)
    with (
        override_platform(is_sm90=not sm100, is_sm100=sm100, is_sm120=False),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(prenorm),
        patch.object(configurer, "ENABLE_JIT_DEEPGEMM", True),
        patch.dict("sys.modules", {"deep_gemm": deep_gemm}),
    ):
        deepseek_v4.DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache(layer)


class TestCompensatedMhcUpdate(CustomTestCase):
    def test_refresh_after_a_weight_write_rewrites_the_splits_in_place(self):
        from sglang.kernels.ops.layernorm.mhc import (
            split_bf16_hc_weight,
            split_tf32_hc_weight,
        )

        torch.manual_seed(7)
        for sm100 in (True, False):
            with self.subTest(sm100=sm100):
                layer = _layer(torch.randn(MIX, K))
                _refresh(layer, sm100=sm100)
                built = {name: getattr(layer, name) for name in PART_FIELDS}
                self.assertEqual(
                    [name for name, parts in built.items() if parts is not None],
                    list(PART_FIELDS) if sm100 else list(PART_FIELDS[2:]),
                )
                addresses = {
                    name: [part.data_ptr() for part in parts]
                    for name, parts in built.items()
                    if parts is not None
                }

                # A loader writes the parameters in place, then post_load_weights
                # runs the refresh.
                new = torch.randn(MIX, K)
                layer.hc_attn_fn.copy_(new)
                layer.hc_ffn_fn.copy_(-new)
                _refresh(layer, sm100=sm100)

                for name, parts in built.items():
                    if parts is None:
                        self.assertIsNone(getattr(layer, name))
                        continue
                    self.assertIs(getattr(layer, name), parts)
                    self.assertEqual(
                        [part.data_ptr() for part in parts], addresses[name]
                    )
                    weight = new if "attn" in name else -new
                    split = (
                        split_tf32_hc_weight if "tf32" in name else split_bf16_hc_weight
                    )
                    for part, expected in zip(parts, split(weight)):
                        self.assertTrue(torch.equal(part, expected))
                self.assertIs(layer.attn_hc.bf16_parts, built["_hc_attn_bf16_parts"])
                self.assertIs(layer.ffn_hc.tf32_parts, built["_hc_ffn_tf32_parts"])
                if sm100:
                    high, low = layer._hc_attn_tf32_parts
                    self.assertTrue(torch.equal(high + low, new))

    def test_a_split_that_no_longer_fits_fails_the_refresh(self):
        layer = _layer(torch.randn(MIX, K))
        _refresh(layer, sm100=False)
        layer._hc_attn_bf16_parts = tuple(
            part[:, : K // 2].contiguous() for part in layer._hc_attn_bf16_parts
        )
        with self.assertRaisesRegex(AssertionError, "mHC mixing weight changed"):
            _refresh(layer, sm100=False)

    def test_turning_the_split_off_drops_it(self):
        layer = _layer(torch.randn(MIX, K))
        _refresh(layer, sm100=True)
        self.assertIn("compensated mHC", layer._direct_weight_update_error)
        _refresh(layer, sm100=True, prenorm=False)
        for name in PART_FIELDS:
            self.assertIsNone(getattr(layer, name))
        self.assertIsNone(layer.attn_hc.bf16_parts)
        self.assertIsNone(layer._direct_weight_update_error)

    def test_only_the_direct_format_is_refused(self):
        module = torch.nn.Linear(1, 1)
        for name, value in vars(_refreshed_layer()).items():
            if name in PART_FIELDS or name == "_direct_weight_update_error":
                setattr(module, name, value)
        model = torch.nn.Sequential(module)
        original = module.weight.detach().clone()
        model.load_weights = Mock()
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            self.assertIsNone(_unsupported_derived_weight_cache_error(model))
            self.assertIn("compensated mHC", _direct_weight_update_error(model))
            updater = SimpleNamespace(
                get_model=lambda: model, _assert_weight_cache_inactive=Mock()
            )
            ok, message = WeightUpdater.update_weights_from_tensor(
                updater, [("0.weight", torch.zeros_like(original))], "direct"
            )
            self.assertFalse(ok)
            self.assertIn("compensated mHC", message)
            self.assertTrue(torch.equal(module.weight, original))

            ok, _ = WeightUpdater.load_weights_from_distributed(updater, [])
            self.assertTrue(ok)
            model.load_weights.assert_called_once_with([])

    def test_models_without_derived_splits_keep_update_support(self):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1))
        model[0]._hc_attn_tf32_parts = model[0]._hc_ffn_tf32_parts = None
        model[0]._hc_attn_bf16_parts = model[0]._hc_ffn_bf16_parts = None
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            self.assertIsNone(_unsupported_derived_weight_cache_error(model))
            self.assertIsNone(_unsupported_derived_weight_cache_error())
            self.assertIsNone(_direct_weight_update_error(model))


def _refreshed_layer() -> SimpleNamespace:
    layer = _layer(torch.randn(MIX, K))
    _refresh(layer, sm100=True)
    return layer


if __name__ == "__main__":
    unittest.main()
