"""The RL overhead timer of the captured rows' write to the host cache."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.state_capturer.base import TopkCaptureOutput
from sglang.srt.utils import rl_overhead_timing
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAYERS, TOPK, ROWS = 3, 4, 64


def _finalized_output(name):
    """Finalize one output of 8 rows; return its host cache and the rows."""
    host_cache = SimpleNamespace(
        buffer=torch.zeros((ROWS, LAYERS, TOPK), dtype=torch.int32), name=name
    )
    rows = torch.arange(8 * LAYERS * TOPK, dtype=torch.int32).reshape(8, LAYERS, TOPK)
    TopkCaptureOutput(
        out_cache_loc=torch.arange(8, 16), topk=rows + 1, host_cache=host_cache
    ).finalize()
    return host_cache, rows + 1


class TestCaptureOutputTiming(unittest.TestCase):
    def test_finalize_writes_the_rows(self):
        host_cache, rows = _finalized_output("routed_experts")
        self.assertTrue(torch.equal(host_cache.buffer[8:16], rows))
        self.assertEqual(
            int(host_cache.buffer[:8].sum() + host_cache.buffer[16:].sum()), 0
        )

    @unittest.skipUnless(
        rl_overhead_timing.ENABLED, "needs SGLANG_RL_OVERHEAD_TIMING=1"
    )
    def test_finalize_is_timed_by_host_cache(self):
        totals = rl_overhead_timing._Totals()
        with (
            mock.patch.object(rl_overhead_timing, "_TOTALS", totals),
            # The reporter thread would log on its own schedule.
            mock.patch.object(rl_overhead_timing.threading, "Thread"),
        ):
            _finalized_output("routed_experts")
            _finalized_output("indexer_topk")
            _finalized_output("indexer_topk")
        calls = {name: point[1] for name, point in totals._points.items()}
        self.assertEqual(
            calls,
            {
                "capture.write_rows.routed_experts": 1,
                "capture.write_rows.indexer_topk": 2,
            },
        )

    @unittest.skipIf(rl_overhead_timing.ENABLED, "needs the timers off")
    def test_finalize_is_not_wrapped_when_disabled(self):
        self.assertFalse(hasattr(TopkCaptureOutput.finalize, "__wrapped__"))


if __name__ == "__main__":
    unittest.main()
