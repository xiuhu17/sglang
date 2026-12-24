"""The host's wait for a forward's outputs has a timer of its own for each kind
of forward."""

import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

from sglang.srt.managers.scheduler_components.batch_result_processor import (
    _wait_copy_done,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# Timers are decided when their module is imported, so a process of its own.
_TIMED = """
import json
from types import SimpleNamespace

from sglang.srt.managers.scheduler_components.batch_result_processor import (
    _wait_copy_done,
)
from sglang.srt.utils import rl_overhead_timing

waits = []
event = SimpleNamespace(synchronize=lambda: waits.append(1))
for forward in ("decode", "prefill", "decode", "idle"):
    _wait_copy_done(forward, event)
line = rl_overhead_timing._TOTALS.line()
points = json.loads(line[len(rl_overhead_timing.LOG_PREFIX) :])["points"]
print(json.dumps({"waits": len(waits), "calls": {k: v[1] for k, v in points.items()}}))
"""


class TestWaitCopyDone(CustomTestCase):
    def test_waits_for_the_outputs(self):
        waits = []
        event = SimpleNamespace(synchronize=lambda: waits.append("synchronize"))

        self.assertIsNone(_wait_copy_done("decode", event))

        self.assertEqual(waits, ["synchronize"])

    def test_a_failed_wait_raises(self):
        def synchronize():
            raise RuntimeError("device")

        with self.assertRaisesRegex(RuntimeError, "device"):
            _wait_copy_done("prefill", SimpleNamespace(synchronize=synchronize))

    def test_each_kind_of_forward_has_its_timer(self):
        done = subprocess.run(
            [sys.executable, "-c", _TIMED],
            env={**os.environ, "SGLANG_RL_OVERHEAD_TIMING": "1"},
            capture_output=True,
            text=True,
            timeout=300,
        )

        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(
            json.loads(done.stdout.strip().splitlines()[-1]),
            {
                "waits": 4,
                "calls": {
                    "result.wait_copy_done.decode": 2,
                    "result.wait_copy_done.idle": 1,
                    "result.wait_copy_done.prefill": 1,
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
