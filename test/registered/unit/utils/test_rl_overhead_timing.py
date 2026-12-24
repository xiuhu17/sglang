"""The opt-in RL overhead timers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import enum
import json
import unittest
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.utils import rl_overhead_timing
from sglang.srt.utils.rl_overhead_timing import LOG_PREFIX, span, time_method, timed


class _Encoder:
    def encode(self, rows):
        return [rows]


class _Mode(enum.Enum):
    EXTEND = enum.auto()


class TestDisabled(unittest.TestCase):
    def setUp(self):
        # The process may run with the timers on.
        patch = mock.patch.object(rl_overhead_timing, "ENABLED", False)
        patch.start()
        self.addCleanup(patch.stop)

    def test_default_is_disabled(self):
        self.assertIs(envs.SGLANG_RL_OVERHEAD_TIMING.default, False)

    def test_timed_returns_the_function(self):
        def fn():
            return 1

        self.assertIs(timed("point")(fn), fn)
        self.assertIs(timed(lambda self: "point")(fn), fn)

    def test_time_method_leaves_the_object(self):
        encoder = _Encoder()
        time_method(encoder, "encode", "point")
        self.assertNotIn("encode", vars(encoder))

    def test_span_is_one_shared_object_that_keeps_the_exception(self):
        self.assertIs(span("point"), span("other", _Mode.EXTEND))
        with self.assertRaisesRegex(ValueError, "refused"):
            with span("point"):
                raise ValueError("refused")

    def test_log_interval_defaults_to_a_minute(self):
        self.assertEqual(envs.SGLANG_RL_OVERHEAD_TIMING_INTERVAL.default, 60.0)


class TestEnabled(unittest.TestCase):
    def setUp(self):
        self.totals = rl_overhead_timing._Totals()
        for patch in (
            mock.patch.object(rl_overhead_timing, "ENABLED", True),
            mock.patch.object(rl_overhead_timing, "_TOTALS", self.totals),
            # The reporter thread would log on its own schedule.
            mock.patch.object(rl_overhead_timing.threading, "Thread"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _points(self):
        line = self.totals.line()
        self.assertTrue(line.startswith(LOG_PREFIX))
        logged = json.loads(line[len(LOG_PREFIX) :])
        self.assertEqual(sorted(logged), ["elapsed_s", "pid", "points", "unix_s"])
        return logged["points"]

    def test_counts_calls_and_returns_the_result(self):
        @timed("point")
        def fn(a, *, b):
            return a + b

        self.assertEqual(fn(1, b=2), 3)
        self.assertEqual(fn(3, b=4), 7)
        self.assertEqual(fn.__name__, "fn")
        secs, calls = self._points()["point"]
        self.assertEqual(calls, 2)
        self.assertGreaterEqual(secs, 0.0)

    def test_counts_a_call_that_raises(self):
        @timed("point")
        def fn():
            raise ValueError("refused")

        with self.assertRaisesRegex(ValueError, "refused"):
            fn()
        self.assertEqual(self._points()["point"][1], 1)

    def test_names_by_the_first_argument(self):
        class Cache:
            def __init__(self, name):
                self.name = name

            @timed(lambda self: f"write.{self.name}")
            def write(self):
                return self.name

        self.assertEqual(Cache("a").write(), "a")
        self.assertEqual(Cache("b").write(), "b")
        self.assertEqual(Cache("b").write(), "b")
        points = self._points()
        self.assertEqual(points["write.a"][1], 1)
        self.assertEqual(points["write.b"][1], 2)

    def test_nested_timers_both_count(self):
        @timed("inner")
        def inner():
            return 1

        @timed("outer")
        def outer():
            return inner() + inner()

        self.assertEqual(outer(), 2)
        points = self._points()
        self.assertEqual(points["inner"][1], 2)
        self.assertEqual(points["outer"][1], 1)
        self.assertGreaterEqual(points["outer"][0], points["inner"][0])

    def test_span_times_its_block_by_name_and_mode(self):
        with span("block"):
            pass
        for _ in range(2):
            with span("block", _Mode.EXTEND):
                pass
        with self.assertRaisesRegex(ValueError, "refused"):
            with span("block"):
                raise ValueError("refused")
        points = self._points()
        self.assertEqual(points["block"][1], 2)
        self.assertEqual(points["block.extend"][1], 2)

    def test_time_method_times_one_object(self):
        timed_encoder, other = _Encoder(), _Encoder()
        time_method(timed_encoder, "encode", "encode")
        self.assertEqual(timed_encoder.encode(1), [1])
        self.assertEqual(other.encode(2), [2])
        self.assertEqual(self._points()["encode"][1], 1)

    def test_line_is_none_until_the_totals_change(self):
        self.assertIsNone(self.totals.line())

        @timed("point")
        def fn():
            pass

        fn()
        self.assertIsNotNone(self.totals.line())
        self.assertIsNone(self.totals.line())
        fn()
        self.assertEqual(self._points()["point"][1], 2)

    def test_starts_one_reporter(self):
        @timed("point")
        def fn():
            pass

        fn()
        fn()
        rl_overhead_timing.threading.Thread.assert_called_once()
        rl_overhead_timing.threading.Thread.return_value.start.assert_called_once()

    def test_a_failing_reporter_start_is_retried_a_log_interval_later(self):
        thread = rl_overhead_timing.threading.Thread
        thread.return_value.start.side_effect = RuntimeError("no thread")

        @timed("point")
        def fn():
            return 1

        with self.assertLogs(rl_overhead_timing.logger, "ERROR") as logs:
            for _ in range(5):
                self.assertEqual(fn(), 1)
        self.assertEqual(thread.return_value.start.call_count, 1)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self._points()["point"][1], 5)

    @mock.patch.object(rl_overhead_timing, "_LOG_INTERVAL_SECS", 0.0)
    def test_a_failing_reporter_start_keeps_the_result_and_is_retried(self):
        thread = rl_overhead_timing.threading.Thread
        thread.return_value.start.side_effect = [RuntimeError("no thread"), None]

        @timed("point")
        def fn():
            return 1

        with self.assertLogs(rl_overhead_timing.logger, "ERROR"):
            self.assertEqual(fn(), 1)
        self.assertEqual(fn(), 1)
        self.assertEqual(fn(), 1)
        self.assertEqual(thread.return_value.start.call_count, 2)
        self.assertEqual(self._points()["point"][1], 3)

    def test_a_failing_name_keeps_the_result_and_the_exception(self):
        def name(first):
            raise AttributeError("no name")

        @timed(name)
        def fn(first, fail):
            if fail:
                raise ValueError("refused")
            return first

        with self.assertLogs(rl_overhead_timing.logger, "ERROR"):
            self.assertEqual(fn(1, False), 1)
        with self.assertLogs(rl_overhead_timing.logger, "ERROR"):
            with self.assertRaisesRegex(ValueError, "refused"):
                fn(1, True)
        self.assertIsNone(self.totals.line())

    def test_repeated_failures_log_the_stack_once_then_when_the_count_doubles(self):
        def name(first):
            raise AttributeError("no name")

        @timed(name)
        def fn(first):
            return first

        with self.assertLogs(rl_overhead_timing.logger, "ERROR") as logs:
            for _ in range(5):
                self.assertEqual(fn(1), 1)
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                rl_overhead_timing.FAILURE_MESSAGE,
                rl_overhead_timing.FAILURE_MESSAGE + " 2 times",
                rl_overhead_timing.FAILURE_MESSAGE + " 4 times",
            ],
        )
        self.assertEqual(
            [record.exc_info is not None for record in logs.records],
            [True, False, False],
        )


if __name__ == "__main__":
    unittest.main()
