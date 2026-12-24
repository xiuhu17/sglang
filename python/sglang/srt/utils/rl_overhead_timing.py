"""Opt-in wall-clock timers for the host-side work RL rollouts add to serving.

``SGLANG_RL_OVERHEAD_TIMING=1`` enables them. Without it ``timed`` returns the
function it is given and ``time_method`` does nothing, so no call changes.

A process that has run a timed call logs, once a minute while its totals
change (``SGLANG_RL_OVERHEAD_TIMING_INTERVAL`` sets the seconds), one line::

    RL_OVERHEAD_TIMING {"pid": 71, "elapsed_s": 600.0, "unix_s": 1798070400.0, "points": {"forcing.admit": [1.25, 812]}}

``points`` maps each timer to its seconds and calls since the process started,
``elapsed_s`` is the time since then, and ``unix_s`` is the wall clock when the
totals were read. A timer covers the whole call or block it wraps, the timers
nested in it included. It reads ``time.perf_counter`` and
does not synchronize the device, so it leaves out device work the call only
launches.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from typing import Any, Callable, TypeVar, Union

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED: bool = envs.SGLANG_RL_OVERHEAD_TIMING.get()
LOG_PREFIX = "RL_OVERHEAD_TIMING "
# Logged when a timer itself fails. The totals of a process that logged it miss calls.
FAILURE_MESSAGE = "An RL overhead timer failed"
_LOG_INTERVAL_SECS: float = envs.SGLANG_RL_OVERHEAD_TIMING_INTERVAL.get()

_F = TypeVar("_F", bound=Callable[..., Any])
# A timer's name, or a function of the wrapped call's first argument that returns it.
_Name = Union[str, Callable[[Any], str]]


class _Totals:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._points: dict[str, list] = {}
        self._started_at = time.perf_counter()
        self._num_calls = 0
        self._num_calls_logged = 0
        self._num_failures = 0
        self._reporter: threading.Thread | None = None
        self._reporter_start_at = 0.0

    def add(self, name: str, secs: float) -> None:
        with self._lock:
            point = self._points.get(name)
            if point is None:
                point = self._points[name] = [0.0, 0]
            point[0] += secs
            point[1] += 1
            self._num_calls += 1
            if (
                self._reporter is None
                and time.perf_counter() >= self._reporter_start_at
            ):
                # Left unset if the start raises; a log interval later a call tries again.
                self._reporter_start_at = time.perf_counter() + _LOG_INTERVAL_SECS
                reporter = threading.Thread(
                    target=self._report, name="rl-overhead-timing", daemon=True
                )
                reporter.start()
                self._reporter = reporter

    def failed(self) -> None:
        """Log that a timer failed, inside its ``except``: the first failure with
        its stack, the later ones only when their count doubles."""
        with self._lock:
            self._num_failures += 1
            count = self._num_failures
        if count == 1:
            logger.exception(FAILURE_MESSAGE)
        elif count & (count - 1) == 0:
            logger.error("%s %d times", FAILURE_MESSAGE, count)

    def line(self) -> str | None:
        """The log line of the totals, or None if they are as last logged."""
        with self._lock:
            if self._num_calls == self._num_calls_logged:
                return None
            self._num_calls_logged = self._num_calls
            points = {
                name: [round(secs, 6), calls]
                for name, (secs, calls) in sorted(self._points.items())
            }
        return LOG_PREFIX + json.dumps(
            {
                "pid": os.getpid(),
                "elapsed_s": round(time.perf_counter() - self._started_at, 3),
                "unix_s": round(time.time(), 3),
                "points": points,
            }
        )

    def _report(self) -> None:
        while True:
            time.sleep(_LOG_INTERVAL_SECS)
            if (line := self.line()) is not None:
                logger.info(line)


_TOTALS = _Totals()


def timed(name: _Name) -> Callable[[_F], _F]:
    """Time every call of the decorated function under ``name``."""

    def decorate(fn: _F) -> _F:
        if not ENABLED:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                secs = time.perf_counter() - started
                try:
                    _TOTALS.add(name if isinstance(name, str) else name(args[0]), secs)
                except Exception:
                    # A timer must not replace what the call it times returns or raises.
                    _TOTALS.failed()

        return wrapper

    return decorate


class _Span:
    __slots__ = ("_name", "_started")

    def __init__(self, name: str) -> None:
        self._name = name
        self._started = 0.0

    def __enter__(self) -> None:
        self._started = time.perf_counter()

    def __exit__(self, *exc_info) -> bool:
        secs = time.perf_counter() - self._started
        try:
            _TOTALS.add(self._name, secs)
        except Exception:
            # A timer must not replace what the block it times raises.
            _TOTALS.failed()
        return False


class _NoSpan:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info) -> bool:
        return False


_NO_SPAN = _NoSpan()


def span(name: str, mode: Any = None) -> Union[_Span, _NoSpan]:
    """A context manager that times its block under ``name``, or under
    ``name.<mode.name in lower case>`` when given an enum member such as a
    forward mode. With the timers off it does nothing."""
    if not ENABLED:
        return _NO_SPAN
    return _Span(name if mode is None else f"{name}.{mode.name.lower()}")


def time_method(obj: Any, method: str, name: str) -> None:
    """Time ``obj.method`` under ``name``, for an object of a class that cannot
    import this module."""
    if ENABLED:
        setattr(obj, method, timed(name)(getattr(obj, method)))
