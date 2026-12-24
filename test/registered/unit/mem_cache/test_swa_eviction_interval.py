import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers.schedule_batch import ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _SwaCache(RadixCache):
    def __init__(self, page_size=16, rows=1, width=1024, floor=None, shares=True):
        self.disable = False
        self.sliding_window_size = 128
        self.page_size = page_size
        self.floor = floor
        self.shares = shares
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(rows * width).reshape(rows, width)
        )
        self.token_to_kv_pool_allocator = Mock(
            spec=[
                "free_swa_segment",
                "free_group_begin",
                "free_group_end",
                "page_size",
                "storage",
                "window_pool_names",
                "target_window_pool",
                "get_kvcache",
            ]
        )
        allocator = self.token_to_kv_pool_allocator
        allocator.page_size = page_size
        allocator.storage = None
        # A static window pool keeping the 128-token window.
        allocator.window_pool_names = lambda: ("swa",)
        allocator.target_window_pool = lambda: "swa"
        allocator.get_kvcache = lambda: SimpleNamespace(request_window=None)
        kv_storage_of(self.req_to_token_pool, allocator).bind_window_retention(
            128, None
        )
        self.trim_calls = 0

    def supports_swa(self):
        return True

    def supports_prefix_sharing(self):
        return self.shares

    def swa_retain_floor(self, req):
        # Read once per window retirement the scheduler runs.
        self.trim_calls += 1
        if self.floor is not None:
            return self.floor(req)
        return super().swa_retain_floor(req)

    def decode_batch(self, reqs):
        return ScheduleBatch(
            reqs=reqs,
            tree_cache=self,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            forward_mode=ForwardMode.DECODE,
        )

    def frees(self):
        """Every free so far: the first id, the row count, the start position."""
        return [
            (int(call.args[0][0]), len(call.args[0]), call.kwargs["start_pos"])
            for call in self.token_to_kv_pool_allocator.free_swa_segment.call_args_list
        ]


def _decoding(row, prompt, *, protected=0, shield=0):
    return SimpleNamespace(
        seqlen=prompt,
        decode_batch_idx=1,
        kv=ReqKvInfo(
            req_pool_idx=row, cache_protected_len=protected, window_evict_floor=shield
        ),
    )


def _decode_steps(batch, steps, after_step=None):
    for _ in range(steps):
        for req in batch.reqs:
            req.seqlen += 1
        batch.maybe_evict_swa()
        if after_step is not None:
            after_step()


class TestSWAEvictionInterval(unittest.TestCase):
    def test_scheduler_gates_on_request_cursor_before_protected_prefix(self):
        for protected, shield in [(256, 0), (0, 249)]:
            with (
                self.subTest(protected=protected, shield=shield),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                req = SimpleNamespace(
                    seqlen=401,
                    decode_batch_idx=1,
                    kv=ReqKvInfo(
                        req_pool_idx=0,
                        cache_protected_len=protected,
                        window_evict_floor=shield,
                    ),
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.DECODE,
                )
                free = cache.token_to_kv_pool_allocator.free_swa_segment

                # The raw cursor makes eviction due; the protected prefix only
                # limits which rows may be freed, not when the interval starts.
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(256, 272))
                )
                self.assertEqual(free.call_args.kwargs, {"start_pos": 256})
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), 272)
                free.reset_mock()

                # Not due: the window's own cursor gates the retirement.
                req.seqlen = 528
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_not_called()

                req.seqlen += 1
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 2)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(272, 400))
                )

    def test_page_larger_than_window_retires_only_when_the_cursor_moves(self):
        """A 256-row page keeps 256 rows behind the frontier: a page frees
        every 256 steps, though the 128-row interval has passed on each."""
        with (
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            cache = _SwaCache(page_size=256, width=2304)
            # The tree owns the prompt's whole pages.
            req = _decoding(0, 1000, protected=768)
            _decode_steps(cache.decode_batch([req]), 1024)

        # One retirement raises the cursor past the tree's rows, three free.
        self.assertEqual(cache.trim_calls, 4)
        self.assertEqual(
            cache.frees(), [(768, 256, 768), (1024, 256, 1024), (1280, 256, 1280)]
        )
        self.assertEqual(req.kv.window_evicted_seqlens, {"swa": 1536})

    def test_skipped_retirements_would_have_changed_nothing(self):
        """Against a retirement run for every request on every step, the
        trigger leaves every free and every cursor as they were."""
        rng = random.Random(0)
        with (
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            for case in range(48):
                page_size = (1, 16, 64, 256)[case % 4]
                prompts = [rng.randrange(1, 1500) for _ in range(rng.randrange(1, 4))]
                # The tree's whole pages, a shield above them, or neither.
                owned = rng.choice((True, False))
                shield = rng.choice((0, rng.randrange(1, 1200)))
                grid = rng.choice((None, 256, 512))
                shares = rng.choice((True, False))
                steps = rng.randrange(300, 700)
                # A shield that moves up under a decoding request.
                raised = rng.choice((None, (rng.randrange(steps), rng.randrange(2000))))

                def floor(req, grid=grid):
                    # The window behind the request's last state checkpoint.
                    return (req.seqlen - 1) // grid * grid - 128

                histories = []
                for every_step in (True, False):
                    cache = _SwaCache(
                        page_size=page_size,
                        rows=len(prompts),
                        width=2304,
                        floor=floor if grid else None,
                        shares=shares,
                    )
                    reqs = [
                        _decoding(
                            row,
                            prompt,
                            protected=prompt // page_size * page_size if owned else 0,
                            shield=shield,
                        )
                        for row, prompt in enumerate(prompts)
                    ]
                    cursors = []

                    def record():
                        cursors.append(
                            [dict(req.kv.window_evicted_seqlens) for req in reqs]
                        )
                        if raised and len(cursors) == raised[0]:
                            reqs[0].kv.window_evict_floor = max(shield, raised[1])

                    batch = cache.decode_batch(reqs)
                    if every_step:
                        with patch.object(
                            ScheduleBatch,
                            "_window_eviction_trigger",
                            lambda self, interval: ((lambda req: True), interval),
                        ):
                            _decode_steps(batch, steps, record)
                        self.assertEqual(cache.trim_calls, steps * len(reqs))
                    else:
                        _decode_steps(batch, steps, record)
                    histories.append((cache.frees(), cursors))
                with self.subTest(case=case, page_size=page_size):
                    self.assertEqual(histories[0], histories[1])

    def test_rank_local_kv_keeps_the_interval_trigger(self):
        with (
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            cache = _SwaCache(page_size=256, width=2304)
            req = _decoding(0, 1100, protected=768)
            req.kv.set_evicted_seqlen("swa", 768)
            batch = cache.decode_batch([req])
            # The interval has passed; no page is free before row 1280.
            with patch.object(ScheduleBatch, "_evict_swa") as retire:
                batch.maybe_evict_swa()
                retire.assert_not_called()
                with patch(
                    "sglang.srt.layers.cp.base.is_cp_sharded_padded",
                    return_value=True,
                ):
                    batch.maybe_evict_swa()
                retire.assert_called_once_with(req, 1099, eviction_interval=128)

    def test_forward_cadence_is_not_gated_again_by_token_interval(self):
        cache = _SwaCache()
        req = SimpleNamespace(
            seqlen=201,
            decode_batch_idx=1,
            kv=ReqKvInfo(req_pool_idx=0),
        )
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=cache.req_to_token_pool,
            token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
            forward_mode=ForwardMode.DECODE,
            forward_iter=127,
        )
        free = cache.token_to_kv_pool_allocator.free_swa_segment
        with (
            patch("sglang.srt.utils.is_hip", return_value=True),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            batch.maybe_evict_swa()
            free.assert_not_called()
            batch.forward_iter += 1
            batch.maybe_evict_swa()

        free.assert_called_once()
        self.assertTrue(torch.equal(free.call_args.args[0], torch.arange(64)))
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), 64)


class TestForwardCadenceRetirementIsPriced(unittest.TestCase):
    def test_the_demand_keeps_every_commit_between_retirements(self):
        """With window rows retired every interval forwards (Aiter MegaMoE on
        ROCm), the demand keeps every row committed between retirements."""
        from sglang.srt.mem_cache.kv.alloc.demand import window_retirement
        from sglang.srt.runtime_context import get_context

        cases = (
            (None, None, True, 128),
            ("EAGLE", 4, True, 512),
            (None, None, False, 128),
        )
        for algorithm, draft_tokens, megamoe, rows in cases:
            with self.subTest(algorithm=algorithm, megamoe=megamoe):
                with (
                    patch("sglang.srt.utils.is_hip", return_value=megamoe),
                    get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                    envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                    get_context().override_server_args(
                        speculative_algorithm=algorithm,
                        speculative_num_draft_tokens=draft_tokens,
                    ),
                    # The rows a decode step allocates ahead (its own term).
                    patch(
                        "sglang.srt.mem_cache.allocation_sizing.get_decode_reserve",
                        return_value=4,
                    ),
                ):
                    retirement = window_retirement(shares_prefixes=False)
                self.assertEqual(retirement.eviction_interval, rows)


if __name__ == "__main__":
    unittest.main()
