"""Routed-experts forcing with fake capture tables, and its forced top-k."""

import contextlib
import gc
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import torch

from sglang.srt.layers.moe.topk import (
    TopK,
    TopKConfig,
    biased_topk_impl,
    fused_topk_softmax_torch_raw_logits,
    fused_topk_torch_native,
)
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components import batch_result_processor
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.runtime_context import get_forward
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.state_capturer import indexer_topk, routed_experts_forcing
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.routed_experts_forcing import (
    REFUSED_DISABLED,
    REFUSED_NO_RETURN_ROUTED_EXPERTS,
    REFUSED_ROUTES_MISSING,
    GraphForcedRoutes,
    RoutedExpertsForcing,
    _forced_routing_weights,
    _warn_fused_forced_routing_uncovered,
    admit_forcing_request,
    apply_forced_routing,
    create_graph_forced_routes,
    forcing_forward,
    gate_mirror_problem,
    set_global_routed_experts_forcing,
)
from sglang.srt.state_capturer.routed_experts_store import (
    FileRows,
    RouteLayout,
    RouteSegment,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Layer 0 is dense: its capture column stays 0 and is never held.
LAYOUT = RouteLayout(moe_layer_ids=(1, 2), top_k=2, num_logical_experts=8)
GATE = TopKConfig(top_k=2, renormalize=True, scoring_func="softmax")
# The gate itself, run eagerly: its torch.compile wrapper needs a C++ compiler.
_biased_topk = biased_topk_impl._torchdynamo_orig_callable


class _Engine:
    """Capture tables and one softmax top-2 gate per MoE layer, whose logits depend
    on the weight version and the position. Every computed position writes its
    routes at a fresh KV slot, as the capturer does; slots are never reused."""

    def __init__(self, directory=None, indexer=None, max_tokens=10_000):
        self.host = torch.zeros((512, 3, 2), dtype=torch.int32)
        self.req_to_token = torch.zeros((8, 64), dtype=torch.int64)
        self.forcing = RoutedExpertsForcing(
            layout=LAYOUT,
            max_tokens=max_tokens,
            host_table=self.host,
            pin_memory=False,
            directory=directory,
            indexer=indexer,
        )
        self.version = 0
        self._next_slot = 0
        self._next_pool_idx = 0

    def gate(self, positions, layer, version=None):
        version = self.version if version is None else version
        generator = torch.Generator().manual_seed(version * 1000 + layer)
        logits = torch.randn((64, 8), generator=generator)[positions]
        weights, ids = torch.softmax(logits, dim=-1).topk(2)
        return ids.int(), weights / weights.sum(-1, keepdim=True), logits

    def request(self, key, tokens, *, force_len, return_routed_experts=True):
        req = Req(
            f"rid-{self._next_pool_idx}",
            "",
            array("q", tokens),
            SamplingParams(),
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=force_len,
        )
        return req, admit_forcing_request(req, key=key)

    def extend(self, req, start, stop):
        """A scheduled extend: positions [start, stop), forced where held."""
        batch = self.forcing.build_batch(
            reqs=[req], prefix_lens=[start], extend_lens=[stop - start]
        )
        slots = self._alloc(req, start, stop)
        with (
            contextlib.nullcontext()
            if batch is None
            else forcing_forward(batch, device="cpu")
        ):
            for layer in LAYOUT.moe_layer_ids:
                ids, weights, logits = self.gate(torch.arange(start, stop), layer)
                if (forced := get_forward().routed_experts_forced) is not None:
                    ids, weights = forced.force_routing(
                        topk_ids=ids,
                        topk_weights=weights,
                        router_logits=logits,
                        layer_id=layer,
                        topk_config=GATE,
                        packed=False,
                    )
                self.host[slots, layer] = ids
            self.index(slots, torch.arange(start, stop))
        return batch

    def index(self, slots, positions):
        """The index layers of a forward, after its gates; none here."""

    def decode(self, req, steps):
        """Decode steps, which compute only new positions and are never forced."""
        for _ in range(steps):
            position = len(req.origin_input_ids) + len(req.output_ids) - 1
            slots = self._alloc(req, position, position + 1)
            for layer in LAYOUT.moe_layer_ids:
                self.host[slots, layer] = self.gate(torch.tensor([position]), layer)[0]
            self.index(slots, torch.tensor([position]))
            req.output_ids.append(100 + position)

    def retract(self, req):
        self.forcing.snapshot_on_retract(req, req_to_token=self.req_to_token)
        req.kv.req_pool_idx = None
        req.kv.kv_committed_len = 0

    def collect(self, req):
        """Collect rows [force_len, n - 1) as the result processor does."""
        n = len(req.origin_input_ids) + len(req.output_ids)
        slots = self.req_to_token[
            req.kv.req_pool_idx, req.routed_experts_start_len : n - 1
        ]
        req.routed_experts = self.host[slots]

    def finish(self, req):
        self.collect(req)
        self.forcing.commit_on_finish(req, req_to_token=self.req_to_token)

    def rows(self, req, start, stop):
        slots = self.req_to_token[req.kv.req_pool_idx, start:stop]
        return LAYOUT.narrow(self.host[slots].numpy())

    def gate_rows(self, start, stop, version):
        positions = torch.arange(start, stop)
        return np.stack(
            [self.gate(positions, layer, version)[0].numpy() for layer in (1, 2)], 1
        )

    def _alloc(self, req, start, stop):
        if req.kv.req_pool_idx is None:
            req.kv.req_pool_idx = self._next_pool_idx
            self._next_pool_idx += 1
        slots = torch.arange(self._next_slot, self._next_slot + stop - start)
        self._next_slot += stop - start
        self.req_to_token[req.kv.req_pool_idx, start:stop] = slots
        req.kv.kv_committed_len = stop
        return slots


def _same_sets(a, b):
    return np.array_equal(np.sort(a, axis=-1), np.sort(b, axis=-1))


class TestRoutedExpertsForcing(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.engine = _Engine()
        set_global_routed_experts_forcing(self.engine.forcing)

    def test_session_walk_through(self):
        """Turn 1 is retracted mid-decode and re-prefills under new weights; turn 2
        re-prefills under newer ones. Every recomputed held row keeps its experts."""
        engine = self.engine
        prompt = list(range(10, 16))
        turn1, refusal = engine.request("s", prompt, force_len=0)
        self.assertIsNone(refusal)
        self.assertEqual(turn1.extra_key, "routed_experts_session:s")
        self.assertIsNone(engine.extend(turn1, 0, 6))  # nothing held yet
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        before = engine.rows(turn1, 0, 9)

        engine.retract(turn1)  # 6 prompt + 4 output tokens: rows [0, 9) were kept
        self.assertEqual(turn1.routed_experts_forcing_state.held.end, 9)
        engine.version = 1
        batch = engine.extend(turn1, 0, 10)
        self.assertEqual(int(batch.mask.sum()), 9)
        self.assertTrue(_same_sets(engine.rows(turn1, 0, 9), before))
        self.assertFalse(_same_sets(engine.gate_rows(0, 9, version=1), before))
        turn1.output_ids.append(98)
        engine.decode(turn1, 2)
        engine.finish(turn1)
        committed = engine.rows(turn1, 0, 12)
        self.assertEqual(
            turn1.routed_experts_forcing_state.meta_info(),
            {
                "held_tokens": 0,
                "forced_tokens": 9,
                "unforced_tokens": 0,
                "retract_snapshots": 1,
            },
        )

        tokens = prompt + list(turn1.output_ids) + [7, 8, 9]
        turn2, refusal = engine.request("s", tokens, force_len=12)
        self.assertIsNone(refusal)
        engine.version = 2
        self.assertEqual(int(engine.extend(turn2, 0, 16).mask.sum()), 12)
        self.assertTrue(_same_sets(engine.rows(turn2, 0, 12), committed))
        self.assertFalse(_same_sets(engine.gate_rows(0, 12, version=2), committed))
        self.assertEqual(
            turn2.routed_experts_forcing_state.meta_info(),
            {
                "held_tokens": 12,
                "forced_tokens": 12,
                "unforced_tokens": 0,
                "retract_snapshots": 0,
            },
        )

    def test_directory_holds_retract_snapshots_and_commits(self):
        """With a directory, a retract's snapshot and the committed turn are
        forced from files."""
        with tempfile.TemporaryDirectory() as directory:
            engine = _Engine(directory=directory)
            set_global_routed_experts_forcing(engine.forcing)
            prompt = list(range(10, 16))
            turn1, _ = engine.request("s", prompt, force_len=0)
            engine.extend(turn1, 0, 6)
            turn1.output_ids.append(99)
            engine.decode(turn1, 3)
            before = engine.rows(turn1, 0, 9)

            engine.retract(turn1)
            (snapshot,) = turn1.routed_experts_forcing_state.held.segments
            self.assertIsInstance(snapshot.routes, FileRows)
            engine.version = 1
            self.assertEqual(int(engine.extend(turn1, 0, 10).mask.sum()), 9)
            self.assertTrue(_same_sets(engine.rows(turn1, 0, 9), before))
            engine.finish(turn1)
            committed = engine.rows(turn1, 0, 9)

            tokens = prompt + list(turn1.output_ids) + [7, 8]
            turn2, refusal = engine.request("s", tokens, force_len=9)
            self.assertIsNone(refusal)
            for segment in turn2.routed_experts_forcing_state.held.segments:
                self.assertIsInstance(segment.routes, FileRows)
            engine.version = 2
            self.assertEqual(int(engine.extend(turn2, 0, 12).mask.sum()), 9)
            self.assertTrue(_same_sets(engine.rows(turn2, 0, 9), committed))

    def test_radix_namespace_composes_with_an_existing_extra_key(self):
        req = Req(
            "r",
            "",
            array("q", [1, 2]),
            SamplingParams(),
            extra_key="ns",
            lora_id="lora",
        )
        req.return_routed_experts = True
        self.assertIsNone(admit_forcing_request(req, key="s"))
        self.assertEqual(req.extra_key, "nslora|routed_experts_session:s")

    def test_refused_requests_never_run(self):
        """Any turn whose held rows fall short of its force length is refused
        before it computes anything, and says why in its meta_info."""
        engine = self.engine
        prompt = list(range(20, 32))
        turn1, _ = engine.request("s", prompt, force_len=0)
        engine.extend(turn1, 0, 12)
        turn1.output_ids.append(5)
        engine.finish(turn1)

        tokens = prompt + [5, 6]
        cases = [
            ("other", tokens, {}, REFUSED_ROUTES_MISSING, "held=0 requested=12"),
            (
                "s",
                prompt[:3] + [0] * 9 + [5, 6],
                {},
                REFUSED_ROUTES_MISSING,
                "held=3 requested=12",
            ),
            (
                "s",
                tokens,
                {"return_routed_experts": False},
                REFUSED_NO_RETURN_ROUTED_EXPERTS,
                "set return_routed_experts",
            ),
        ]
        for key, token_ids, kwargs, code, detail in cases:
            req, refusal = engine.request(key, token_ids, force_len=12, **kwargs)
            # The reason code is the message up to its first ":".
            self.assertEqual(refusal, f"{code}: {detail}")
            self.assertIsNone(req.extra_key)
            self.assertEqual(
                req.routed_experts_forcing_state.meta_info()["refused"], code
            )
        self.assertEqual(engine.forcing.refused_requests, 3)

        set_global_routed_experts_forcing(None)
        req, refusal = engine.request("s", prompt, force_len=0)
        self.assertEqual(
            refusal,
            f"{REFUSED_DISABLED}: start the server with --enable-routed-experts-forcing",
        )
        self.assertIsNone(req.routed_experts_forcing_state)

    def test_retract_snapshot_excludes_in_flight_rows(self):
        """Under overlap scheduling a retract can land while the request's last
        forward is in flight, before the capture writes its rows: those rows must
        be recomputed, never read."""
        engine = self.engine
        req, _ = engine.request("s", list(range(8)), force_len=0)
        engine.extend(req, 0, 8)
        # The prefill's rows are not written yet: an expert id that cannot exist.
        engine.host[engine.req_to_token[req.kv.req_pool_idx, :8]] = 200
        engine.retract(req)
        state = req.routed_experts_forcing_state
        self.assertEqual((state.held.end, state.retract_snapshots), (0, 0))

        engine.extend(req, 0, 8)
        req.output_ids.append(5)
        engine.decode(req, 2)  # positions 8 and 9; 3 tokens kept
        in_flight = engine._alloc(req, 10, 11)
        engine.host[in_flight] = 200
        engine.retract(req)
        self.assertEqual(state.held.end, 10)

    def test_failed_commit_refuses_next_turn(self):
        """A commit that comes after another attempt of its turn committed, or
        whose collected routes do not fit its tokens, drops the session's rows
        instead of raising in the scheduler: the next turn is refused."""
        prompt = list(range(30, 36))
        tokens = prompt + [1, 2, 3]
        for spoil in ("stale", "short", "missing"):
            with self.subTest(spoil):
                engine = _Engine()
                set_global_routed_experts_forcing(engine.forcing)
                turn1, _ = engine.request("s", prompt, force_len=0)
                engine.extend(turn1, 0, 6)
                turn1.output_ids.append(1)
                engine.finish(turn1)
                attempts = [engine.request("s", tokens, force_len=6)[0] for _ in "ab"]
                for req in attempts:
                    engine.extend(req, 0, 9)
                    req.output_ids.append(4)
                if spoil == "stale":
                    engine.finish(attempts[1])
                engine.collect(attempts[0])
                if spoil == "short":
                    attempts[0].routed_experts = attempts[0].routed_experts[:-1]
                elif spoil == "missing":
                    attempts[0].routed_experts = None
                engine.forcing.commit_on_finish(
                    attempts[0], req_to_token=engine.req_to_token
                )
                self.assertEqual(engine.forcing.dropped_commits, 1)
                _, refusal = engine.request("s", tokens + [4], force_len=9)
                self.assertEqual(
                    refusal, f"{REFUSED_ROUTES_MISSING}: held=0 requested=9"
                )

    def test_unchanged_set_keeps_the_gate_order_and_weights(self):
        """A held row whose experts the gate picks again in another order moves no
        bit, so forcing composes with captures that sort each row."""
        forcing = self.engine.forcing
        positions = torch.arange(4)
        ids, weights, logits = self.engine.gate(positions, layer=1)
        req, _ = self.engine.request("s", [1, 2, 3, 4, 5], force_len=0)
        held = ids.flip(-1).numpy().astype(np.uint8)
        state = req.routed_experts_forcing_state
        state.held = state.held.extended(
            RouteSegment(start=0, routes=np.stack([held, held], 1))
        )
        batch = forcing.build_batch(reqs=[req], prefix_lens=[0], extend_lens=[4])
        with forcing_forward(batch, device="cpu"):
            forced = get_forward().routed_experts_forced
            for layer in LAYOUT.moe_layer_ids:
                out_ids, out_weights = forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=layer,
                    topk_config=GATE,
                    packed=False,
                )
                self.assertTrue(torch.equal(out_ids, ids))
                self.assertTrue(torch.equal(out_weights, weights))

    def test_unforced_layer_raises(self):
        req, _ = self.engine.request("s", [1, 2, 3], force_len=0)
        state = req.routed_experts_forcing_state
        state.held = state.held.extended(
            RouteSegment(start=0, routes=np.zeros((2, 2, 2), dtype=np.uint8))
        )
        batch = self.engine.forcing.build_batch(
            reqs=[req], prefix_lens=[0], extend_lens=[3]
        )
        ids, weights, logits = self.engine.gate(torch.arange(3), layer=1)
        with self.assertRaisesRegex(RuntimeError, r"MoE layers \[2\]"):
            with forcing_forward(batch, device="cpu"):
                get_forward().routed_experts_forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=1,
                    topk_config=GATE,
                    packed=False,
                )


INDEX_LAYERS, INDEX_TOPK = 2, 4


class TestGraphForcedRoutes(CustomTestCase):
    """A prefill graph's forcing: gates recorded once on static rows, which every
    replay loads. ``_captured`` stands for the graph: the gates of a padded forward
    of BUCKET rows, reading the rows through the object they were recorded with."""

    BUCKET = 8

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.engine = _Engine()
        set_global_routed_experts_forcing(self.engine.forcing)
        self.graph = GraphForcedRoutes(
            forcing=self.engine.forcing, max_tokens=12, device="cpu"
        )
        with self.graph.forward(self.BUCKET, capture=True):
            self.forced = get_forward().routed_experts_forced
            self._captured(0)

    def _captured(self, start):
        """The gates of positions [start, start + BUCKET), as the graph replays them."""
        rows = []
        for layer in LAYOUT.moe_layer_ids:
            ids, weights, logits = self.engine.gate(
                torch.arange(start, start + self.BUCKET), layer
            )
            rows.append(
                self.forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=layer,
                    topk_config=GATE,
                    packed=False,
                )
            )
        return rows

    def _eager(self, batch, start, num_tokens):
        rows = []
        with forcing_forward(batch, device="cpu"):
            for layer in LAYOUT.moe_layer_ids:
                ids, weights, logits = self.engine.gate(
                    torch.arange(start, start + num_tokens), layer
                )
                rows.append(
                    get_forward().routed_experts_forced.force_routing(
                        topk_ids=ids,
                        topk_weights=weights,
                        router_logits=logits,
                        layer_id=layer,
                        topk_config=GATE,
                        packed=False,
                    )
                )
        return rows

    def _held_request(self, held_rows):
        """A request that holds rows of other experts than the gate's for its
        first ``held_rows`` positions."""
        req, _ = self.engine.request("s", list(range(1, 12)), force_len=0)
        routes = np.stack(
            [
                self.engine.gate(torch.arange(held_rows), layer, version=7)[0].numpy()
                for layer in LAYOUT.moe_layer_ids
            ],
            1,
        ).astype(np.uint8)
        state = req.routed_experts_forcing_state
        state.held = state.held.extended(RouteSegment(start=0, routes=routes))
        return req

    def _assert_replays_as_eager(self, batch, start, num_tokens):
        self.graph.load(batch, num_tokens=num_tokens)
        replayed = self._captured(start)
        own = [
            self.engine.gate(torch.arange(start, start + self.BUCKET), layer)[:2]
            for layer in LAYOUT.moe_layer_ids
        ]
        if batch is None:
            expected = [(ids[:num_tokens], w[:num_tokens]) for ids, w in own]
        else:
            expected = self._eager(batch, start, num_tokens)
        for (ids, weights), (eager_ids, eager_weights), (own_ids, own_weights) in zip(
            replayed, expected, own, strict=True
        ):
            self.assertTrue(torch.equal(ids[:num_tokens], eager_ids))
            self.assertTrue(torch.equal(weights[:num_tokens], eager_weights))
            # The padded rows are never forced.
            self.assertTrue(torch.equal(ids[num_tokens:], own_ids[num_tokens:]))
            self.assertTrue(torch.equal(weights[num_tokens:], own_weights[num_tokens:]))

    def test_every_replay_forces_its_own_rows(self):
        """Replays of one captured graph, each after loading its extend: a forced
        extend, a shorter one, an unforced one. Each routes as its eager forward."""
        forcing = self.engine.forcing
        req = self._held_request(6)
        full = forcing.build_batch(reqs=[req], prefix_lens=[0], extend_lens=[7])
        self.assertEqual(full.mask.tolist(), [True] * 6 + [False])
        self._assert_replays_as_eager(full, 0, 7)
        changed = [
            int((ids[:6] != self.engine.gate(torch.arange(6), layer)[0]).any(-1).sum())
            for layer, (ids, _) in zip(LAYOUT.moe_layer_ids, self._captured(0))
        ]
        self.assertGreater(min(changed), 0)  # the held rows are not the gate's own

        # Positions [4, 7): rows 0 and 1 are forced, and row 2 on, which the
        # replay before forced, no longer is.
        short = forcing.build_batch(reqs=[req], prefix_lens=[4], extend_lens=[3])
        self.assertEqual(short.mask.tolist(), [True, True, False])
        self._assert_replays_as_eager(short, 4, 3)

        self._assert_replays_as_eager(None, 0, 5)
        self._assert_replays_as_eager(full, 0, 7)

    def test_load_refuses_rows_of_another_extend(self):
        req = self._held_request(6)
        batch = self.engine.forcing.build_batch(
            reqs=[req], prefix_lens=[0], extend_lens=[7]
        )
        with self.assertRaisesRegex(ValueError, "6 rows but 7 forcing rows"):
            self.graph.load(batch, num_tokens=6)

    def test_load_that_raises_leaves_no_forced_row(self):
        """A load that fails after it copied its mask: the next replay still
        forces only its own rows."""
        req = self._held_request(6)
        batch = self.engine.forcing.build_batch(
            reqs=[req], prefix_lens=[0], extend_lens=[7]
        )
        broken = msgspec.structs.replace(batch, routes=batch.routes[:3])
        with self.assertRaises(RuntimeError):
            self.graph.load(broken, num_tokens=7)
        self._assert_replays_as_eager(None, 0, 5)

    def test_capture_requires_every_gate(self):
        """A capture whose forward did not force every MoE layer raises; a replay,
        whose captured gates do not run again, does not."""
        ids, weights, logits = self.engine.gate(torch.arange(self.BUCKET), layer=1)

        def forward(capture):
            with self.graph.forward(self.BUCKET, capture=capture):
                get_forward().routed_experts_forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=1,
                    topk_config=GATE,
                    packed=False,
                )

        with self.assertRaisesRegex(RuntimeError, r"MoE layers \[2\]"):
            forward(capture=True)
        forward(capture=False)
        self.assertIsNone(get_forward().routed_experts_forced)

    def test_created_only_under_its_flag(self):
        module = "sglang.srt.state_capturer.routed_experts_forcing"
        flag = f"{module}._PREFILL_GRAPH_FORCED_ROUTING"
        self.assertIsNone(create_graph_forced_routes(max_tokens=8, device="cpu"))
        with patch(flag, True):
            self.assertIsInstance(
                create_graph_forced_routes(max_tokens=8, device="cpu"),
                GraphForcedRoutes,
            )
            set_global_routed_experts_forcing(None)
            self.assertIsNone(create_graph_forced_routes(max_tokens=8, device="cpu"))


def _pack(topk):
    """Rows negated and a column wider: the Elias-Fano cache also stores a row
    in another width than its top-k."""
    return torch.nn.functional.pad(-topk, (0, 1))


class _PackedHostCache(indexer_topk.NvmeMmapHostCache):
    def __init__(self, num_tokens, num_layers, topk_size, *args, **kwargs):
        super().__init__(num_tokens, num_layers, topk_size + 1, *args, **kwargs)

    def write_rows(self, out_cache_loc, topk):
        super().write_rows(out_cache_loc, _pack(topk))


class _PackedCapturer(indexer_topk.IndexerTopkCapturer):
    """Unpacks on the device what ``_PackedHostCache`` stores."""

    stored_topk_size = INDEX_TOPK + 1

    def unpack_held(self, stored):
        return -stored[..., :INDEX_TOPK]


def _indexer_capturer(tmp, cache_cls=indexer_topk.NvmeMmapHostCache, capturer_cls=None):
    """The capturer of the rank that keeps indexer rows, or of one that keeps none."""
    cache = cache_cls and cache_cls(
        512, INDEX_LAYERS, INDEX_TOPK, "test", cache_dir=tmp, evict_interval_bytes=0
    )
    if capturer_cls is None:
        capturer_cls = (
            _PackedCapturer
            if cache_cls is _PackedHostCache
            else indexer_topk.IndexerTopkCapturer
        )
    capturer = capturer_cls.__new__(capturer_cls)
    BaseTopkCapturer.__init__(
        capturer,
        512,
        1,
        INDEX_LAYERS,
        INDEX_TOPK,
        "cpu",
        "test",
        allocate_host_cache=False,
        allocate_device_cache=False,
        host_cache=cache,
    )
    capturer.num_indexer_layers, capturer.index_topk = INDEX_LAYERS, INDEX_TOPK
    return capturer


class _IndexerEngine(_Engine):
    """An engine whose index layers select by weight version and position, take
    the forward's forced rows, and capture what they attend."""

    def __init__(self, capturer, **kwargs):
        super().__init__(indexer=capturer, **kwargs)
        self.capturer = capturer
        # What each index layer attended in the last forward: [rows, layers, topk].
        self.attended = None

    @staticmethod
    def selection(positions, version):
        layers = torch.arange(INDEX_LAYERS)[None, :, None]
        ranks = torch.arange(INDEX_TOPK)[None, None, :]
        rows = 1000 * version + 100 * layers + 10 * positions[:, None, None] + ranks
        return rows.to(torch.int32)

    def index(self, slots, positions):
        selected = self.selection(positions, self.version)
        if (forced := get_forward().routed_experts_forced) is not None:
            for slot in range(INDEX_LAYERS):
                if (held := forced.indexer_topk(slot)) is not None:
                    rows, topk = held
                    selected[:, slot].index_copy_(0, rows, topk)
        self.attended = selected
        if self.capturer.has_host_cache:
            self.capturer.host_cache.write_rows(slots, selected)


class TestIndexerForcing(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.tmp = enter_scope(self, tempfile.TemporaryDirectory())

    def engine(self, cache_cls=indexer_topk.NvmeMmapHostCache, **kwargs):
        capturer = _indexer_capturer(self.tmp, cache_cls)
        self.addCleanup(capturer.destroy)
        engine = _IndexerEngine(capturer, **kwargs)
        set_global_routed_experts_forcing(engine.forcing)
        return engine

    def held_files(self):
        return [
            name
            for _, _, names in os.walk(self.tmp)
            for name in names
            if ".rows" in name
        ]

    def test_recomputed_rows_attend_and_capture_the_held_top_k(self):
        """A retract's re-prefill and the next turn's prefill run under newer
        weights; every held row attends the top-k first computed for it, which is
        also what the capture cache then holds for the client."""
        for cache_cls in (indexer_topk.NvmeMmapHostCache, _PackedHostCache):
            with self.subTest(cache_cls.__name__):
                engine = self.engine(cache_cls)
                prompt = list(range(10, 16))
                turn1, _ = engine.request("s", prompt, force_len=0)
                engine.extend(turn1, 0, 6)
                turn1.output_ids.append(99)
                engine.decode(turn1, 3)
                first = engine.selection(torch.arange(9), version=0)

                engine.retract(turn1)  # rows [0, 9) are held
                (snapshot,) = turn1.routed_experts_forcing_state.held.segments
                self.assertEqual(len(snapshot.indexer), 9)
                engine.version = 1
                batch = engine.extend(turn1, 0, 10)
                self.assertEqual(batch.forced_rows.tolist(), list(range(9)))
                # The held rows leave the host as the cache stores them.
                self.assertTrue(
                    torch.equal(engine.capturer.unpack_held(batch.indexer), first)
                )
                self.assertTrue(torch.equal(engine.attended[:9], first))
                # Row 9 was never computed before: it selects for itself.
                self.assertTrue(
                    torch.equal(
                        engine.attended[9:],
                        engine.selection(torch.tensor([9]), version=1),
                    )
                )
                turn1.output_ids.append(98)
                engine.decode(turn1, 2)
                engine.finish(turn1)
                slots = engine.req_to_token[turn1.kv.req_pool_idx, :12]
                committed = engine.capturer.unpack_held(
                    engine.capturer.host_cache.read_rows(slots)
                )
                self.assertTrue(torch.equal(committed[:9], first))

                tokens = prompt + list(turn1.output_ids) + [7, 8, 9]
                turn2, refusal = engine.request("s", tokens, force_len=12)
                self.assertIsNone(refusal)
                engine.version = 2
                # A chunked prefill: each chunk takes its own rows.
                for start, stop in ((0, 5), (5, 16)):
                    batch = engine.extend(turn2, start, stop)
                    forced = min(stop, 12) - start
                    self.assertEqual(batch.forced_rows.tolist(), list(range(forced)))
                    self.assertTrue(
                        torch.equal(
                            engine.attended[:forced], committed[start : start + forced]
                        )
                    )

    def test_mixed_batch_forces_only_the_held_rows(self):
        """Two requests in one extend: the held rows of the second sit after the
        first one's rows."""
        engine = self.engine()
        fresh, _ = engine.request("a", [1, 2, 3], force_len=0)
        held, _ = engine.request("b", list(range(10, 16)), force_len=0)
        engine.extend(held, 0, 6)
        held.output_ids.append(99)
        engine.decode(held, 2)
        engine.retract(held)  # rows [0, 8)
        batch = engine.forcing.build_batch(
            reqs=[fresh, held], prefix_lens=[0, 2], extend_lens=[3, 7]
        )
        self.assertEqual(batch.forced_rows.tolist(), [3, 4, 5, 6, 7, 8])
        self.assertTrue(
            torch.equal(batch.indexer, engine.selection(torch.arange(2, 8), version=0))
        )
        # Decode rows appended to the extend are never forced.
        self.assertEqual(batch.padded_to(12).forced_rows.tolist(), [3, 4, 5, 6, 7, 8])

    def test_rank_that_keeps_no_rows_forces_the_same_rows(self):
        """Only the rank that sends outputs keeps indexer rows; the others hold
        the same ranges and take the rows it broadcasts."""
        engine = self.engine(cache_cls=None)
        turn1, _ = engine.request("s", list(range(10, 16)), force_len=0)
        engine.extend(turn1, 0, 6)
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        engine.retract(turn1)
        (snapshot,) = turn1.routed_experts_forcing_state.held.segments
        self.assertIsNone(snapshot.indexer)
        batch = engine.forcing.build_batch(
            reqs=[turn1], prefix_lens=[0], extend_lens=[10]
        )
        self.assertEqual(batch.forced_rows.tolist(), list(range(9)))
        self.assertIsNone(batch.indexer)
        sent = engine.selection(torch.arange(9), version=0)
        group = SimpleNamespace(broadcast=lambda topk, src: topk.copy_(sent))
        two_ranks = SimpleNamespace(attn_tp_size=2, attn_tp_group=group)
        with (
            patch.object(routed_experts_forcing, "get_parallel", lambda: two_ranks),
            forcing_forward(batch, device="cpu"),
        ):
            forced = get_forward().routed_experts_forced
            for layer in LAYOUT.moe_layer_ids:
                ids, weights, logits = engine.gate(torch.arange(10), layer)
                forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=layer,
                    topk_config=GATE,
                    packed=False,
                )
            for slot in range(INDEX_LAYERS):
                rows, topk = forced.indexer_topk(slot)
                self.assertEqual(rows.tolist(), list(range(9)))
                self.assertTrue(torch.equal(topk, sent[:, slot]))
        engine.extend(turn1, 0, 10)
        turn1.output_ids.append(98)
        engine.finish(turn1)
        self.assertEqual(self.held_files(), [])

    def test_rank_that_keeps_no_rows_receives_them_as_they_are_stored(self):
        """Packed rows are broadcast packed, in another width than their top-k."""
        capturer = _indexer_capturer(self.tmp, None, _PackedCapturer)
        sent = _IndexerEngine.selection(torch.arange(9), version=0)
        batch = SimpleNamespace(forced_rows=torch.arange(9), indexer=None)
        group = SimpleNamespace(broadcast=lambda stored, src: stored.copy_(_pack(sent)))
        two_ranks = SimpleNamespace(attn_tp_size=2, attn_tp_group=group)
        with patch.object(routed_experts_forcing, "get_parallel", lambda: two_ranks):
            rows, topk = routed_experts_forcing._forced_indexer_topk(
                batch, capturer, device="cpu"
            )
        self.assertEqual(rows.tolist(), list(range(9)))
        self.assertTrue(torch.equal(topk, sent))

    def test_unforced_rows_of_each_request(self):
        """An index layer selects only for a forward's unforced rows: those of a
        request that holds none, and a recomputed turn's new token."""
        engine = self.engine()
        held, _ = engine.request("s", list(range(10, 16)), force_len=0)
        engine.extend(held, 0, 6)
        held.output_ids.append(99)
        engine.decode(held, 3)
        engine.retract(held)
        new, _ = engine.request("t", list(range(20, 24)), force_len=0)
        batch = engine.forcing.build_batch(
            reqs=[new, held], prefix_lens=[0, 0], extend_lens=[4, 10]
        )
        forced = routed_experts_forcing._ForcedForward(
            batch=batch.to_device("cpu"), layer_ordinals={}, host_mask=batch.mask
        )
        rows, rows_per_request = forced.unforced_rows([4, 10])
        self.assertEqual(rows.tolist(), [0, 1, 2, 3, 13])
        self.assertEqual(rows_per_request, [4, 1])

    def test_no_rows_hold_no_file(self):
        engine = self.engine()
        none = torch.empty(0, dtype=torch.int64)
        self.assertIsNone(engine.forcing._hold_indexer_rows(none))
        self.assertEqual(self.held_files(), [])

    def test_unforced_index_layer_fails_the_forward(self):
        engine = self.engine()
        req, _ = engine.request("s", list(range(10, 16)), force_len=0)
        engine.extend(req, 0, 6)
        req.output_ids.append(99)
        engine.decode(req, 2)
        engine.retract(req)
        batch = engine.forcing.build_batch(reqs=[req], prefix_lens=[0], extend_lens=[9])
        with self.assertRaisesRegex(RuntimeError, r"capture slots \[1\]"):
            with forcing_forward(batch, device="cpu"):
                forced = get_forward().routed_experts_forced
                for layer in LAYOUT.moe_layer_ids:
                    ids, weights, logits = engine.gate(torch.arange(9), layer)
                    forced.force_routing(
                        topk_ids=ids,
                        topk_weights=weights,
                        router_logits=logits,
                        layer_id=layer,
                        topk_config=GATE,
                        packed=False,
                    )
                forced.indexer_topk(0)

    def test_held_files_go_with_their_rows(self):
        """A retract's file goes with its request, a committed turn's with its
        session's eviction; a cut turn keeps only its own rows."""
        engine = self.engine(max_tokens=20)
        prompt = list(range(10, 16))
        turn1, _ = engine.request("s", prompt, force_len=0)
        engine.extend(turn1, 0, 6)
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        engine.retract(turn1)
        self.assertEqual(len(self.held_files()), 1)
        engine.extend(turn1, 0, 10)
        turn1.output_ids.append(98)
        engine.finish(turn1)  # commits rows [0, 10) in a file of the turn
        tokens = prompt + list(turn1.output_ids) + [7]
        del turn1
        gc.collect()
        self.assertEqual(len(self.held_files()), 1)

        # A retried turn 2 that forces fewer rows than the session holds.
        turn2, refusal = engine.request("s", tokens, force_len=8)
        self.assertIsNone(refusal)
        engine.extend(turn2, 0, 12)
        turn2.output_ids.append(97)
        engine.finish(turn2)  # rows [0, 8) of the cut turn, then [8, 12)
        (cut, own) = engine.forcing.store.admit(
            "s", token_ids=tokens + [97], force_len=12
        ).rows.segments
        self.assertEqual((len(cut.indexer), len(own.indexer)), (8, 4))
        self.assertIsNone(cut.indexer.base)
        del turn2, cut, own
        gc.collect()
        self.assertEqual(len(self.held_files()), 2)

        other, _ = engine.request("t", list(range(40, 52)), force_len=0)
        engine.extend(other, 0, 12)
        other.output_ids.append(1)
        engine.finish(other)  # 12 + 12 rows exceed the budget: "s" is evicted
        del other
        gc.collect()
        self.assertEqual(len(self.held_files()), 1)


class TestMappedResponseRows(CustomTestCase):
    """Under ``MAP_HELD_ENV`` a finished request returns the indexer rows its
    commit held from a mapping of their file: the rows, dtype and shape that the
    cache copies out without it."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.tmp = enter_scope(self, tempfile.TemporaryDirectory())

    def engine(self, maps_held=True, cache_cls=indexer_topk.NvmeMmapHostCache):
        value = "1" if maps_held else "0"
        with patch.dict(os.environ, {indexer_topk.MAP_HELD_ENV: value}):
            capturer = _indexer_capturer(self.tmp, cache_cls)
        self.addCleanup(capturer.destroy)
        engine = _IndexerEngine(capturer)
        set_global_routed_experts_forcing(engine.forcing)
        indexer_topk.set_global_indexer_capturer(capturer)
        return engine

    def held_files(self):
        return [
            os.path.join(root, name)
            for root, _, names in os.walk(self.tmp)
            for name in names
            if ".rows" in name
        ]

    @staticmethod
    def request(engine, key, tokens, *, force_len, return_indexer_topk=True):
        req = Req(
            "rid",
            "",
            array("q", tokens),
            SamplingParams(),
            return_routed_experts=True,
            return_indexer_topk=return_indexer_topk,
            routed_experts_start_len=force_len,
        )
        if key is not None:
            assert admit_forcing_request(req, key=key) is None
        return req

    @staticmethod
    def copied_out(engine, req):
        """The rows of the response as the cache holds them at the finish."""
        n = len(req.origin_input_ids) + len(req.output_ids)
        slots = engine.req_to_token[
            req.kv.req_pool_idx, req.routed_experts_start_len : n - 1
        ]
        return engine.capturer.host_cache.buffer.index_select(0, slots)

    @staticmethod
    def finish(engine, req, *, indexer=True):
        """Finish as the result processor does: the routes and their commit,
        then the indexer rows. Returns the copies out of the cache those took."""
        pool = SimpleNamespace(req_to_token=engine.req_to_token)
        routes = SimpleNamespace(
            has_host_cache=True,
            get_topk=lambda *, req_pool_idx, seqlen, req_to_token_pool, start_len: (
                engine.host[
                    req_to_token_pool.req_to_token[req_pool_idx, start_len : seqlen - 1]
                ]
            ),
        )
        cache = engine.capturer.host_cache
        processor = SimpleNamespace(req_to_token_pool=pool)
        with (
            patch.object(
                batch_result_processor, "get_global_experts_capturer", lambda: routes
            ),
            patch.object(cache, "read_rows", wraps=cache.read_rows) as read_rows,
        ):
            SchedulerBatchResultProcessor._maybe_collect_routed_experts(processor, req)
            if indexer:
                SchedulerBatchResultProcessor._maybe_collect_indexer_topk(
                    processor, req
                )
        return read_rows.call_count

    def assert_sent_as(self, rows, expected):
        self.assertEqual(rows.dtype, expected.dtype)
        self.assertEqual(rows.shape, expected.shape)
        self.assertTrue(torch.equal(rows, expected))
        sent, copied = rows.numpy(), expected.numpy()
        self.assertEqual(sent.tobytes(), copied.tobytes())
        self.assertEqual(sent.flags.c_contiguous, copied.flags.c_contiguous)
        self.assertEqual(sent.flags.writeable, copied.flags.writeable)

    def _session(self, engine):
        """Two turns of a session, the first retracted and the second prefilled
        in two chunks. Returns each turn's rows, those the cache held for it, and
        the copies out of the cache its response took."""
        turns = []
        prompt = list(range(10, 16))
        turn1 = self.request(engine, "s", prompt, force_len=0)
        engine.extend(turn1, 0, 6)
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        engine.retract(turn1)  # rows [0, 9) are held, and forced below
        engine.version = 1
        engine.extend(turn1, 0, 10)
        turn1.output_ids.append(98)
        engine.decode(turn1, 2)
        expected = self.copied_out(engine, turn1)  # rows [0, 12)
        turns.append((turn1, expected, self.finish(engine, turn1)))

        tokens = prompt + list(turn1.output_ids) + [7, 8, 9]
        turn2 = self.request(engine, "s", tokens, force_len=12)
        engine.version = 2
        engine.extend(turn2, 0, 5)
        engine.extend(turn2, 5, 16)
        turn2.output_ids.append(97)
        engine.decode(turn2, 2)
        expected = self.copied_out(engine, turn2)  # rows [12, 18)
        turns.append((turn2, expected, self.finish(engine, turn2)))
        return turns

    def test_mapped_rows_are_the_rows_the_cache_copies_out(self):
        for cache_cls in (indexer_topk.NvmeMmapHostCache, _PackedHostCache):
            with self.subTest(cache_cls.__name__):
                mapped = self._session(self.engine(True, cache_cls))
                copied = self._session(self.engine(False, cache_cls))
                for (req, expected, reads), (old, old_expected, old_reads), rows in zip(
                    mapped, copied, (12, 6), strict=True
                ):
                    self.assertEqual(len(expected), rows)
                    self.assert_sent_as(req.indexer_topk, expected)
                    self.assert_sent_as(req.indexer_topk, old.indexer_topk)
                    self.assert_sent_as(old.indexer_topk, old_expected)
                    self.assertEqual((reads, old_reads), (0, 1))
                    # Neither request keeps the file past its response.
                    for finished in (req, old):
                        state = finished.routed_experts_forcing_state
                        self.assertIsNone(state.committed_indexer)
        # What the client gets: the top-k each row first attended.
        (turn1, _, _), (turn2, _, _) = self._session(self.engine())
        select = _IndexerEngine.selection
        first = torch.cat(
            [select(torch.arange(9), version=0), select(torch.arange(9, 12), version=1)]
        )
        self.assertTrue(torch.equal(turn1.indexer_topk, first))
        self.assertTrue(
            torch.equal(turn2.indexer_topk, select(torch.arange(12, 18), version=2))
        )

    def test_mapped_rows_outlive_their_file_and_their_slots(self):
        """The response is sent after the request is freed: by then its session
        may be evicted, its slots another request's, and the cache flushed."""
        engine = self.engine()
        cache = engine.capturer.host_cache
        req = self.request(engine, "s", list(range(10, 16)), force_len=0)
        engine.extend(req, 0, 6)
        req.output_ids.append(99)
        engine.decode(req, 3)
        expected = self.copied_out(engine, req).clone()
        self.assertEqual(self.finish(engine, req), 0)
        rows = req.indexer_topk
        (path,) = self.held_files()

        engine.forcing.store.invalidate("s")
        del req
        gc.collect()
        self.assertEqual(self.held_files(), [])
        cache.write_rows(
            torch.arange(64), torch.full((64, 2, 4), 77, dtype=torch.int32)
        )
        cache.on_flush_cache()
        # The next file held is another file, of another name and other rows.
        engine.version = 3
        other = self.request(engine, "t", list(range(40, 52)), force_len=0)
        engine.extend(other, 0, 12)
        other.output_ids.append(1)
        self.assertEqual(self.finish(engine, other), 0)
        self.assertNotIn(path, self.held_files())

        self.assert_sent_as(rows, expected)
        self.assertFalse(torch.equal(other.indexer_topk[:9], expected))

    def test_file_a_response_maps_is_not_written_again(self):
        """A mapping shows what is later written to its file, and faults past a
        truncation of it: whatever a session does next, a held file is written
        once, where it is made, and then removed."""
        engine = self.engine()
        cache, store = engine.capturer.host_cache, engine.forcing.store
        prompt = list(range(10, 16))
        turn1 = self.request(engine, "s", prompt, force_len=0)
        engine.extend(turn1, 0, 6)
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        expected = self.copied_out(engine, turn1).clone()
        self.assertEqual(self.finish(engine, turn1), 0)
        ((first, _, _),) = self._session_files(engine, "s")
        mapped = [(self._watched(first), turn1.indexer_topk, expected)]

        # The next turn is forced from a part of the file, holds rows of its own
        # at a retract, and commits that part as a file of the session's.
        tokens = prompt + list(turn1.output_ids) + [7, 8, 9]
        turn2 = self.request(engine, "s", tokens, force_len=5)
        engine.version = 1
        engine.extend(turn2, 0, 13)
        turn2.output_ids.append(98)
        engine.decode(turn2, 2)
        engine.retract(turn2)
        engine.version = 2
        engine.extend(turn2, 0, 16)
        turn2.output_ids.append(97)
        engine.decode(turn2, 1)
        expected = self.copied_out(engine, turn2).clone()
        self.assertEqual(self.finish(engine, turn2), 0)
        (part, _, part_rows), (own, _, own_rows) = self._session_files(engine, "s")
        self.assertEqual((part_rows, own_rows), (5, 12))
        self.assertNotIn(first, (part, own))
        mapped.append((self._watched(own), turn2.indexer_topk, expected))

        # A weight update's flush of a cache whose slots are other requests'
        # by then; and another session's commit evicts the session, whose files
        # go with it and the request forced from them.
        cache.write_rows(
            torch.arange(64), torch.full((64, 2, 4), 77, dtype=torch.int32)
        )
        cache.on_flush_cache()
        cache.evict_page_cache()
        # Neither removes a file that a session or a request still holds.
        self.assertEqual([os.fstat(fd).st_nlink for (fd, _), _, _ in mapped], [1, 1])
        store.max_tokens = 12
        other = self.request(engine, "t", list(range(40, 52)), force_len=0)
        engine.extend(other, 0, 12)
        other.output_ids.append(1)
        self.assertEqual(self.finish(engine, other), 0)
        self.assertEqual(list(store._entries), ["t"])
        del turn2
        gc.collect()

        for (fd, size), rows, expected in mapped:
            now = os.fstat(fd)
            self.assertEqual((now.st_nlink, now.st_size, now.st_mtime_ns), (0, size, 0))
            self.assertEqual(os.pread(fd, size, 0), expected.numpy().tobytes())
            self.assert_sent_as(rows, expected)

    def _watched(self, path):
        """``path`` open, and its size: any write to the file from here on
        moves its modification time off zero."""
        fd = os.open(path, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        os.utime(fd, ns=(0, 0))
        return fd, os.fstat(fd).st_size

    @staticmethod
    def _session_files(engine, key):
        """``(file, first row, rows)`` of the indexer rows the store keeps for
        ``key``."""
        rows = engine.forcing.store._entries[key].rows
        return list(rows.indexer_spans(0, rows.end))

    def test_mapping_is_private_to_the_response(self):
        """Nothing written to a response's rows reaches the file the session's
        next turn is forced from."""
        engine = self.engine()
        cache = engine.capturer.host_cache
        stored = torch.arange(8 * 2 * 4, dtype=torch.int32).view(8, 2, 4)
        cache.write_rows(torch.arange(8), stored)
        path = cache.hold_rows(torch.arange(8))
        self.addCleanup(os.remove, path)

        rows = cache.map_held_rows(path, 2, 5)

        self.assert_sent_as(rows, stored[2:7].contiguous())
        rows.fill_(-1)
        held = torch.empty((5, 2, 4), dtype=torch.int32)
        cache.read_held_rows(path, 2, 5, out=held)
        self.assertTrue(torch.equal(held, stored[2:7]))
        self.assertEqual(os.path.getsize(path), stored.numel() * 4)

    def test_other_requests_copy_their_rows_out_of_the_cache(self):
        engine = self.engine()
        # One without a session key holds no rows.
        keyless = self.request(engine, None, list(range(10, 16)), force_len=0)
        # An aborted one commits none.
        aborted = self.request(engine, "a", list(range(20, 26)), force_len=0)
        aborted.finished_reason = FINISH_ABORT()
        for req in (keyless, aborted):
            engine.extend(req, 0, 6)
            req.output_ids.append(99)
            engine.decode(req, 3)
            expected = self.copied_out(engine, req)
            self.assertEqual(self.finish(engine, req), 1)
            self.assert_sent_as(req.indexer_topk, expected)
            self.assertEqual(self.held_files(), [])
        # One that returns no indexer rows leaves its file to the session.
        silent = self.request(
            engine, "s", list(range(30, 36)), force_len=0, return_indexer_topk=False
        )
        engine.extend(silent, 0, 6)
        silent.output_ids.append(99)
        self.assertEqual(self.finish(engine, silent), 0)
        self.assertIsNone(silent.indexer_topk)
        self.assertIsNone(silent.routed_experts_forcing_state.committed_indexer)
        self.assertEqual(len(self.held_files()), 1)

    def test_commit_keeps_its_file_for_a_response_that_maps_it(self):
        """Elsewhere a finish takes no reference to the file but the session's:
        a server that collects the routes alone leaves none on the request."""
        for maps_held in (True, False):
            with self.subTest(maps_held=maps_held):
                engine = self.engine(maps_held)
                req = self.request(engine, "s", list(range(10, 16)), force_len=0)
                engine.extend(req, 0, 6)
                req.output_ids.append(99)
                engine.decode(req, 3)
                self.finish(engine, req, indexer=False)
                kept = req.routed_experts_forcing_state.committed_indexer
                (span,) = self._session_files(engine, "s")
                self.assertEqual(span[1:], (0, 9))
                self.assertEqual(
                    None if kept is None else kept.span, span if maps_held else None
                )
        # A model without index layers holds no indexer rows to keep.
        engine = _Engine()
        set_global_routed_experts_forcing(engine.forcing)
        req = self.request(engine, "s", list(range(10, 16)), force_len=0)
        engine.extend(req, 0, 6)
        req.output_ids.append(99)
        engine.finish(req)
        self.assertIsNone(req.routed_experts_forcing_state.committed_indexer)
        self.assertEqual(engine.forcing.store._entries["s"].rows.end, 6)

    def test_rows_that_are_not_the_held_files_are_copied_out_of_the_cache(self):
        engine = self.engine()
        capturer, cache = engine.capturer, engine.capturer.host_cache
        slots = torch.arange(1, 9)
        cache.write_rows(slots, _IndexerEngine.selection(torch.arange(8), version=0))
        engine.req_to_token[0, :8] = slots
        pool = SimpleNamespace(req_to_token=engine.req_to_token)
        committed = capturer.hold(slots[2:])  # rows [2, 8)

        def get_topk(start_len, **kwargs):
            with patch.object(cache, "read_rows", wraps=cache.read_rows) as read_rows:
                rows = capturer.get_topk(
                    req_pool_idx=0,
                    seqlen=9,
                    req_to_token_pool=pool,
                    start_len=start_len,
                    **kwargs,
                )
            self.assert_sent_as(rows, cache.buffer.index_select(0, slots[start_len:]))
            return read_rows.call_count

        self.assertEqual(get_topk(2, committed=committed), 0)
        # A response of fewer or more rows than the file's.
        self.assertEqual(get_topk(3, committed=committed), 1)
        self.assertEqual(get_topk(1, committed=committed), 1)
        self.assertEqual(get_topk(2), 1)
        # Rows held at a retract are returned in place of the cache's.
        held = indexer_topk.HeldIndexerRows(2)
        held.extend(cache.hold_rows(slots[2:5]), 3)
        self.assertEqual(get_topk(2, held=held, committed=committed), 1)
        # A cache that does not map: the same file, copied out.
        cache.maps_held = False
        self.assertEqual(get_topk(2, committed=committed), 1)

    def test_file_that_cannot_be_mapped_falls_back_to_the_cache(self):
        engine = self.engine()
        capturer, cache = engine.capturer, engine.capturer.host_cache
        slots = torch.arange(1, 9)
        cache.write_rows(slots, _IndexerEngine.selection(torch.arange(8), version=0))
        engine.req_to_token[0, :8] = slots
        pool = SimpleNamespace(req_to_token=engine.req_to_token)
        expected = cache.buffer.index_select(0, slots)

        def get_topk(committed):
            with patch.object(cache, "read_rows", wraps=cache.read_rows) as read_rows:
                rows = capturer.get_topk(
                    req_pool_idx=0,
                    seqlen=9,
                    req_to_token_pool=pool,
                    committed=committed,
                )
            self.assert_sent_as(rows, expected)
            return read_rows.call_count

        short, missing = capturer.hold(slots), capturer.hold(slots)
        os.truncate(short.span[0], os.path.getsize(short.span[0]) - 1)
        os.remove(missing.span[0])
        with self.assertLogs(indexer_topk.logger, "WARNING") as logs:
            self.assertEqual(get_topk(short), 1)
            self.assertEqual(get_topk(missing), 1)
        # Once: every later response would repeat it.
        (warning,) = logs.output
        self.assertIn("could not map held rows", warning)
        self.assertEqual(get_topk(capturer.hold(slots)), 0)

    def test_elias_fano_rows_leave_as_unsigned_words(self):
        engine = self.engine()
        req = self.request(engine, "s", list(range(10, 16)), force_len=0)
        engine.extend(req, 0, 6)
        req.output_ids.append(99)
        engine.decode(req, 3)
        expected = self.copied_out(engine, req)
        engine.capturer._ef = SimpleNamespace()
        self.assertEqual(self.finish(engine, req), 0)
        self.assert_sent_as(req.indexer_topk, expected.view(torch.uint32))
        self.assertEqual(req.indexer_topk.numpy().dtype, np.uint32)

    def test_off_unless_set(self):
        with patch.dict(os.environ):
            os.environ.pop(indexer_topk.MAP_HELD_ENV, None)
            self.assertFalse(indexer_topk.map_held_enabled())
            capturer = _indexer_capturer(self.tmp)
            self.addCleanup(capturer.destroy)
            self.assertFalse(capturer.host_cache.maps_held)
        # A cache that maps says so once, where a run's log shows it took effect.
        with self.assertLogs(indexer_topk.logger, "INFO") as logs:
            self.engine()
        self.assertEqual(
            sum("from a mapping of their file" in o for o in logs.output), 1
        )


class TestCreate(CustomTestCase):
    def test_refuses_gates_it_cannot_force(self):
        """Forcing starts only for gates whose weights it reproduces, and its
        layout keeps the captured TopK layers of the loaded model."""
        capturer = SimpleNamespace(
            topk_size=2, host_cache=SimpleNamespace(buffer=torch.zeros((8, 4, 2)))
        )
        expert_location = SimpleNamespace(num_logical_experts=16)

        def create(*gate_kwargs):
            model = torch.nn.ModuleList(
                TopK(top_k=2, layer_id=layer_id, **kwargs)
                for layer_id, kwargs in zip((1, 3), gate_kwargs)
            )
            return RoutedExpertsForcing.create(
                model=model, capturer=capturer, expert_location=expert_location
            )

        with published_topology():
            self.assertEqual(
                create({}, {}).layout,
                RouteLayout(moe_layer_ids=(1, 3), top_k=2, num_logical_experts=16),
            )
            bias = {"correction_bias": torch.zeros(16)}
            with self.assertRaisesRegex(ValueError, "softmax gates with a correction"):
                create({}, bias)
            # DeepSeek-V4.1's gate: sqrtsoftplus through log1p is the same weights.
            log1p = {**bias, "scoring_func": "sqrtsoftplus", "sqrtsoftplus_log1p": True}
            self.assertEqual(create(log1p, log1p).layout.moe_layer_ids, (1, 3))

    def test_holds_rows_in_the_forcing_dir(self):
        capturer = SimpleNamespace(
            topk_size=2, host_cache=SimpleNamespace(buffer=torch.zeros((8, 4, 2)))
        )
        with tempfile.TemporaryDirectory() as directory:
            with published_topology(routed_experts_forcing_dir=directory):
                forcing = RoutedExpertsForcing.create(
                    model=torch.nn.ModuleList([TopK(top_k=2, layer_id=1)]),
                    capturer=capturer,
                    expert_location=SimpleNamespace(num_logical_experts=16),
                )
            rows = np.zeros((1, 1, 2), dtype=np.uint8)
            self.assertIsInstance(forcing.store.keep(rows), FileRows)


class TestForcedRouting(CustomTestCase):
    def test_forced_weights_are_the_gates_own_for_its_choice(self):
        """For each gate config that gate_mirror_problem accepts, the forced
        weights equal the gate's own weights for the same expert set."""
        torch.manual_seed(0)
        logits = torch.randn(16, 64)
        hidden = torch.empty(16, 1)
        bias = torch.randn(64)
        gates = [
            # (scoring_func, renormalize, routed scaling on output, gate output)
            (
                "softmax",
                True,
                None,
                fused_topk_torch_native(
                    hidden_states=hidden, gating_output=logits, topk=8, renormalize=True
                ),
            ),
            # flashinfer_trtllm_routed's softmax over the chosen raw logits.
            (
                "softmax",
                True,
                None,
                fused_topk_softmax_torch_raw_logits(
                    hidden_states=hidden, gating_output=logits, topk=8, renormalize=True
                ),
            ),
            (
                "sigmoid",
                False,
                None,
                fused_topk_torch_native(
                    hidden_states=hidden,
                    gating_output=logits,
                    topk=8,
                    renormalize=False,
                    scoring_func="sigmoid",
                ),
            ),
            # A fused shared expert in the last column, which forcing leaves alone.
            (
                "sigmoid",
                True,
                2.5,
                _biased_topk(
                    hidden_states=hidden,
                    gating_output=logits,
                    correction_bias=bias,
                    topk=9,
                    renormalize=True,
                    num_fused_shared_experts=1,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=True,
                ),
            ),
            *(
                (
                    "sqrtsoftplus",
                    renormalize,
                    None,
                    _biased_topk(
                        hidden_states=hidden,
                        gating_output=logits,
                        correction_bias=bias,
                        topk=8,
                        renormalize=renormalize,
                        scoring_func="sqrtsoftplus",
                    ),
                )
                for renormalize in (True, False)
            ),
        ]
        for scoring_func, renormalize, scaling, (weights, ids) in gates:
            with self.subTest(scoring_func=scoring_func, renormalize=renormalize):
                got = _forced_routing_weights(
                    logits,
                    ids[:, :8],
                    scoring_func=scoring_func,
                    renormalize=renormalize,
                    routed_scaling_factor=scaling,
                    apply_routed_scaling_factor_on_output=scaling is not None,
                )
                torch.testing.assert_close(got, weights[:, :8])

    def test_apply_touches_only_masked_rows_whose_expert_set_changed(self):
        torch.manual_seed(1)
        logits = torch.randn(6, 32)
        weights, ids = fused_topk_torch_native(
            hidden_states=logits, gating_output=logits, topk=4, renormalize=True
        )
        ids = ids.int()
        # A fused shared-expert column after the routed ones.
        topk_ids = torch.cat([ids, torch.full((6, 1), 32, dtype=torch.int32)], dim=1)
        topk_weights = torch.cat([weights, torch.full((6, 1), 0.4)], dim=1)

        forced = ids.clone()
        forced[1] = torch.tensor([0, 1, 2, 3])  # changed and masked
        forced[2] = forced[2].flip(0)  # same set, other order: untouched
        forced[4] = torch.tensor([5, 6, 7, 8])  # changed but not masked
        mask = torch.tensor([True, True, True, False, False, True])
        new_ids, new_weights = apply_forced_routing(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            router_logits=logits,
            forced_ids=forced,
            mask=mask,
            scoring_func="softmax",
            renormalize=True,
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=False,
        )
        for row in (0, 2, 3, 4, 5):
            self.assertTrue(torch.equal(new_ids[row], topk_ids[row]))
            self.assertTrue(torch.equal(new_weights[row], topk_weights[row]))
        self.assertEqual(new_ids[1, :4].tolist(), [0, 1, 2, 3])
        probs = logits.softmax(-1)[1, :4]
        torch.testing.assert_close(new_weights[1, :4], probs / probs.sum())
        self.assertTrue(torch.equal(new_ids[:, 4], topk_ids[:, 4]))
        self.assertTrue(torch.equal(new_weights[:, 4], topk_weights[:, 4]))
        self.assertEqual(topk_ids[1, :4].tolist(), ids[1].tolist(), "inputs unchanged")

        with self.assertRaisesRegex(ValueError, "forcing rows"):
            apply_forced_routing(
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                router_logits=logits,
                forced_ids=forced,
                mask=mask[:5],
                scoring_func="softmax",
                renormalize=True,
                routed_scaling_factor=None,
                apply_routed_scaling_factor_on_output=False,
            )

    def test_fused_request_the_kernel_does_not_cover_warns_once(self):
        """A run that asked for the one-launch kernel must show in its log
        that a gate fell back, or its numbers would read as the kernel's."""
        torch.manual_seed(2)
        logits = torch.randn(4, 16)
        weights, ids = fused_topk_torch_native(
            hidden_states=logits, gating_output=logits, topk=4, renormalize=True
        )
        kwargs = dict(
            topk_ids=ids.int(),
            topk_weights=weights,
            router_logits=logits,
            forced_ids=ids.int().flip(0).contiguous(),
            mask=torch.ones(4, dtype=torch.bool),
            scoring_func="softmax",
            renormalize=True,
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=False,
        )
        _warn_fused_forced_routing_uncovered.cache_clear()
        eager = apply_forced_routing(**kwargs, fused=False)
        with self.assertLogs(apply_forced_routing.__module__, "WARNING") as logs:
            first = apply_forced_routing(**kwargs, fused=True)
            second = apply_forced_routing(**kwargs, fused=True)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("SGLANG_OPT_FUSED_FORCED_ROUTING", logs.output[0])
        self.assertIn("softmax on cpu", logs.output[0])
        for got in (first, second):
            self.assertTrue(torch.equal(got[0], eager[0]))
            self.assertTrue(torch.equal(got[1], eager[1]))

    def test_gate_mirror_problem_refuses_unmirrored_weights(self):
        def problem(**overrides):
            gate = dict(
                scoring_func="sigmoid",
                has_correction_bias=True,
                has_custom_routing=False,
                renormalize=True,
                apply_routed_scaling_factor_on_output=True,
                num_fused_shared_experts=1,
            )
            return gate_mirror_problem(**{**gate, **overrides})

        self.assertIsNone(problem())
        self.assertIsNone(
            problem(
                scoring_func="softmax",
                has_correction_bias=False,
                apply_routed_scaling_factor_on_output=False,
            )
        )
        self.assertIsNone(
            problem(
                renormalize=False,
                apply_routed_scaling_factor_on_output=False,
                num_fused_shared_experts=0,
            )
        )
        refused = (
            dict(has_custom_routing=True),
            dict(scoring_func="tanh"),
            dict(scoring_func="softmax", apply_routed_scaling_factor_on_output=False),
            dict(scoring_func="softmax", has_correction_bias=False),
            dict(
                scoring_func="softmax",
                has_correction_bias=False,
                apply_routed_scaling_factor_on_output=False,
                renormalize=False,
            ),
            dict(renormalize=False, num_fused_shared_experts=0),
            dict(renormalize=False, apply_routed_scaling_factor_on_output=False),
        )
        for overrides in refused:
            with self.subTest(**overrides):
                self.assertIsNotNone(problem(**overrides))


class TestGraphForcedIndexerRows(CustomTestCase):
    """A prefill graph's index layers: a capture forces none of their rows; a
    replay hands them the rows of the extend it loaded."""

    BUCKET = 12

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        capturer = _indexer_capturer(enter_scope(self, tempfile.TemporaryDirectory()))
        self.addCleanup(capturer.destroy)
        self.engine = engine = _IndexerEngine(capturer)
        set_global_routed_experts_forcing(engine.forcing)
        self.graph = GraphForcedRoutes(
            forcing=engine.forcing, max_tokens=self.BUCKET, device="cpu"
        )
        with self.graph.forward(self.BUCKET, capture=True):
            forced = get_forward().routed_experts_forced
            self.assertTrue(forced.graph_forces_index_layers)
            self.assertIsNone(forced.indexer_topk(0))
            self._gates(forced)

        # Rows [0, 9) of the session are held; the weights then change.
        self.req, _ = engine.request("s", list(range(10, 16)), force_len=0)
        engine.extend(self.req, 0, 6)
        self.req.output_ids.append(99)
        engine.decode(self.req, 3)
        engine.retract(self.req)
        engine.version = 1
        self.first = engine.selection(torch.arange(9), version=0)

    def _gates(self, forced):
        for layer in LAYOUT.moe_layer_ids:
            ids, weights, logits = self.engine.gate(torch.arange(self.BUCKET), layer)
            forced.force_routing(
                topk_ids=ids,
                topk_weights=weights,
                router_logits=logits,
                layer_id=layer,
                topk_config=GATE,
                packed=False,
            )

    def _batch(self, start, stop):
        return self.engine.forcing.build_batch(
            reqs=[self.req], prefix_lens=[start], extend_lens=[stop - start]
        )

    def _replay(self, batch, num_tokens, slots=range(INDEX_LAYERS)):
        """What the index layers at capture ``slots`` are handed."""
        self.graph.load(batch, num_tokens=num_tokens)
        with self.graph.forward(self.BUCKET, capture=False):
            forced = get_forward().routed_experts_forced
            return forced, [forced.indexer_topk(slot) for slot in slots]

    def test_replay_hands_the_index_layers_its_extends_rows(self):
        forced, held = self._replay(self._batch(0, 10), 10)
        for slot, (rows, topk) in enumerate(held):
            self.assertEqual(rows.tolist(), list(range(9)))
            self.assertTrue(torch.equal(topk, self.first[:, slot]))
        # As the eager forward's: the rows an eager break's index layer selects for.
        rows, per_request = forced.unforced_rows([10])
        self.assertEqual((rows.tolist(), per_request), ([9], [1]))

        # Positions [4, 12): the next replay holds its own extend's rows.
        _, held = self._replay(self._batch(4, 12), 8)
        for slot, (rows, topk) in enumerate(held):
            self.assertEqual(rows.tolist(), list(range(5)))
            self.assertTrue(torch.equal(topk, self.first[4:, slot]))

        # An extend that forces nothing, then one that forces no indexer rows.
        _, held = self._replay(None, 5)
        self.assertEqual(held, [None] * INDEX_LAYERS)
        routes_only = msgspec.structs.replace(
            self._batch(0, 10), forced_rows=None, indexer=None
        )
        _, held = self._replay(routes_only, 10)
        self.assertEqual(held, [None] * INDEX_LAYERS)

    def test_replay_requires_every_index_layer(self):
        """A replay whose forward left an index layer to select freely for the
        forced rows raises, as the eager forward does."""
        with self.assertRaisesRegex(RuntimeError, r"index layers at capture slots \[1"):
            self._replay(self._batch(0, 10), 10, slots=[0])

    def test_graph_without_indexer_rows_adds_no_index_layer_forcing(self):
        engine = _Engine()
        graph = GraphForcedRoutes(forcing=engine.forcing, max_tokens=4, device="cpu")
        with contextlib.suppress(RuntimeError), graph.forward(4, capture=True):
            self.assertFalse(
                get_forward().routed_experts_forced.graph_forces_index_layers
            )


if __name__ == "__main__":
    unittest.main()
