"""SGLANG_DIAG_DSV4_INDEXER_RANK0_SELECTION: every attention-TP rank attends
rank 0's index top-k."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

RANKS, ROWS, TOPK = 3, 5, 4
SWITCH = envs.SGLANG_DIAG_DSV4_INDEXER_RANK0_SELECTION


class Bus:
    """The all-reduces of a group whose ranks run one after another: the i-th
    call of every rank is one collective, summed into every rank's tensor when
    the last rank makes it."""

    def __init__(self, ranks=RANKS):
        self.calls = [[] for _ in range(ranks)]

    def reduce(self, rank, tensor):
        self.calls[rank].append(tensor)
        index = len(self.calls[rank]) - 1
        peers = [calls[index] for calls in self.calls if len(calls) > index]
        if len(peers) == len(self.calls):
            assert len({peer.shape for peer in peers}) == 1
            total = torch.stack(peers).sum(0).to(tensor.dtype)
            for peer in peers:
                peer.copy_(total)


class FakePyNccl:
    """PyNcclCommunicator as the helper meets it: off until change_state turns
    it on, and all_reduce returns without reducing while it is off."""

    available = True

    def __init__(self, bus, rank):
        self.bus, self.rank, self.disabled = bus, rank, True

    def all_reduce(self, tensor):
        if self.disabled:
            return
        self.bus.reduce(self.rank, tensor)

    @contextmanager
    def change_state(self, enable=None):
        old, self.disabled = self.disabled, not enable
        try:
            yield
        finally:
            self.disabled = old


def parallel_of(bus, rank, *, tp=RANKS, cp=1, dp=1, comm=None):
    comm = FakePyNccl(bus, rank) if comm is None else comm
    return SimpleNamespace(
        attn_tp_group=SimpleNamespace(require_pynccl_comm=lambda operation: comm),
        attn_tp_rank=rank,
        attn_tp_size=tp,
        attn_cp_size=cp,
        attn_dp_size=dp,
        comm=comm,
    )


def as_rank(parallel):
    return patch.object(deepseek_v4_backend, "get_parallel", return_value=parallel)


def own_selection(rank, rows=ROWS, shift=0):
    """What a rank selects for itself: no two ranks' rows alike, -1 padded."""
    out = torch.arange(rows * TOPK, dtype=torch.int32).reshape(rows, TOPK)
    out += 1000 * rank + shift
    out[:, -1] = -1
    return out


class TestAttendRank0Selection(CustomTestCase):
    def attend(self, selections_of_rank, bus=None):
        bus = Bus(len(selections_of_rank)) if bus is None else bus
        parallels = [parallel_of(bus, rank) for rank in range(len(bus.calls))]
        for parallel, selections in zip(parallels, selections_of_rank):
            with as_rank(parallel):
                DeepseekV4AttnBackend._attend_rank0_selection(*selections)
        return bus, parallels

    def test_every_rank_ends_with_rank_0s(self):
        raw = [own_selection(rank) for rank in range(RANKS)]
        pages = [own_selection(rank, shift=7) for rank in range(RANKS)]
        bus, parallels = self.attend(list(zip(raw, pages)))
        for rank in range(RANKS):
            self.assertTrue(torch.equal(raw[rank], own_selection(0)))
            self.assertTrue(torch.equal(pages[rank], own_selection(0, shift=7)))
            self.assertEqual(len(bus.calls[rank]), 2)
            self.assertTrue(parallels[rank].comm.disabled)

    def test_a_missing_or_empty_selection_is_no_collective(self):
        raw = [own_selection(rank) for rank in range(RANKS)]
        empty = [own_selection(rank, rows=0) for rank in range(RANKS)]
        bus, _ = self.attend([(e, None, r) for e, r in zip(empty, raw)])
        self.assertEqual([len(calls) for calls in bus.calls], [1] * RANKS)
        for rank in range(RANKS):
            self.assertTrue(torch.equal(raw[rank], own_selection(0)))

    def test_all_reduce_while_off_reduces_nothing(self):
        # What the helper would get from a bare all_reduce outside graph capture.
        bus = Bus()
        raw = [own_selection(rank) for rank in range(RANKS)]
        for rank in range(RANKS):
            FakePyNccl(bus, rank).all_reduce(raw[rank])
        self.assertEqual(bus.calls, [[]] * RANKS)
        for rank in range(1, RANKS):
            self.assertFalse(torch.equal(raw[rank], raw[0]))

    def test_fails_when_the_communicator_stays_off(self):
        @contextmanager
        def stays_off(self, enable=None):
            yield

        raw = [own_selection(rank) for rank in range(RANKS)]
        with patch.object(FakePyNccl, "change_state", stays_off):
            for rank in range(RANKS):
                with (
                    as_rank(parallel_of(Bus(), rank)),
                    self.assertRaises(AssertionError),
                ):
                    DeepseekV4AttnBackend._attend_rank0_selection(raw[rank])
        for rank in range(RANKS):
            self.assertTrue(torch.equal(raw[rank], own_selection(rank)))

    def test_rejects_what_cannot_be_reduced_in_place(self):
        for name, selection in (
            ("strided", own_selection(1)[:, ::2]),
            ("int64", own_selection(1).long()),
        ):
            with self.subTest(name), as_rank(parallel_of(Bus(), 1)):
                before = selection.clone()
                with self.assertRaisesRegex(RuntimeError, "contiguous int32"):
                    DeepseekV4AttnBackend._attend_rank0_selection(selection)
                self.assertTrue(torch.equal(selection, before))

    def test_needs_a_pynccl_communicator(self):
        def no_pynccl(operation):
            raise RuntimeError(
                f"{operation} requires an available PyNccl communicator."
            )

        parallel = parallel_of(Bus(), 1)
        parallel.attn_tp_group.require_pynccl_comm = no_pynccl
        with as_rank(parallel), self.assertRaisesRegex(RuntimeError, SWITCH.name):
            DeepseekV4AttnBackend._attend_rank0_selection(own_selection(1))

    def test_rejects_torch_compile(self):
        selection = own_selection(1)
        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(
                deepseek_v4_backend, "get_parallel", side_effect=AssertionError
            ),
            self.assertRaisesRegex(RuntimeError, "torch.compile"),
        ):
            DeepseekV4AttnBackend._attend_rank0_selection(selection)
        self.assertTrue(torch.equal(selection, own_selection(1)))


class TestResolveRank0Selection(CustomTestCase):
    def resolve(self, *, draft=False, dp_flag=False, **widths):
        runner = SimpleNamespace(is_draft_worker=draft)
        with (
            as_rank(parallel_of(Bus(), 0, **widths)),
            patch.object(
                deepseek_v4_backend, "is_dp_attention_enabled", return_value=dp_flag
            ),
        ):
            return DeepseekV4AttnBackend._resolve_rank0_selection(runner)

    def test_off_by_default_and_reads_nothing_else(self):
        self.assertFalse(SWITCH.get())
        self.assertIs(DeepseekV4AttnBackend._rank0_selection, False)
        with patch.object(
            deepseek_v4_backend, "get_parallel", side_effect=AssertionError
        ):
            self.assertIs(DeepseekV4AttnBackend._resolve_rank0_selection(None), False)

    def test_on_under_attention_tp_and_says_so_once(self):
        with SWITCH.override(True):
            with self.assertLogs(deepseek_v4_backend.logger, "INFO") as logs:
                self.assertIs(self.resolve(), True)
            self.assertEqual(len(logs.output), 1)
            self.assertIn(SWITCH.name, logs.output[0])
            # One rank has no other rank's selection to part from.
            self.assertIs(self.resolve(tp=1), False)

    def test_refuses_what_it_was_not_run_under(self):
        def no_pynccl(operation):
            raise RuntimeError(
                f"{operation} requires an available PyNccl communicator."
            )

        with SWITCH.override(True):
            for why, kwargs in (
                ("context parallelism", {"cp": 2}),
                ("DP attention", {"dp": 2}),
                ("DP attention", {"dp_flag": True}),
                ("a draft runner", {"draft": True}),
            ):
                with self.subTest(why=why, **kwargs):
                    with self.assertRaisesRegex(RuntimeError, why):
                        self.resolve(**kwargs)
            parallel = parallel_of(Bus(), 0)
            parallel.attn_tp_group.require_pynccl_comm = no_pynccl
            with as_rank(parallel), self.assertRaisesRegex(RuntimeError, "PyNccl"):
                DeepseekV4AttnBackend._resolve_rank0_selection(
                    SimpleNamespace(is_draft_worker=False)
                )


class RankSelects:
    """In place of the indexer backends: writes the rank's own selection."""

    def __init__(self, rank):
        self.rank = rank

    def write(self, inputs, *unused):
        raw = getattr(inputs, "out_raw_indices", None)
        for shift, out in ((0, raw), (7, inputs.out_page_indices)):
            if out is not None:
                out[:ROWS] = own_selection(self.rank, shift=shift)

    topk_decode = topk_prefill = publish_prefill = write
    consume_prefill_captured = publish_prefill_graph = write


class TestRank0SelectionCallSites(CustomTestCase):
    """Each place a layer's selection is ready: with the switch every rank ends
    with rank 0's before the capture, without it no rank touches the group."""

    def rank(self, bus, rank, switch):
        backend = object.__new__(DeepseekV4AttnBackend)
        if switch:
            backend._rank0_selection = True
        selects = RankSelects(rank)
        backend.full_topk_indexer = backend.prefill_candidates = selects
        backend.decode_candidates = selects
        backend.mega_attn = True
        backend._indexer_capturer_slots = {}
        backend.token_to_kv_pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 64
        )
        # One row more than the forward has: not the forward's to hand around.
        raw = torch.full((ROWS + 1, TOPK), -2 - rank, dtype=torch.int32)
        pages = raw.clone()
        backend.forward_metadata = SimpleNamespace(
            core_metadata=SimpleNamespace(
                page_table=torch.zeros((ROWS, 1), dtype=torch.int32),
                sparse_raw_indices=lambda ratio: raw,
                sparse_page_indices=lambda ratio: pages,
            ),
            late_layer_tail=None,
            low_ratio_k_slots={1: torch.arange(ROWS)},
            low_ratio_index_plans={},
            low_ratio_req_indices=torch.zeros(ROWS, dtype=torch.int32),
            candidate_metadata=None,
            c1_indexer_metadata=object(),
        )
        captured = []
        backend._capture_low_ratio_prefill_topk = lambda layer_id, rows: (
            captured.append(rows.clone())
        )
        backend._capture_low_ratio_decode_topk = lambda layer_id, inputs: (
            captured.append(inputs.out_page_indices[:ROWS].clone())
        )
        # The forced rows of a break, here the rank's own rows again.
        backend._graph_forced_index_topk = lambda layer: (None, None)
        backend._force_prefill_graph_topk = selects.write
        parallel = parallel_of(bus, rank)
        if not switch:
            parallel.attn_tp_group = None
        return SimpleNamespace(
            backend=backend, raw=raw, pages=pages, captured=captured, parallel=parallel
        )

    def run_site(self, site, switch):
        bus = Bus()
        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            freqs_cis=torch.empty(0),
            indexer=SimpleNamespace(
                is_candidate_source=False, uses_candidates=False, n_heads=32
            ),
        )
        x, pos = torch.empty(ROWS, 1), torch.arange(ROWS)
        ranks = [self.rank(bus, rank, switch) for rank in range(RANKS)]
        for each in ranks:
            backend = each.backend
            batch = SimpleNamespace(
                forward_mode=(
                    ForwardMode.DECODE if site == "decode" else ForwardMode.EXTEND
                ),
                global_num_token_non_padded_cpu=None,
                extend_num_tokens=ROWS,
                extend_seq_lens_cpu=[ROWS],
                extend_seq_lens=torch.tensor([ROWS]),
                seq_lens_cpu=[ROWS],
                req_pool_indices=torch.tensor([0]),
            )
            req = backend.forward_metadata.low_ratio_req_indices
            with as_rank(each.parallel):
                if site in ("decode", "eager_prefill"):
                    backend._low_ratio_index_topk(layer, x, x, req, pos, batch)
                elif site == "captured_consumer":
                    backend._low_ratio_index_topk_captured(layer, x, x)
                elif site == "full_topk_break":
                    backend._prefill_graph_full_topk_break(
                        layer, x, x, pos, batch, None
                    )
                else:
                    backend._force_captured_index_topk_break(layer, x, x, pos, batch)
        return bus, ranks

    SITES = (
        "decode",
        "eager_prefill",
        "captured_consumer",
        "full_topk_break",
        "forced_break",
    )

    def test_every_rank_attends_rank_0s_before_the_capture(self):
        for site in self.SITES:
            with self.subTest(site=site):
                bus, ranks = self.run_site(site, True)
                buffers = 1 if site == "decode" else 2
                for rank, each in enumerate(ranks):
                    self.assertEqual(len(bus.calls[rank]), buffers)
                    if site != "decode":
                        self.assertTrue(torch.equal(each.raw[:ROWS], own_selection(0)))
                    self.assertTrue(
                        torch.equal(each.pages[:ROWS], own_selection(0, shift=7))
                    )
                    # A prefill hands around the forward's rows alone.
                    if site != "decode":
                        self.assertTrue(torch.all(each.raw[ROWS:] == -2 - rank))
                        self.assertTrue(torch.all(each.pages[ROWS:] == -2 - rank))
                    self.assertTrue(each.parallel.comm.disabled)
                # The last rank's collective is whole when its capture runs.
                (captured,) = ranks[-1].captured
                shift = 7 if site == "decode" else 0
                self.assertTrue(torch.equal(captured, own_selection(0, shift=shift)))

    def test_without_the_switch_every_rank_keeps_its_own(self):
        for site in self.SITES:
            with self.subTest(site=site):
                bus, ranks = self.run_site(site, False)
                self.assertEqual(bus.calls, [[]] * RANKS)
                for rank, each in enumerate(ranks):
                    self.assertTrue(
                        torch.equal(each.pages[:ROWS], own_selection(rank, shift=7))
                    )
                    (captured,) = each.captured
                    shift = 7 if site == "decode" else 0
                    self.assertTrue(
                        torch.equal(captured, own_selection(rank, shift=shift))
                    )


if __name__ == "__main__":
    unittest.main()
