"""Routed-experts forcing replaces the V4.1 prefill indexer's selection of the
forced rows before the attention and the capture read it."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
    force_prefill_selection,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_forward, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

UNFORCED = 9


def _inputs(*, ratio=1, pages=True, req_rows=True, second=(5, 3)):
    """Two requests extend their last positions: 4 of 6 tokens, and by default 3
    of 5 tokens."""
    seq_lens, rows_per_request = [6, second[0]], [4, second[1]]
    columns = sum(n // ratio for n in seq_lens)
    positions = [
        p for n, rows in zip(seq_lens, rows_per_request) for p in range(n - rows, n)
    ]
    return PrefillInputs(
        indexer=None,
        layer_id=3,
        compress_ratio=ratio,
        freqs_cis=None,
        x=torch.zeros((len(positions), 1)),
        q_lora=torch.zeros((len(positions), 1)),
        positions=torch.tensor(positions),
        req_rows=(torch.tensor([0] * 4 + [1] * second[1]) if req_rows else None),
        req_pool_indices=torch.tensor([0, 1]),
        k_slots=100 + 3 * torch.arange(columns),
        index_plans={},
        kv_page_table=torch.arange(len(positions))[:, None],
        seq_lens_cpu=seq_lens,
        rows_per_request=rows_per_request,
        rows_per_request_device=torch.tensor(rows_per_request, dtype=torch.int32),
        out_raw_indices=torch.full((len(positions), 4), UNFORCED, dtype=torch.int32),
        out_page_indices=(
            torch.full((len(positions), 4), UNFORCED, dtype=torch.int32)
            if pages
            else None
        ),
    )


class TestForcePrefillSelection(CustomTestCase):
    def test_forced_rows_take_the_selection_and_its_pool_slots(self):
        inputs = _inputs()
        # Row 1 is request 0 at position 3; row 4 is request 1 at position 2, which
        # sees three positions: 5 is dropped.
        rows = torch.tensor([1, 4])
        selection = torch.tensor([[0, 2, 3, -1], [1, 5, -1, -1]], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        raw, slots = inputs.out_raw_indices, inputs.out_page_indices
        self.assertEqual(raw[1].tolist(), [0, 2, 3, -1])
        self.assertEqual(raw[4].tolist(), [1, -1, -1, -1])
        # Request 1's columns follow request 0's six.
        self.assertEqual(slots[1].tolist(), [100, 106, 109, -1])
        self.assertEqual(slots[4].tolist(), [100 + 3 * 7, -1, -1, -1])
        unforced = [0, 2, 3, 5, 6]
        self.assertTrue((raw[unforced] == UNFORCED).all())
        self.assertTrue((slots[unforced] == UNFORCED).all())

    def test_compressed_positions_and_no_pool_slots(self):
        """At ratio 2 a row sees ``(position + 1) // 2`` positions; sparse prefill
        reads only the positions."""
        inputs = _inputs(ratio=2, pages=False)
        rows = torch.tensor([0, 3])  # positions 2 and 5 of request 0
        selection = torch.tensor([[0, 1, -1, -1], [2, 0, 1, -1]], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        self.assertEqual(inputs.out_raw_indices[0].tolist(), [0, -1, -1, -1])
        self.assertEqual(inputs.out_raw_indices[3].tolist(), [2, 0, 1, -1])

    def test_padded_picks_of_a_request_without_columns_read_no_slot(self):
        """At ratio 2 a one-token request sees no position, and its columns start
        past the batch's last one."""
        inputs = _inputs(ratio=2, second=(1, 1))
        rows = torch.tensor([3, 4])  # request 0 at position 5, request 1 at position 0
        selection = torch.tensor([[2, 0, -1, -1], [-1] * 4], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        self.assertEqual(inputs.out_page_indices[3].tolist(), [106, 100, -1, -1])
        self.assertEqual(inputs.out_page_indices[4].tolist(), [-1] * 4)
        self.assertEqual(inputs.out_raw_indices[4].tolist(), [-1] * 4)

    def _backend(self, unforced_rows):
        """A backend whose layer 3 is at capture slot 1 and whose top-k picks a
        row's own position, and a forward that forces row 2."""
        backend = object.__new__(DeepseekV4AttnBackend)
        backend._indexer_capturer_slots = {3: 1}
        backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
        selected, asked = [], []

        def topk_prefill(inputs):
            selected.append(inputs)
            inputs.out_raw_indices[:, 0] = inputs.positions
            inputs.out_page_indices[:, 0] = 100 + inputs.positions

        def indexer_topk(slot):
            asked.append(slot)
            return torch.tensor([2]), torch.tensor([[1, 0, -1, -1]], dtype=torch.int32)

        backend.full_topk_indexer = SimpleNamespace(topk_prefill=topk_prefill)
        forced = SimpleNamespace(
            indexer_topk=indexer_topk, unforced_rows=lambda rows: unforced_rows
        )
        return backend, forced, selected, asked

    @staticmethod
    def _layer(layer_id):
        indexer = SimpleNamespace(is_candidate_source=False, uses_candidates=False)
        return SimpleNamespace(layer_id=layer_id, indexer=indexer)

    def test_backend_forces_the_layer_at_its_capture_slot(self):
        backend, forced, selected, asked = self._backend(
            (torch.tensor([0, 1, 3, 4, 5, 6]), [3, 3])
        )
        force = backend._force_low_ratio_prefill_topk
        inputs = _inputs()
        self.assertFalse(force(self._layer(3), inputs))  # no forced forward
        self.assertTrue((inputs.out_raw_indices == UNFORCED).all())
        with get_forward().scoped(routed_experts_forced=forced):
            self.assertFalse(force(self._layer(7), inputs))  # not an index source
            self.assertEqual(asked, [])
            self.assertTrue(force(self._layer(3), inputs))
            self.assertEqual(asked, [1])
            self.assertEqual(inputs.out_raw_indices[2].tolist(), [1, 0, -1, -1])
            # Rows that are not the extend's, in order, cannot take forced rows.
            with self.assertRaisesRegex(RuntimeError, "every row of the extend"):
                force(self._layer(3), _inputs(req_rows=False))
            backend.forward_metadata.late_layer_tail = object()
            with self.assertRaisesRegex(RuntimeError, "every row of the extend"):
                force(self._layer(3), inputs)

    def test_layer_selects_only_for_the_unforced_rows(self):
        backend, forced, selected, _ = self._backend(
            (torch.tensor([0, 1, 3, 4, 5, 6]), [3, 3])
        )
        inputs = _inputs()
        with get_forward().scoped(routed_experts_forced=forced):
            backend._force_low_ratio_prefill_topk(self._layer(3), inputs)
        (unforced,) = selected
        self.assertEqual(unforced.positions.tolist(), [2, 3, 5, 2, 3, 4])
        self.assertEqual(unforced.req_rows.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(unforced.kv_page_table.flatten().tolist(), [0, 1, 3, 4, 5, 6])
        self.assertEqual(unforced.x.shape[0], 6)
        self.assertEqual(unforced.q_lora.shape[0], 6)
        self.assertEqual(unforced.rows_per_request, [3, 3])
        self.assertEqual(unforced.rows_per_request_device.tolist(), [3, 3])
        self.assertIsNone(unforced.index_plans)
        raw, slots = inputs.out_raw_indices, inputs.out_page_indices
        self.assertEqual(raw[:, 0].tolist(), [2, 3, 1, 5, 2, 3, 4])
        self.assertEqual(slots[:, 0].tolist(), [102, 103, 103, 105, 102, 103, 104])
        self.assertEqual(raw[2].tolist(), [1, 0, -1, -1])
        self.assertTrue((raw[[0, 1, 3, 4, 5, 6], 1:] == -1).all())

    def test_layer_selects_for_no_row_when_all_are_forced(self):
        backend, forced, selected, _ = self._backend(
            (torch.empty(0, dtype=torch.int64), [0, 0])
        )
        inputs = _inputs()
        with get_forward().scoped(routed_experts_forced=forced):
            backend._force_low_ratio_prefill_topk(self._layer(3), inputs)
        self.assertEqual(selected, [])
        self.assertEqual(inputs.out_raw_indices[2].tolist(), [1, 0, -1, -1])
        self.assertTrue((inputs.out_raw_indices[[0, 1, 3, 4, 5, 6]] == -1).all())
        self.assertTrue((inputs.out_page_indices[[0, 1, 3, 4, 5, 6]] == -1).all())


class TestPrefillGraphIndexerForcing(CustomTestCase):
    """The prefill graph's index layers select for every row; its eager breaks
    then give the forced rows the top-k a replay holds for them."""

    def _backend(self, held=True):
        """A backend whose layer 3 is at capture slot 1 and whose full top-k and
        candidate source pick a row's own position and position 0, and a replay
        that forces rows 2 and 5 with a narrower top-k."""
        backend = object.__new__(DeepseekV4AttnBackend)
        backend._indexer_capturer_slots = {3: 1}
        backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
        self.inputs = _inputs()
        self.captured, self.asked, self.selected = [], [], []

        def select(inputs, *table):
            self.selected.append(table)
            inputs.out_raw_indices[:] = -1
            inputs.out_page_indices[:] = -1
            inputs.out_raw_indices[:, 0] = inputs.positions
            inputs.out_page_indices[:, 0] = 100 + inputs.positions
            inputs.out_raw_indices[:, 3] = 0
            inputs.out_page_indices[:, 3] = 100

        def indexer_topk(slot):
            self.asked.append(slot)
            selection = torch.tensor([[1, 0, -1], [0, 4, 2]], dtype=torch.int32)
            return (torch.tensor([2, 5]), selection) if held else None

        backend.full_topk_indexer = SimpleNamespace(topk_prefill=select)
        backend.prefill_candidates = SimpleNamespace(publish_prefill_graph=select)
        backend._prefill_graph_break_indexer_inputs = lambda *args: (self.inputs, 7)
        backend._capture_low_ratio_prefill_topk = lambda layer_id, raw: (
            self.captured.append((layer_id, raw.clone()))
        )
        return backend, SimpleNamespace(indexer_topk=indexer_topk)

    @staticmethod
    def _layer(layer_id, *, source=False):
        indexer = SimpleNamespace(is_candidate_source=source, uses_candidates=False)
        return SimpleNamespace(layer_id=layer_id, indexer=indexer)

    def _assert_forced(self):
        raw, slots = self.inputs.out_raw_indices, self.inputs.out_page_indices
        # Row 2 is request 0 at position 4; row 5 is request 1 at position 3, which
        # sees four positions: 4 is dropped. Request 1's columns follow the six.
        # Nothing the layer selected for them is left past the held top-k.
        self.assertEqual(raw[2].tolist(), [1, 0, -1, -1])
        self.assertEqual(slots[2].tolist(), [103, 100, -1, -1])
        self.assertEqual(raw[5].tolist(), [0, -1, 2, -1])
        self.assertEqual(slots[5].tolist(), [118, -1, 124, -1])
        # The other rows keep what the layer selected for them.
        self.assertEqual(raw[[0, 1, 3, 4, 6], 0].tolist(), [2, 3, 5, 2, 4])
        self.assertEqual(slots[[0, 1, 3, 4, 6], 0].tolist(), [102, 103, 105, 102, 104])
        self.assertEqual(raw[[0, 1, 3, 4, 6], 1:].tolist(), [[-1, -1, 0]] * 5)
        self.assertEqual(slots[[0, 1, 3, 4, 6], 1:].tolist(), [[-1, -1, 100]] * 5)
        # The capture holds the forced rows, as the eager forward's does.
        (layer_id, captured), *more = self.captured
        self.assertEqual((layer_id, more), (3, []))
        self.assertTrue(torch.equal(captured, raw))

    def test_full_top_k_break_forces_after_the_layer_selects(self):
        for source in (False, True):
            with self.subTest(source=source):
                backend, forced = self._backend()
                x = torch.zeros((8, 1))
                with get_forward().scoped(routed_experts_forced=forced):
                    backend._prefill_graph_full_topk_break(
                        self._layer(3, source=source), x, x, None, None, "table"
                    )
                # The candidate source publishes its table for every row.
                self.assertEqual(self.selected, [(8, "table")] if source else [()])
                self.assertEqual(self.asked, [1])
                self._assert_forced()

    def test_full_top_k_break_of_an_unforced_replay_selects_freely(self):
        for scope in ("no forcing", "nothing held", "not an index source"):
            with self.subTest(scope):
                backend, forced = self._backend(held=scope != "nothing held")
                layer = self._layer(7 if scope == "not an index source" else 3)
                x = torch.zeros((8, 1))
                with get_forward().scoped(
                    routed_experts_forced=None if scope == "no forcing" else forced
                ):
                    backend._prefill_graph_full_topk_break(
                        layer, x, x, None, None, None
                    )
                raw = self.inputs.out_raw_indices
                self.assertEqual(raw[:, 0].tolist(), [2, 3, 4, 5, 2, 3, 4])
                self.assertEqual(raw[:, 1:].tolist(), [[-1, -1, 0]] * 7)
                self.assertEqual(len(self.captured), 1)

    def test_break_after_a_captured_consumer_forces_and_captures_again(self):
        backend, forced = self._backend()
        # The graph's captured consumer selected, for every row, and captured.
        backend.full_topk_indexer.topk_prefill(self.inputs)
        with get_forward().scoped(routed_experts_forced=forced):
            backend._force_captured_index_topk_break(
                self._layer(3), None, None, None, None
            )
        self.assertEqual(self.asked, [1])
        self._assert_forced()

    def test_break_after_a_captured_consumer_leaves_an_unforced_replay(self):
        backend, forced = self._backend(held=False)
        backend._prefill_graph_break_indexer_inputs = None  # not asked for
        for scoped in (None, forced):
            with get_forward().scoped(routed_experts_forced=scoped):
                backend._force_captured_index_topk_break(
                    self._layer(3), None, None, None, None
                )
        self.assertEqual(self.captured, [])
        self.assertTrue((self.inputs.out_raw_indices == UNFORCED).all())

    def test_breaks_refuse_the_late_layer_tail(self):
        backend, forced = self._backend()
        backend.forward_metadata.late_layer_tail = object()
        with get_forward().scoped(routed_experts_forced=forced):
            with self.assertRaisesRegex(RuntimeError, "every row of the extend"):
                backend._force_captured_index_topk_break(
                    self._layer(3), None, None, None, None
                )


class TestBoundedReplayGate(CustomTestCase):
    """Decoder SWA bounded replay runs the late layers over an extend's tail,
    which cannot take the forced rows of every position."""

    def _resolve(self, bounded, **fields):
        args = ServerArgs(
            model_path="local-deepseek-v41",
            attention_backend="dsv4",
            enable_decoder_swa_bounded_replay=bounded,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE)
            ),
            **fields,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
        with patch(
            "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
            return_value=False,
        ):
            deepseek_v4_hook.validate_deepseek_v41_features(args)
        return resolving_view(args).enable_decoder_swa_bounded_replay

    @override_platform(is_cuda=True, is_hip=False)
    def test_forced_indexer_rows_turn_bounded_replay_off(self):
        forced = dict(
            enable_routed_experts_forcing=True, enable_return_indexer_topk=True
        )
        self.assertIs(self._resolve(None, **forced), False)
        self.assertIs(self._resolve(False, **forced), False)
        with self.assertRaisesRegex(ValueError, "forcing of a captured indexer"):
            self._resolve(True, **forced)
        # Either alone forces no indexer rows.
        self.assertIs(self._resolve(None, enable_routed_experts_forcing=True), True)
        # A returned top-k still turns the replay off: its capturer writes a layer's
        # rows from row 0 on, where the late layers' tail rows do not belong.
        self.assertIs(self._resolve(None, enable_return_indexer_topk=True), False)
        with self.assertRaisesRegex(ValueError, "with returning the indexer top-k"):
            self._resolve(True, enable_return_indexer_topk=True)

    @override_platform(is_cuda=False, is_hip=True)
    def test_other_platforms_force_no_indexer_rows(self):
        forced = dict(
            enable_routed_experts_forcing=True, enable_return_indexer_topk=True
        )
        # No forced indexer rows here: the returned top-k is what the replay rejects.
        self.assertIs(self._resolve(None, **forced), False)
        with self.assertRaisesRegex(ValueError, "with returning the indexer top-k"):
            self._resolve(True, **forced)
        self.assertIs(self._resolve(None, enable_routed_experts_forcing=True), True)
        self.assertIs(self._resolve(True, enable_routed_experts_forcing=True), True)

    @override_platform(is_cuda=True, is_hip=False)
    def test_returned_routes_turn_bounded_replay_off(self):
        # What the engine of an RL rollout returns, without and with forcing.
        for fields in (
            dict(enable_return_routed_experts=True),
            dict(enable_return_routed_experts=True, enable_routed_experts_forcing=True),
        ):
            with self.subTest(**fields):
                self.assertIs(self._resolve(None, **fields), False)
                self.assertIs(self._resolve(False, **fields), False)
                with self.assertRaisesRegex(
                    ValueError, "with returning routed experts"
                ):
                    self._resolve(True, **fields)


if __name__ == "__main__":
    unittest.main()
