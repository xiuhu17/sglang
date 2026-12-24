"""A request that brings no media may not carry multimodal pad ids.

The shared embedder gives a batch's media rows to every position that holds one of
their pad ids, whichever request the position is in. A request without media that
spells an image's pad ids therefore takes rows of another request's image, or
overruns the rows. CPU-only: no engine, GPU or weights.
"""

import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.incremental_detokenize import build_detokenize_header
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VOCAB = 64
HIDDEN = 4
SEQ_LEN = 16
IMAGE_TOKEN_ID = 41
# (start, end) is inclusive, as processors emit it.
SPAN = (3, 10)
IMAGE_ROWS = SPAN[1] - SPAN[0] + 1


class _FakeVLM:
    def get_image_feature(self, items):
        # Row j of an image is the constant 100 + j, so a misplaced row shows.
        row = (100.0 + torch.arange(IMAGE_ROWS)).unsqueeze(1)
        return torch.cat([row.expand(IMAGE_ROWS, HIDDEN).clone() for _ in items])


def _image_item():
    item = MultimodalDataItem(
        modality=Modality.IMAGE, feature=torch.zeros(1), offsets=[SPAN]
    )
    item.set_hash(1234)
    return item


def _embed_text_then_image(stray_pad_ids):
    """Embed a text request whose first tokens are an image's pad ids, batched
    ahead of the request that holds the image. Returns each request's first column.
    """
    item = _image_item()
    text_ids = torch.arange(1, SEQ_LEN + 1)
    text_ids[:stray_pad_ids] = torch.tensor(item.padding_sequence(stray_pad_ids))
    image_ids = torch.arange(1, SEQ_LEN + 1)
    image_ids[SPAN[0] : SPAN[1] + 1] = torch.tensor(item.padding_sequence(IMAGE_ROWS))
    embeds, _ = mm_utils.embed_mm_inputs(
        # As a model calls it: the ids of the whole batch, the inputs and
        # lengths of the requests with media only.
        mm_inputs_list=[MultimodalInputs(mm_items=[item], im_token_id=IMAGE_TOKEN_ID)],
        extend_prefix_lens=[0],
        extend_seq_lens=[SEQ_LEN],
        input_ids=torch.cat([text_ids, image_ids]),
        input_embedding=nn.Embedding(VOCAB, HIDDEN),
        multimodal_model=_FakeVLM(),
    )
    return embeds[:SEQ_LEN, 0], embeds[SEQ_LEN:, 0]


class TestStrayPadIdsInTheEmbedder(CustomTestCase):
    """What the embedder does with such a batch, hence why admission refuses it."""

    def setUp(self):
        # The embedding path reads the config namespaces and the attention-TP rank.
        self._server_args = get_context().override_server_args(tp_size=1)
        self._server_args.install()
        self._parallel = get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, tp_size=1
        )
        self._parallel.__enter__()
        mm_schedule.init_mm_embedding_cache(1 << 30)

    def tearDown(self):
        self._parallel.__exit__(None, None, None)
        self._server_args.restore()

    def test_without_stray_pad_ids_the_image_keeps_its_rows(self):
        _, image = _embed_text_then_image(0)
        self.assertEqual(
            image[SPAN[0] : SPAN[1] + 1].tolist(),
            [100.0 + row for row in range(IMAGE_ROWS)],
        )

    def test_one_stray_pad_id_takes_a_row_of_the_other_requests_image(self):
        text, image = _embed_text_then_image(1)
        # The text token got the image's first row; every image row moved up one
        # and the last image position kept a text embedding. Nothing raised.
        self.assertEqual(text[0].item(), 100.0)
        self.assertEqual(
            image[SPAN[0] : SPAN[1]].tolist(),
            [100.0 + row for row in range(1, IMAGE_ROWS)],
        )
        self.assertLess(image[SPAN[1]].item(), 100.0)

    def test_more_stray_pad_ids_overrun_the_rows(self):
        with self.assertRaises(RuntimeError):
            _embed_text_then_image(2)


class _Admitted(Exception):
    """Raised by the first step after the check, to stop a request that passed."""


def _pad_ids(count):
    return _image_item().padding_sequence(count)


def _scheduler(*, is_multimodal=True):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.enable_session_radix_cache = False
    scheduler.model_config = SimpleNamespace(
        hf_eos_token_id={1}, vocab_size=VOCAB, is_multimodal=is_multimodal
    )
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.tokenizer = None
    scheduler.dllm_config = None
    scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
    scheduler._record_kv_event_lora_name = MagicMock()
    scheduler.spec_algorithm = SimpleNamespace(
        is_dflash_family=lambda: False,
        is_uno=lambda: False,
        is_none=lambda: True,
    )
    scheduler._add_request_to_queue = MagicMock()
    scheduler.send_abort_output = MagicMock()
    scheduler.output_streamer = MagicMock()
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.init_request_retirer()
    scheduler.created = []
    scheduler._create_generation_req = lambda recv_req, *args, **kw: (
        scheduler.created.append(Req(*args, **kw)) or scheduler.created[-1]
    )
    scheduler.session_controller = SessionController(MagicMock())
    # The two steps that follow the check, with and without media.
    scheduler._get_multimodal_inputs = MagicMock(side_effect=_Admitted)
    scheduler.init_req_max_new_tokens = MagicMock(side_effect=_Admitted)
    return scheduler


def _recv_req(
    input_ids,
    *,
    mm_inputs=None,
    session_params=None,
    input_embeds=None,
    session_id=None,
):
    return TokenizedGenerateReqInput(
        rid="r",
        input_text="",
        input_ids=None if input_ids is None else array("q", input_ids),
        input_embeds=input_embeds,
        mm_inputs=mm_inputs,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=8),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=session_params,
        session_id=session_id,
        bootstrap_port=1,
    )


def _handle(scheduler, recv_req, **kwargs):
    """The request if admission refused it, or None if it passed the check."""
    with (
        patch(
            "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
            return_value=1,
        ),
        get_parallel().override(tp_rank=0),
    ):
        try:
            scheduler.handle_generate_request(recv_req, **kwargs)
        except _Admitted:
            [req] = scheduler.created
            assert req.finished_reason is None and req.to_finish is None
            return None
    [req] = scheduler.created
    return req


def _open_session(scheduler, *, streaming):
    scheduler.session_controller.open(
        SimpleNamespace(
            session_id="s", capacity_of_str_len=0, streaming=streaming, timeout=None
        )
    )
    return scheduler.session_controller.get("s")


class TestPadIdAdmission(CustomTestCase):
    def test_text_request_with_pad_ids_is_a_bad_request(self):
        text = [5, 6, 7, 8]
        cases = {
            "first token": _pad_ids(1) + text,
            "last token": text + _pad_ids(1),
            "a whole pad cycle": text + _pad_ids(4) + text,
            "smallest pad id": text + [MM_PAD_SHIFT_VALUE],
        }
        for name, input_ids in cases.items():
            with self.subTest(name):
                scheduler = _scheduler()
                req = _handle(scheduler, _recv_req(input_ids))
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(
                    req.finished_reason.status_code, HTTPStatus.BAD_REQUEST
                )
                self.assertIn("multimodal", req.finished_reason.message)
                scheduler._add_request_to_queue.assert_not_called()

    def test_requests_that_may_hold_these_ids_pass(self):
        text = [5, 6, 7, 8]
        image = MultimodalInputs(mm_items=[_image_item()])
        embeds = [[0.0] * HIDDEN] * 3
        radix_native = _scheduler()
        radix_native.enable_session_radix_cache = True
        cases = {
            "text": (_scheduler(), _recv_req(text)),
            "largest token id below the pad ids": (
                _scheduler(),
                _recv_req(text + [MM_PAD_SHIFT_VALUE - 1]),
            ),
            # A processor may hand over ids it already padded.
            "padded ids with their media": (
                _scheduler(),
                _recv_req(text + _pad_ids(IMAGE_ROWS), mm_inputs=image),
            ),
            # Only a multimodal model reserves these ids.
            "text model with a larger vocabulary": (
                _scheduler(is_multimodal=False),
                _recv_req(text + [MM_PAD_SHIFT_VALUE + 7]),
            ),
            # Their ids are placeholders the scheduler writes itself.
            "input embeddings": (
                _scheduler(),
                _recv_req(_pad_ids(1), input_embeds=embeds),
            ),
            # The same route, whichever session the request names besides.
            "input embeddings in a radix-native session": (
                radix_native,
                _recv_req(
                    _pad_ids(1),
                    input_embeds=embeds,
                    session_params=SessionParams(id="s"),
                    session_id="native",
                ),
            ),
        }
        for name, (scheduler, recv_req) in cases.items():
            with self.subTest(name):
                self.assertIsNone(_handle(scheduler, recv_req))

    def test_media_that_failed_to_load_keeps_its_own_error(self):
        scheduler = _scheduler()
        scheduler.init_req_max_new_tokens = MagicMock()
        req = _handle(
            scheduler,
            _recv_req([5] + _pad_ids(IMAGE_ROWS)),
            mm_input_error="no such file",
        )
        self.assertEqual(req.to_finish.message, "no such file")
        self.assertEqual(req.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)
        scheduler._add_request_to_queue.assert_called_once_with(req)

    def test_session_turn_is_judged_by_its_own_ids(self):
        """A turn appended to an image turn inherits pad ids it did not send."""
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                scheduler = _scheduler()
                session = _open_session(scheduler, streaming=streaming)
                first = Req(
                    "first",
                    "",
                    array("q", [2] + _pad_ids(IMAGE_ROWS)),
                    SamplingParams(max_new_tokens=8),
                    vocab_size=VOCAB,
                )
                first.multimodal_inputs = MultimodalInputs(mm_items=[_image_item()])
                first.output_ids = array("q", [9])
                first.finished_reason = FINISH_LENGTH(1)
                session.turns["first"] = first

                turn = _recv_req(
                    [5, 6, 7],
                    session_params=SessionParams(
                        id="s", rid=None if streaming else "first"
                    ),
                )
                self.assertIsNone(_handle(scheduler, turn))
                [req] = scheduler.created
                self.assertEqual(
                    list(req.origin_input_ids),
                    [2] + _pad_ids(IMAGE_ROWS) + [9, 5, 6, 7],
                )

    def test_refused_turn_never_joins_its_session(self):
        """Later turns could append to it and inherit its pad ids otherwise."""
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                scheduler = _scheduler()
                session = _open_session(scheduler, streaming=streaming)
                req = _handle(
                    scheduler,
                    _recv_req([5] + _pad_ids(1), session_params=SessionParams(id="s")),
                )
                self.assertEqual(
                    req.finished_reason.status_code, HTTPStatus.BAD_REQUEST
                )
                self.assertIsNone(req.session)
                self.assertEqual(session.turns, {})
                self.assertFalse(session._inflight)
                scheduler._add_request_to_queue.assert_not_called()

    def test_session_turn_with_input_embeds_is_judged_by_its_ids(self):
        """A session builds its turn from input_ids and drops input_embeds."""
        embeds = [[0.0] * HIDDEN] * 2
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                scheduler = _scheduler()
                session = _open_session(scheduler, streaming=streaming)
                req = _handle(
                    scheduler,
                    _recv_req(
                        [5] + _pad_ids(1),
                        input_embeds=embeds,
                        session_params=SessionParams(id="s"),
                    ),
                )
                self.assertEqual(
                    req.finished_reason.status_code, HTTPStatus.BAD_REQUEST
                )
                self.assertEqual(session.turns, {})
                self.assertFalse(session._inflight)
                scheduler._add_request_to_queue.assert_not_called()

    def test_session_turn_without_ids_is_a_bad_request(self):
        """Only input_embeds leave a turn without ids; a session builds on ids."""
        for streaming in (False, True):
            for history in (False, True):
                with self.subTest(streaming=streaming, history=history):
                    scheduler = _scheduler()
                    scheduler.init_req_max_new_tokens = MagicMock()
                    session = _open_session(scheduler, streaming=streaming)
                    if history:
                        first = Req(
                            "first",
                            "",
                            array("q", [2, 3]),
                            SamplingParams(max_new_tokens=8),
                            vocab_size=VOCAB,
                        )
                        first.output_ids = array("q", [9])
                        first.finished_reason = FINISH_LENGTH(1)
                        session.turns["first"] = first
                    turns = dict(session.turns)
                    req = _handle(
                        scheduler,
                        _recv_req(
                            None,
                            input_embeds=[[0.0] * HIDDEN] * 2,
                            session_params=SessionParams(
                                id="s",
                                rid="first" if history and not streaming else None,
                            ),
                        ),
                    )
                    self.assertEqual(req.to_finish.status_code, HTTPStatus.BAD_REQUEST)
                    self.assertIn("input_ids", req.to_finish.message)
                    self.assertIsNone(req.session)
                    self.assertEqual(session.turns, turns)
                    self.assertFalse(session._inflight)
                    scheduler._add_request_to_queue.assert_called_once_with(req)
                    # Its answer goes out behind a header of its prompt ids.
                    self.assertEqual(
                        build_detokenize_header(req).prompt_tail_ids, array("q")
                    )

    def test_session_turn_with_empty_ids_still_goes_to_its_session(self):
        """Empty ids are ids: the session takes a turn that adds none to its history."""
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                scheduler = _scheduler()
                session = _open_session(scheduler, streaming=streaming)
                first = Req(
                    "first",
                    "",
                    array("q", [2, 3]),
                    SamplingParams(max_new_tokens=8),
                    vocab_size=VOCAB,
                )
                first.output_ids = array("q", [9])
                first.finished_reason = FINISH_LENGTH(1)
                session.turns["first"] = first
                req = _handle(
                    scheduler,
                    _recv_req(
                        [],
                        session_params=SessionParams(
                            id="s", rid=None if streaming else "first"
                        ),
                    ),
                )
                self.assertIsNone(req)
                [turn] = scheduler.created
                self.assertIs(turn.session, session)
                self.assertEqual(turn.origin_input_ids, array("q", [2, 3, 9]))

    def test_turn_without_ids_keeps_the_error_of_its_session(self):
        for closing, error in ((None, "does not exist"), (True, "close was requested")):
            with self.subTest(error):
                scheduler = _scheduler()
                scheduler.init_req_max_new_tokens = MagicMock()
                if closing:
                    _open_session(scheduler, streaming=False).close_on_finish = True
                req = _handle(
                    scheduler,
                    _recv_req(
                        None,
                        input_embeds=[[0.0] * HIDDEN] * 2,
                        session_params=SessionParams(id="s"),
                    ),
                )
                self.assertEqual(req.to_finish.status_code, HTTPStatus.BAD_REQUEST)
                self.assertIn(error, req.to_finish.message)
                self.assertEqual(
                    build_detokenize_header(req).prompt_tail_ids, array("q")
                )


if __name__ == "__main__":
    unittest.main()
