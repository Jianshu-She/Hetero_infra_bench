"""Hidden check: a streaming chat completion whose client goes away must stop
its engine request promptly, and must not stop anybody else's.

Everything runs in one process on CPU. The engine (scheduler) is replaced by a
recorder: whatever the server front end would send to the engine is captured
through ``TokenizerManager._dispatch_to_scheduler``, and engine outputs are fed
in through ``TokenizerManager._handle_batch_output``. The HTTP side is driven
the way an ASGI web server drives it: the object returned by
``OpenAIServingChat._handle_streaming_request`` is awaited as
``response(scope, receive, send)``.
"""

import asyncio
import unittest
from array import array
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import msgspec

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (  # noqa: E402
    AbortReq,
    BatchStrOutput,
    GenerateReqInput,
    RequestOutputStats,
)
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import (  # noqa: E402
    APIServerReqTimeStats,
)
from sglang.srt.runtime_context import get_context  # noqa: E402

_REAL_SLEEP = asyncio.sleep
_CALL_TIMEOUT = 60  # seconds; only reached by a solution that hangs


async def _fast_sleep(delay=0, result=None):
    """Stand-in for asyncio.sleep: gives up the event loop once, never waits."""
    await _REAL_SLEEP(0)
    return result


async def _spin(n=200):
    """Let already-scheduled callbacks and tasks run."""
    for _ in range(n):
        await _REAL_SLEEP(0)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

_INT_FIELDS = frozenset(
    {
        "completion_tokens",
        "reasoning_tokens",
        "spec_verify_ct",
        "spec_accepted_drafts",
        "spec_num_correct_drafts",
    }
)
_FLOAT_FIELDS = frozenset({"output_token_entropy_val"})
_OPTIONAL_FIELDS = frozenset(
    {
        "output_hidden_states",
        "routed_experts",
        "indexer_topk",
        "placeholder_tokens_idx",
        "placeholder_tokens_val",
    }
)


def _engine_output(rid, text="hello", finished=False):
    """One engine output message for one request."""
    stats = RequestOutputStats(
        prompt_tokens=0,
        cached_tokens=0,
        cached_tokens_details=None,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )
    kwargs = {}
    for f in msgspec.structs.fields(BatchStrOutput):
        if f.name == "rids":
            kwargs[f.name] = [rid]
        elif f.name == "finished_reasons":
            kwargs[f.name] = [{"type": "length"} if finished else None]
        elif f.name == "output_strs":
            kwargs[f.name] = [text]
        elif f.name == "output_ids_flat":
            kwargs[f.name] = array("q")
        elif f.name == "output_ids_offsets":
            kwargs[f.name] = [0, 0]
        elif f.name == "request_stats":
            kwargs[f.name] = [stats]
        elif f.name in _INT_FIELDS:
            kwargs[f.name] = [0]
        elif f.name in _FLOAT_FIELDS:
            kwargs[f.name] = [0.0]
        elif f.name in _OPTIONAL_FIELDS:
            kwargs[f.name] = [None]
        elif f.name == "output_token_sampling_mask":
            kwargs[f.name] = None
        elif (
            f.default is not msgspec.NODEFAULT
            or f.default_factory is not msgspec.NODEFAULT
        ):
            continue
        else:
            kwargs[f.name] = [[]]
    return BatchStrOutput(**kwargs)


class _NoopAsyncCM:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _make_tm(case):
    """A TokenizerManager with no engine behind it (``__init__`` is skipped)."""
    override = get_context().override_server_args(speculative_algorithm=None)
    override.install()
    case.addCleanup(override.restore)
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = MagicMock()
    tm._config_updates = []
    tm.server_args.enable_trace = False
    tm.server_args.enable_metrics = False
    tm.server_args.enable_lora = False
    tm.server_args.speculative_algorithm = None
    tm.server_args.incremental_streaming_output = False
    tm.server_args.skip_tokenizer_init = False
    tm.server_args.batch_notify_size = 1
    tm.server_args.weight_version = "1"
    tm.server_args.crash_dump_folder = ""
    tm.server_args.dp_size = 1
    tm.server_args.language_only = False
    tm.server_args.tokenizer_worker_num = 1
    tm.server_args.enable_strict_thinking = False
    tm.disaggregation_mode = "none"
    tm.rid_to_state = {}
    tm.encoder_dispatch_ready = {}
    tm.enable_metrics = False
    tm.enable_trace = False
    tm.enable_lora = False
    tm.incremental_streaming_output = False
    tm.allow_auto_truncate = False
    tm.skip_tokenizer_init = False
    tm.dump_requests_folder = ""
    tm.crash_dump_folder = ""
    tm.send_to_scheduler = MagicMock()
    tm.auto_create_handle_loop = Mock()
    tm._set_default_priority = Mock()
    tm.request_logger = Mock()
    tm.is_pause = False
    tm.is_pause_cond = asyncio.Condition()
    tm.model_update_lock = Mock()
    tm.model_update_lock.reader_lock = _NoopAsyncCM()
    tm.request_metrics_exporter_manager = Mock()
    tm.request_metrics_exporter_manager.exporter_enabled.return_value = False
    tm._lora_release_tasks = set()
    tm._validate_and_resolve_lora = AsyncMock(return_value=None)
    tm.cuda_vmm_feature_transport = Mock()
    tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = AsyncMock(
        return_value=[]
    )
    tm.positional_embeds_transport = Mock()
    tm._dispatch_to_scheduler = Mock()

    async def tokenize(obj):
        tokenized = MagicMock()
        tokenized.rid = obj.rid
        tokenized.mm_inputs = None
        return tokenized

    tm._tokenize_one_request = tokenize

    # What the chat handler reads from the tokenizer manager.
    tm.config_value = Mock(return_value=None)
    tm.model_config = Mock(is_multimodal=False)
    tm.model_config.get_default_sampling_params.return_value = {}
    tm.model_config.hf_config = Mock(architectures=["LlamaForCausalLM"])
    tm.model_config.hf_config.to_dict.return_value = {}
    tm.tokenizer = Mock(chat_template=None)
    tm.served_model_name = "m"
    return tm


def _make_obj(rid, stream=True):
    obj = MagicMock(spec=GenerateReqInput)
    obj.routed_dp_rank = None
    obj.is_single = True
    obj.rid = rid
    obj.received_time = 0.0
    obj.external_trace_header = None
    obj.bootstrap_room = None
    obj.max_thinking_tokens = None
    obj.normalize_batch_and_arguments = Mock()
    obj.return_prompt_token_ids = False
    obj.stream = stream
    obj.background = False
    obj.return_logprob = False
    obj.lora_path = None
    obj.log_metrics = False
    return obj


def _make_other_state(rid):
    """A request of some other client that is still running in the engine."""
    obj = Mock(spec=GenerateReqInput)
    obj.rid = rid
    obj.stream = False
    obj.return_logprob = False
    obj.lora_path = None
    obj.log_metrics = False
    state = ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=obj,
        time_stats=APIServerReqTimeStats(),
    )
    state.dispatched = True
    return state


def _aborts(tm):
    """rids of all abort messages sent to the engine so far."""
    return [
        c.args[0].rid
        for c in tm._dispatch_to_scheduler.call_args_list
        if c.args and isinstance(c.args[0], AbortReq)
    ]


def _scope(spec_version):
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}}


async def _never_receive():
    await asyncio.Event().wait()


class _Base(unittest.TestCase):
    def setUp(self):
        # The server has a fixed grace delay before one of its abort paths; the
        # check is about whether the abort happens, not about that delay.
        p = patch("asyncio.sleep", new=_fast_sleep)
        p.start()
        self.addCleanup(p.stop)

    def run_async(self, coro):
        async def bounded():
            return await asyncio.wait_for(coro, timeout=_CALL_TIMEOUT)

        return asyncio.run(bounded())

    async def start_stream(self, tm, rid, raw=None, first_text="t0 "):
        """Send one streaming chat request into the handler. Returns the
        response object once the request is running in the (fake) engine and
        its first output has arrived."""
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        if raw is None:
            raw = Mock()
            raw.headers = {}
            raw.is_disconnected = AsyncMock(return_value=False)
        handler = OpenAIServingChat(tm, Mock())
        request = ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        task = asyncio.create_task(
            handler._handle_streaming_request(_make_obj(rid), request, raw)
        )
        for _ in range(500):
            await _REAL_SLEEP(0)
            state = tm.rid_to_state.get(rid)
            if state is not None and state.dispatched:
                break
        state = tm.rid_to_state.get(rid)
        self.assertTrue(
            state is not None and state.dispatched, "request never reached the engine"
        )
        await tm._handle_batch_output(_engine_output(rid, first_text))
        response = await task
        self.assertTrue(callable(response), f"not an ASGI response: {response!r}")
        return response

    async def call(self, response, scope, receive, send):
        """Run the response as the web server would. A lost client may surface
        as an exception from the call; that is the web framework's business."""
        try:
            await response(scope, receive, send)
        except Exception:
            pass
        await _spin()


# ---------------------------------------------------------------------------
# Tests that fail on the starting code
# ---------------------------------------------------------------------------


class TestWriteFailureStopsEngineRequest(_Base):
    """The web server reports a lost client by raising OSError from send()."""

    def _run(self, spec_version, fail_on_body):
        async def drive():
            tm = _make_tm(self)
            response = await self.start_stream(tm, "chat")
            other = _make_other_state("chat-1")
            tm.rid_to_state["chat-1"] = other
            bodies = 0

            async def send(message):
                nonlocal bodies
                if message["type"] != "http.response.body":
                    return
                bodies += 1
                if bodies == fail_on_body:
                    raise OSError("connection reset by peer")
                # the engine keeps producing while the client is still there
                if "chat" in tm.rid_to_state:
                    await tm._handle_batch_output(_engine_output("chat", f"t{bodies} "))

            await self.call(response, _scope(spec_version), _never_receive, send)

            aborts = _aborts(tm)
            self.assertIn(
                "chat",
                aborts,
                "the client is gone but the engine was never told to stop",
            )
            self.assertEqual(set(aborts), {"chat"})
            self.assertIs(tm.rid_to_state.get("chat-1"), other)
            self.assertFalse(other.finished)

            # When the engine confirms the abort, nothing is left behind.
            tm._handle_abort_req(
                AbortReq(
                    rid="chat",
                    abort_all=False,
                    finished_reason={"type": "abort", "message": "Aborted"},
                    abort_message="Aborted",
                )
            )
            await _spin(20)
            self.assertNotIn("chat", tm.rid_to_state)
            self.assertIn("chat-1", tm.rid_to_state)

        self.run_async(drive())

    def test_first_write_fails_asgi_2_4(self):
        self._run("2.4", fail_on_body=1)

    def test_later_write_fails_asgi_2_4(self):
        self._run("2.4", fail_on_body=4)

    def test_first_write_fails_asgi_2_5(self):
        self._run("2.5", fail_on_body=1)

    def test_later_write_fails_asgi_2_3(self):
        self._run("2.3", fail_on_body=3)


class TestDisconnectFlagStopsStream(_Base):
    """The server can also ask the request object whether the client left."""

    def _run(self, spec_version):
        async def drive():
            tm = _make_tm(self)
            gone = False
            raw = Mock()
            raw.headers = {}

            async def is_disconnected():
                return gone

            raw.is_disconnected = is_disconnected
            response = await self.start_stream(tm, "chat", raw=raw)
            sent = []
            fed = 0

            async def send(message):
                nonlocal gone, fed
                if message["type"] != "http.response.body":
                    return
                sent.append(bytes(message.get("body", b"")))
                if fed >= 6 or "chat" not in tm.rid_to_state:
                    return
                fed += 1
                if fed == 3:
                    gone = True  # from here on the client is reported as gone
                await tm._handle_batch_output(
                    _engine_output("chat", f"t{fed} ", finished=(fed == 6))
                )

            await self.call(response, _scope(spec_version), _never_receive, send)

            body = b"".join(sent).decode()
            self.assertIn("t1 ", body)  # sanity: output before the disconnect
            self.assertIn(
                "chat",
                _aborts(tm),
                "client reported as disconnected, but the stream ran to the end",
            )
            self.assertEqual(set(_aborts(tm)), {"chat"})
            for late in ("t5 ", "t6 "):
                self.assertNotIn(late, body, "output was still sent after disconnect")

        self.run_async(drive())

    def test_flag_asgi_2_4(self):
        self._run("2.4")

    def test_flag_asgi_2_3(self):
        self._run("2.3")


# ---------------------------------------------------------------------------
# Tests that already pass on the starting code and must keep passing
# ---------------------------------------------------------------------------


class TestExistingBehaviourKept(_Base):
    def _run_to_completion(self, spec_version):
        async def drive():
            tm = _make_tm(self)
            response = await self.start_stream(tm, "chat")
            sent = []
            fed = 0
            done = asyncio.Event()

            async def send(message):
                nonlocal fed
                if message["type"] != "http.response.body":
                    return
                sent.append(bytes(message.get("body", b"")))
                if not message.get("more_body", False):
                    done.set()
                if fed < 4 and "chat" in tm.rid_to_state:
                    fed += 1
                    await tm._handle_batch_output(
                        _engine_output("chat", f"t{fed} ", finished=(fed == 4))
                    )

            async def receive():
                await done.wait()
                await _spin(20)
                return {"type": "http.disconnect"}

            await response(_scope(spec_version), receive, send)
            await _spin()

            body = b"".join(sent).decode()
            for text in ("t0 ", "t1 ", "t2 ", "t3 ", "t4 "):
                self.assertIn(text, body)
            self.assertIn("data: [DONE]", body)
            self.assertEqual(_aborts(tm), [], "a request that finished was aborted")
            self.assertNotIn("chat", tm.rid_to_state)

        self.run_async(drive())

    def test_normal_stream_is_complete_and_not_aborted_asgi_2_4(self):
        self._run_to_completion("2.4")

    def test_normal_stream_is_complete_and_not_aborted_asgi_2_3(self):
        self._run_to_completion("2.3")

    def test_disconnect_message_aborts_running_request_asgi_2_3(self):
        """Older servers report a lost client as an http.disconnect message."""

        async def drive():
            tm = _make_tm(self)
            response = await self.start_stream(tm, "chat")
            first = asyncio.Event()

            async def send(message):
                if message["type"] == "http.response.body":
                    first.set()

            async def receive():
                await first.wait()
                return {"type": "http.disconnect"}

            await self.call(response, _scope("2.3"), receive, send)
            self.assertEqual(set(_aborts(tm)), {"chat"})

        self.run_async(drive())

    def test_finished_stream_does_not_abort_request_with_longer_id(self):
        """The engine aborts by id prefix. Closing the stream of the finished
        request "job" must not send an abort that would also hit "job-1"."""

        async def drive():
            tm = _make_tm(self)
            response = await self.start_stream(tm, "job")
            other = _make_other_state("job-1")
            tm.rid_to_state["job-1"] = other
            await tm._handle_batch_output(_engine_output("job", "end", finished=True))
            self.assertNotIn("job", tm.rid_to_state)
            bodies = 0

            async def send(message):
                nonlocal bodies
                if message["type"] == "http.response.body":
                    bodies += 1
                    if bodies == 2:
                        raise OSError("connection reset by peer")

            await self.call(response, _scope("2.4"), _never_receive, send)
            self.assertEqual(_aborts(tm), [])
            self.assertIs(tm.rid_to_state.get("job-1"), other)
            self.assertFalse(other.finished)

        self.run_async(drive())

    def test_finished_stream_does_not_abort_new_request_reusing_its_id(self):
        """A request id is free again once its request has finished. If a new
        request took the id, the old response going away must leave it alone."""

        async def drive():
            tm = _make_tm(self)
            old = await self.start_stream(tm, "job")
            await tm._handle_batch_output(_engine_output("job", "end", finished=True))
            self.assertNotIn("job", tm.rid_to_state)

            new = await self.start_stream(tm, "job", first_text="n0 ")
            new_state = tm.rid_to_state["job"]
            bodies = 0

            async def failing_send(message):
                nonlocal bodies
                if message["type"] == "http.response.body":
                    bodies += 1
                    if bodies == 2:
                        raise OSError("connection reset by peer")

            await self.call(old, _scope("2.4"), _never_receive, failing_send)
            self.assertEqual(_aborts(tm), [], "the new owner of the id was aborted")
            self.assertIs(tm.rid_to_state.get("job"), new_state)
            self.assertFalse(new_state.finished)

            # The new request still streams to its end.
            sent = []
            fed = 0

            async def send(message):
                nonlocal fed
                if message["type"] != "http.response.body":
                    return
                sent.append(bytes(message.get("body", b"")))
                if fed < 2 and "job" in tm.rid_to_state:
                    fed += 1
                    await tm._handle_batch_output(
                        _engine_output("job", f"n{fed} ", finished=(fed == 2))
                    )

            await new(_scope("2.4"), _never_receive, send)
            await _spin()
            body = b"".join(sent).decode()
            self.assertIn("n2 ", body)
            self.assertIn("data: [DONE]", body)
            self.assertEqual(_aborts(tm), [])

        self.run_async(drive())

    def test_non_streaming_disconnect_still_aborts(self):
        """Non-streaming requests already stop when the client is reported as
        gone; that must stay."""

        async def drive():
            tm = _make_tm(self)
            raw = Mock()
            raw.headers = {}
            raw.is_disconnected = AsyncMock(return_value=True)
            obj = _make_obj("plain", stream=False)
            outputs = []

            async def consume():
                async for out in tm.generate_request(obj, raw):
                    outputs.append(out)

            task = asyncio.create_task(consume())
            for _ in range(500):
                await _REAL_SLEEP(0)
                state = tm.rid_to_state.get("plain")
                if state is not None and state.dispatched:
                    break
            await tm._handle_batch_output(_engine_output("plain", "x"))
            try:
                await task
            except Exception:
                pass
            await _spin(20)
            self.assertEqual(outputs, [])
            self.assertEqual(_aborts(tm), ["plain"])

        self.run_async(drive())


if __name__ == "__main__":
    unittest.main(verbosity=2)
