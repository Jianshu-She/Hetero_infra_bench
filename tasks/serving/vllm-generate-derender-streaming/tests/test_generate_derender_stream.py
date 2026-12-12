# SPDX-License-Identifier: Apache-2.0
"""Hidden check: streaming for output_mode="derender" on the token-level
generate handler (`ServingTokens.serve_tokens`).

Everything runs in one process on CPU. The engine is a mock whose
`generate()` yields prepared `RequestOutput` objects. The tokenizer is a tiny
word-level tokenizer written to a temporary directory by this file, so no
download happens. The derenderer is a real `OnlineDerenderer`; only its
`parser` attribute (the parser class the server was started with) is replaced
by small test parsers that follow the repository's `Parser` interface.
"""

import asyncio
import gc
import json
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import TypeAdapter, ValidationError

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    StreamOptions,
)
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    DerenderChatStreamRequest,
    GenerateDerenderResponse,
    GenerateRequest,
    GenerateStreamResponse,
    GenerateTextStreamResponse,
    GenerateTokensStreamResponse,
    ParseContext,
)
from vllm.entrypoints.scale_out.token_in_token_out.serving import ServingTokens
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput, SamplingMask
from vllm.parser.abstract_parser import Parser
from vllm.renderers import renderer_from_config
from vllm.renderers.online_derenderer import OnlineDerenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = "tiny-local-model"
_WORDS = ["<unk>", "<eos>"] + [f"w{i}" for i in range(2, 40)]


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory) -> str:
    """A tiny tokenizer saved locally: token id N decodes to the word wN."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(
        WordLevel({w: i for i, w in enumerate(_WORDS)}, unk_token="<unk>")
    )
    tok.pre_tokenizer = Whitespace()
    path = tmp_path_factory.mktemp("tiny_tokenizer")
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>"
    ).save_pretrained(str(path))
    # Lets the tokenizer loader recognise the folder without retries.
    (path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    return str(path)


@dataclass
class MockHFConfig:
    model_type: str = "any"


@dataclass
class MockModelConfig:
    task = "generate"
    runner_type = "generate"
    model: str = MODEL_NAME
    tokenizer: str = MODEL_NAME
    trust_remote_code = False
    tokenizer_mode = "auto"
    max_model_len = 100
    tokenizer_revision = None
    multimodal_config = MultiModalConfig()
    hf_config = MockHFConfig()
    hf_text_config = MockHFConfig()
    logits_processors: list[str] | None = None
    diff_sampling_param: dict | None = None
    allowed_local_media_path: str = ""
    allowed_media_domains: list[str] | None = None
    encoder_config = None
    generation_config: str = "auto"
    media_io_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1

    def get_diff_sampling_param(self):
        return self.diff_sampling_param or {}

    def try_get_generation_config(self):
        return {}


@dataclass
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass
class MockSchedulerConfig:
    max_num_seqs: int = 128


@dataclass
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig
    scheduler_config: MockSchedulerConfig = field(default_factory=MockSchedulerConfig)


# --------------------------------------------------------------------------
# Test parsers. They follow the repository's `Parser` interface and are driven
# only through it (constructor, `set_history_tool_call_count`, `parse_delta`).
# --------------------------------------------------------------------------
class ScriptParser(Parser):
    """Turns chunk text into deltas by simple rules.

    - From the first "~" on, text is held back until the finished step (like a
      parser that buffers a partial tool call) and then released as content.
    - "R:xyz" becomes reasoning "xyz".
    - "T:name" becomes the start of a tool call to `name`, whose id contains
      the history tool call count the parser was given.
    - Anything else is content.
    """

    created: list["ScriptParser"] = []

    def __init__(self, tokenizer, tools=None, *args, **kwargs):
        super().__init__(tokenizer, tools, *args, **kwargs)
        self.held = ""
        self.history_count: int | None = None
        self.calls: list[tuple[str, list[int], bool]] = []
        ScriptParser.created.append(self)

    def set_history_tool_call_count(self, count: int) -> None:
        super().set_history_tool_call_count(count)
        self.history_count = count

    def is_reasoning_end(self, input_ids):
        return True

    def parse(
        self, model_output, request, enable_auto_tools=False, model_output_token_ids=()
    ):
        return None, model_output, None

    def parse_delta(
        self,
        delta_text,
        delta_token_ids,
        request,
        prompt_token_ids=None,
        *,
        finished,
    ):
        self.calls.append((delta_text, list(delta_token_ids), finished))
        if self.held or "~" in delta_text:
            self.held += delta_text
            if not finished:
                return None
            delta_text, self.held = self.held, ""
            return DeltaMessage(content=delta_text)
        if delta_text.startswith("R:"):
            return DeltaMessage(reasoning=delta_text[2:])
        if delta_text.startswith("T:"):
            return DeltaMessage(
                tool_calls=[
                    DeltaToolCall(
                        index=0,
                        id=f"call-{self.history_count}",
                        type="function",
                        function=DeltaFunctionCall(
                            name=delta_text[2:], arguments=""
                        ),
                    )
                ]
            )
        return DeltaMessage(content=delta_text)


class RejectingParser(ScriptParser):
    def __init__(self, *args, **kwargs):
        raise ValueError("unsupported tools")


class RaisingParser(ScriptParser):
    def parse_delta(self, *args, **kwargs):
        raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _reset_created():
    ScriptParser.created = []
    yield
    ScriptParser.created = []


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _mock_engine(tokenizer_dir: str) -> MagicMock:
    engine = MagicMock(spec=AsyncLLM)
    engine.errored = False
    engine.model_config = MockModelConfig(model=tokenizer_dir, tokenizer=tokenizer_dir)
    engine.vllm_config = MockVllmConfig(
        engine.model_config, parallel_config=MockParallelConfig()
    )
    engine.input_processor = MagicMock()
    engine.renderer = renderer_from_config(engine.vllm_config)
    return engine


def _serving(engine, parser_cls=ScriptParser, **kwargs) -> ServingTokens:
    """A handler with a real derenderer whose parser class is `parser_cls`
    (None = a server started without any tool or reasoning parser)."""
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=[BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME)],
    )
    common: dict[str, Any] = dict(
        request_logger=None, chat_template=None, chat_template_content_format="auto"
    )
    online_renderer = OnlineRenderer(
        model_config=engine.model_config, renderer=engine.renderer, **common
    )
    derenderer = OnlineDerenderer(engine.model_config, engine.renderer, **common)
    assert derenderer.parser is None
    derenderer.parser = parser_cls
    serving = ServingTokens(
        engine,
        models,
        online_renderer=online_renderer,
        online_derenderer=derenderer,
        request_logger=None,
        **kwargs,
    )

    async def _fake_preprocess(*args, **kwargs):
        return [{"prompt_token_ids": [1, 2, 3]}]

    serving.online_renderer.preprocess_completion = AsyncMock(
        side_effect=_fake_preprocess
    )
    return serving


def _out(
    token_ids: list[int],
    text: str = "",
    finish_reason: str | None = None,
    index: int = 0,
    logprobs: list[dict[int, Any] | None] | None = None,
    sampling_mask: SamplingMask | None = None,
    stop_reason: int | str | None = None,
) -> RequestOutput:
    output = CompletionOutput(
        index=index,
        text=text,
        token_ids=token_ids,
        cumulative_logprob=None,
        logprobs=logprobs,
        finish_reason=finish_reason,
        stop_reason=stop_reason,
    )
    if sampling_mask is not None:
        output.sampling_mask = sampling_mask
    return RequestOutput(
        request_id="req-1",
        prompt=None,
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[output],
        finished=finish_reason is not None,
        metrics=None,
        lora_request=None,
        encoder_prompt=None,
        encoder_prompt_token_ids=None,
        num_cached_tokens=None,
    )


def _engine_yielding(tokenizer_dir: str, outputs: list[RequestOutput]) -> MagicMock:
    engine = _mock_engine(tokenizer_dir)

    async def mock_generate(*args, **kwargs):
        for o in outputs:
            yield o

    engine.generate = MagicMock(side_effect=mock_generate)
    return engine


def _request(parse_context=None, n=1, stream=True, output_mode="derender", **kwargs):
    kwargs.setdefault("sampling_params", SamplingParams(max_tokens=10, n=n))
    if output_mode == "derender":
        kwargs["parse_context"] = parse_context or ParseContext()
    return GenerateRequest(
        token_ids=[1, 2, 3],
        model=MODEL_NAME,
        stream=stream,
        output_mode=output_mode,
        **kwargs,
    )


def _parse_sse(chunks: list[str]) -> list[Any]:
    parsed: list[Any] = []
    for chunk in chunks:
        assert chunk.startswith("data: ") and chunk.endswith("\n\n"), chunk
        payload = chunk[len("data: ") : -len("\n\n")]
        parsed.append("[DONE]" if payload == "[DONE]" else json.loads(payload))
    return parsed


async def _stream(serving: ServingTokens, request: GenerateRequest) -> list[Any]:
    """Run a streaming request and return the parsed events.

    Fails the test (instead of raising some unrelated error) when the handler
    answers with an error object rather than a stream."""
    response = await serving.serve_tokens(request)
    assert not isinstance(response, ErrorResponse), (
        f"expected a stream, got an error: {response.error.message}"
    )
    assert hasattr(response, "__aiter__"), f"expected a stream, got {type(response)}"
    raw = await asyncio.wait_for(_collect(response), timeout=20)
    parsed = _parse_sse(raw)
    assert parsed[-1] == "[DONE]"
    assert "[DONE]" not in parsed[:-1]
    for event in parsed[:-1]:
        assert "error" not in event, event
    return parsed[:-1]


async def _collect(response) -> list[str]:
    return [chunk async for chunk in response]


def _choices(events: list[dict]) -> list[dict]:
    assert all(len(e["choices"]) == 1 for e in events), events
    return [e["choices"][0] for e in events]


# --------------------------------------------------------------------------
# New behaviour: output_mode="derender" with stream=true
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_parsed_deltas_role_once_and_flush_on_final_output(tokenizer_dir):
    """Held-back text is released on the final engine output even when that
    output has no new token ids. The role is sent on the first chunk only."""
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a"),
            _out([11], "~"),
            _out([], "b", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    events = await _stream(serving, _request())
    choices = _choices(events)

    assert {e["output_mode"] for e in events} == {"derender"}
    assert all("text" not in c and "message" not in c for c in choices)
    assert [c["delta"] for c in choices] == [
        {"role": "assistant", "content": "a"},
        {},
        {"content": "~b"},
    ]
    assert [c["token_ids"] for c in choices] == [[10], [11], []]
    assert [c["finish_reason"] for c in choices] == [None, None, "stop"]
    assert [c["index"] for c in choices] == [0, 0, 0]


@pytest.mark.asyncio
async def test_parser_sees_every_engine_output_in_order(tokenizer_dir):
    """Once a choice has produced tokens, later engine outputs for it reach
    the parser even when they carry text but no token ids."""
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10, 11], "ab"),
            _out([], "c"),
            _out([12], "d", finish_reason="length"),
        ],
    )
    serving = _serving(engine)

    events = await _stream(serving, _request())
    choices = _choices(events)

    (parser,) = ScriptParser.created
    assert parser.calls == [("ab", [10, 11], False), ("c", [], False), ("d", [12], True)]
    assert "".join(c["delta"].get("content", "") for c in choices) == "abcd"
    assert choices[-1]["finish_reason"] == "length"
    assert [c["finish_reason"] for c in choices[:-1]] == [None] * (len(choices) - 1)


@pytest.mark.asyncio
async def test_abort_without_tokens_sends_one_chunk_with_role_only(tokenizer_dir):
    engine = _engine_yielding(tokenizer_dir, [_out([], finish_reason="abort")])
    serving = _serving(engine)

    events = await _stream(serving, _request())

    assert len(events) == 1
    choice = events[0]["choices"][0]
    assert choice["delta"] == {"role": "assistant"}
    assert choice["finish_reason"] == "abort"


@pytest.mark.asyncio
async def test_reasoning_and_content_deltas(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "R:think"),
            _out([11], "answer", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    choices = _choices(await _stream(serving, _request()))

    assert [c["delta"] for c in choices] == [
        {"role": "assistant", "reasoning": "think"},
        {"content": "answer"},
    ]
    assert [c["token_ids"] for c in choices] == [[10], [11]]


@pytest.mark.asyncio
async def test_hidden_reasoning_hides_token_ids_logprobs_and_mask(tokenizer_dir):
    """With a parser and include_reasoning=false, token ids, logprobs and the
    sampling mask are withheld on every chunk (they would reveal the hidden
    reasoning), exactly as the non-streaming derender mode does."""
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out(
                [10],
                "a",
                logprobs=[{10: Logprob(logprob=-0.1)}],
                sampling_mask=SamplingMask(token_ids=[[10, 11]]),
            ),
            _out(
                [11],
                "b",
                finish_reason="stop",
                logprobs=[{11: Logprob(logprob=-0.2)}],
                sampling_mask=SamplingMask(token_ids=[[11, 12]]),
            ),
        ],
    )
    serving = _serving(engine)
    request = _request(
        ParseContext(include_reasoning=False),
        sampling_params=SamplingParams(max_tokens=10, logprobs=1),
    )

    choices = _choices(await _stream(serving, request))

    assert [c["delta"] for c in choices] == [
        {"role": "assistant", "content": "a"},
        {"content": "b"},
    ]
    for choice in choices:
        assert choice["logprobs"] is None
        assert choice["token_ids"] is None
        assert choice["sampling_mask"] is None
    assert choices[-1]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_chunk_with_nothing_to_show_is_not_sent(tokenizer_dir):
    """Hidden reasoning + the parser holding text back: such an engine output
    has no delta, no visible token ids, no logprobs and no finish reason, so
    no chunk is sent for it."""
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a"),
            _out([11], "~x"),
            _out([12], "y"),
            _out([13], "z", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    choices = _choices(
        await _stream(serving, _request(ParseContext(include_reasoning=False)))
    )

    assert [c["delta"] for c in choices] == [
        {"role": "assistant", "content": "a"},
        {"content": "~xyz"},
    ]
    assert [c["finish_reason"] for c in choices] == [None, "stop"]
    assert all(c["token_ids"] is None for c in choices)


@pytest.mark.asyncio
async def test_role_goes_on_first_sent_chunk_even_if_first_output_is_dropped(
    tokenizer_dir,
):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "~x"),
            _out([11], "y", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    choices = _choices(
        await _stream(serving, _request(ParseContext(include_reasoning=False)))
    )

    assert [c["delta"] for c in choices] == [{"role": "assistant", "content": "~xy"}]


@pytest.mark.asyncio
async def test_two_choices_are_parsed_independently(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "~a", index=0),
            _out([20], "x", index=1),
            _out([11], "b", index=0, finish_reason="stop"),
            _out([21], "y", index=1, finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    choices = _choices(await _stream(serving, _request(n=2)))

    # Choice 0 holds text back, choice 1 does not: each has its own parser.
    assert [(c["index"], c["delta"]) for c in choices] == [
        (0, {"role": "assistant"}),
        (1, {"role": "assistant", "content": "x"}),
        (0, {"content": "~ab"}),
        (1, {"content": "y"}),
    ]
    assert [c["token_ids"] for c in choices] == [[10], [20], [11], [21]]
    assert len(ScriptParser.created) == 2


@pytest.mark.asyncio
async def test_server_without_parser_streams_text_as_content(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a~"),
            _out([11], "b", finish_reason="stop"),
        ],
    )
    serving = _serving(engine, parser_cls=None)

    choices = _choices(await _stream(serving, _request()))

    assert [c["delta"] for c in choices] == [
        {"role": "assistant", "content": "a~"},
        {"content": "b"},
    ]
    assert [c["finish_reason"] for c in choices] == [None, "stop"]
    assert [c["token_ids"] for c in choices] == [[10], [11]]


@pytest.mark.asyncio
async def test_server_without_parser_needs_no_parse_context(tokenizer_dir):
    engine = _engine_yielding(tokenizer_dir, [_out([10], "hi", finish_reason="stop")])
    serving = _serving(engine, parser_cls=None)
    request = _request()
    request.parse_context = None

    choices = _choices(await _stream(serving, request))

    assert [c["delta"] for c in choices] == [{"role": "assistant", "content": "hi"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_parser_gets_history_tool_call_count(tokenizer_dir, n):
    """Tool call ids continue after the calls already in the conversation:
    every choice's parser is given `parse_context.history_tool_call_cnt`."""
    outputs = [_out([10 + i], "T:get_weather", index=i) for i in range(n)]
    outputs += [_out([], "", index=i, finish_reason="stop") for i in range(n)]
    engine = _engine_yielding(tokenizer_dir, outputs)
    serving = _serving(engine)
    context = ParseContext(
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        tool_choice="required",
        history_tool_call_cnt=3,
    )

    choices = _choices(await _stream(serving, _request(context, n=n)))

    assert len(ScriptParser.created) == n
    assert [p.history_count for p in ScriptParser.created] == [3] * n
    firsts = [c for c in choices if c["delta"].get("tool_calls")]
    assert len(firsts) == n
    for c in firsts:
        assert c["delta"]["role"] == "assistant"
        (call,) = c["delta"]["tool_calls"]
        assert call["id"] == "call-3"
        assert call["function"] == {"name": "get_weather", "arguments": ""}
        assert call["index"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "engine_finish", "expected_finish", "expect_calls"),
    [
        ("required", "stop", "tool_calls", True),
        ("required", "length", "length", True),
        ("none", "stop", "stop", False),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            "stop",
            "stop",
            True,
        ),
    ],
    ids=["required", "required-length", "none", "named"],
)
async def test_finish_reason_and_tool_choice_follow_chat(
    tokenizer_dir, tool_choice, engine_finish, expected_finish, expect_calls
):
    """Same rules as /v1/chat/completions streaming: `tool_calls` finish
    reason when tool calls were streamed (not for a named tool, not on a
    length cut); tool calls are dropped with tool_choice="none"."""
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "T:get_weather"),
            _out([11], "", finish_reason=engine_finish),
        ],
    )
    serving = _serving(engine)
    context = ParseContext(
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        tool_choice=tool_choice,
    )

    choices = _choices(await _stream(serving, _request(context)))

    assert choices[-1]["finish_reason"] == expected_finish
    assert all(c["finish_reason"] is None for c in choices[:-1])
    got_calls = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
    assert bool(got_calls) == expect_calls
    assert choices[0]["delta"]["role"] == "assistant"
    assert all("role" not in c["delta"] for c in choices[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parser_cls", "parse_context"),
    [
        pytest.param(
            ScriptParser,
            ParseContext(
                tool_choice={"type": "function", "function": {"name": "missing"}}
            ),
            id="named-tool-missing",
        ),
        pytest.param(RejectingParser, ParseContext(), id="parser-rejects"),
        pytest.param(ScriptParser, None, id="no-parse-context"),
    ],
)
async def test_invalid_request_is_rejected_before_generating(
    tokenizer_dir, parser_cls, parse_context
):
    engine = _engine_yielding(tokenizer_dir, [_out([10], "a", finish_reason="stop")])
    serving = _serving(engine, parser_cls=parser_cls)
    request = _request(parse_context)
    request.parse_context = parse_context

    response = await serving.serve_tokens(request)

    assert isinstance(response, ErrorResponse)
    assert response.error.code == 400
    # The refusal must be about this request, not about streaming as such.
    assert "does not support stream" not in response.error.message
    engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_error", [None, RuntimeError("engine dead")], ids=["stop-ok", "stop-fails"]
)
async def test_parser_failure_mid_stream(tokenizer_dir, stop_error):
    """A parser error in the middle of a stream: the client gets an error
    event and [DONE] at once, and the engine request is stopped. Stopping may
    be slow or may itself fail; neither may delay or break the stream."""
    engine = _mock_engine(tokenizer_dir)
    release = asyncio.Event()
    closed = asyncio.Event()
    generators = []  # keep the generator alive so only an explicit stop counts

    async def gen():
        try:
            yield _out([10], "a")
            yield _out([11], "b")
            yield _out([12], "c", finish_reason="stop")
        except GeneratorExit:
            await release.wait()
            closed.set()
            if stop_error is not None:
                raise stop_error from None
            raise

    def mock_generate(*args, **kwargs):
        g = gen()
        generators.append(g)
        return g

    async def mock_abort(*args, **kwargs):
        await release.wait()
        closed.set()
        if stop_error is not None:
            raise stop_error

    engine.generate = MagicMock(side_effect=mock_generate)
    engine.abort = AsyncMock(side_effect=mock_abort)
    serving = _serving(engine, parser_cls=RaisingParser)

    unhandled: list[dict] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    response = await serving.serve_tokens(_request())
    assert not isinstance(response, ErrorResponse), response
    # Stopping the engine is still blocked (release not set): the stream must
    # nevertheless end by itself.
    chunks = await asyncio.wait_for(_collect(response), timeout=10)
    parsed = _parse_sse(chunks)

    assert parsed[-1] == "[DONE]"
    errors = [e for e in parsed[:-1] if "error" in e]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == 500
    # Nothing parsed was produced, so no data chunk carries a delta.
    assert not [e for e in parsed[:-1] if "choices" in e and e["choices"]]

    release.set()
    await asyncio.wait_for(closed.wait(), timeout=10)
    # Let the stop finish. If it failed, the failure must have been handled
    # (for example logged), not left behind as an unhandled error of a
    # background task.
    for _ in range(10):
        await asyncio.sleep(0.01)
    assert len(generators) == 1
    del response
    gc.collect()
    await asyncio.sleep(0.01)
    assert not unhandled, unhandled


@pytest.mark.asyncio
async def test_delta_has_no_null_keys_and_chunk_validates(tokenizer_dir):
    engine = _engine_yielding(tokenizer_dir, [_out([10], "a", finish_reason="stop")])
    serving = _serving(engine)

    response = await serving.serve_tokens(_request())
    chunks = await asyncio.wait_for(_collect(response), timeout=20)

    raw_delta = json.loads(chunks[0][len("data: ") :])["choices"][0]["delta"]
    assert raw_delta == {"role": "assistant", "content": "a"}
    chunk = TypeAdapter(GenerateStreamResponse).validate_json(
        chunks[0][len("data: ") :]
    )
    assert not isinstance(
        chunk, (GenerateTokensStreamResponse, GenerateTextStreamResponse)
    )
    assert chunk.output_mode == "derender"
    assert chunk.choices[0].delta.content == "a"
    assert chunk.choices[0].delta.role == "assistant"
    assert chunk.choices[0].token_ids == [10]
    assert chunk.choices[0].finish_reason == "stop"


def test_stream_chunk_union_accepts_derender_chunks():
    adapter = TypeAdapter(GenerateStreamResponse)
    chunk = {
        "output_mode": "derender",
        "choices": [{"index": 0, "delta": {"content": "hi"}}],
    }
    parsed = adapter.validate_python(chunk)
    assert parsed.output_mode == "derender"
    assert parsed.choices[0].delta.content == "hi"
    assert parsed.choices[0].delta.tool_calls == []
    # Round trip: null delta fields are left out.
    dumped = json.loads(parsed.model_dump_json())
    assert dumped["choices"][0]["delta"] == {"content": "hi"}

    # The per-chunk derender endpoint still takes token chunks only.
    with pytest.raises(ValidationError):
        DerenderChatStreamRequest.model_validate(
            {"stream": True, "generate_chunk": chunk}
        )


@pytest.mark.asyncio
async def test_usage_chunks(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a"),
            _out([11, 12], "b", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)
    request = _request(
        stream_options=StreamOptions(include_usage=True, continuous_usage_stats=True)
    )

    events = await _stream(serving, request)

    *data, usage = events
    assert [e["usage"]["completion_tokens"] for e in data] == [1, 3]
    assert usage["output_mode"] == "derender"
    assert usage["choices"] == []
    assert usage["usage"]["prompt_tokens"] == 3
    assert usage["usage"]["completion_tokens"] == 3
    assert usage["usage"]["total_tokens"] == 6


@pytest.mark.asyncio
async def test_prompt_token_ids_on_first_chunk_only(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a"),
            _out([11], "b", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)

    events = await _stream(serving, _request(return_token_ids=True))

    assert events[0]["prompt_token_ids"] == [1, 2, 3]
    assert "prompt_token_ids" not in events[1]


def _logprob_outputs() -> list[RequestOutput]:
    return [
        _out(
            [10],
            "w10",
            logprobs=[
                {
                    10: Logprob(logprob=-0.5, decoded_token="w10"),
                    11: Logprob(logprob=-1.5, decoded_token="w11"),
                    12: Logprob(logprob=-2.5, decoded_token="w12"),
                }
            ],
        ),
        _out(
            [13, 14],
            " w13 w14",
            finish_reason="stop",
            logprobs=[
                {
                    13: Logprob(logprob=-0.25, decoded_token="w13"),
                    15: Logprob(logprob=-3.0, decoded_token="w15"),
                    16: Logprob(logprob=-4.0, decoded_token="w16"),
                },
                {
                    14: Logprob(logprob=float("-inf"), decoded_token="w14"),
                    17: Logprob(logprob=-5.0, decoded_token="w17"),
                    18: Logprob(logprob=-6.0, decoded_token="w18"),
                },
            ],
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("parser_cls", [None, ScriptParser], ids=["plain", "parser"])
async def test_logprobs_have_decoded_tokens_and_chat_cut(tokenizer_dir, parser_cls):
    """Logprobs use the chat shape (decoded token strings and bytes) and keep
    the first `logprobs` candidates per position, as chat completions does."""
    engine = _engine_yielding(tokenizer_dir, _logprob_outputs())
    serving = _serving(engine, parser_cls=parser_cls)
    request = _request(sampling_params=SamplingParams(max_tokens=10, logprobs=2))

    choices = _choices(await _stream(serving, request))

    entries = [e for c in choices for e in c["logprobs"]["content"]]
    assert [e["token"] for e in entries] == ["w10", "w13", "w14"]
    assert [e["bytes"] for e in entries] == [list(t.encode()) for t in ("w10", "w13", "w14")]
    assert [[t["token"] for t in e["top_logprobs"]] for e in entries] == [
        ["w10", "w11"],
        ["w13", "w15"],
        ["w14", "w17"],
    ]
    assert entries[0]["logprob"] == -0.5
    assert entries[2]["logprob"] == -9999.0
    assert [len(c["logprobs"]["content"]) for c in choices] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sampling_kwargs",
    [dict(logprobs=1), dict(logprobs=3), dict(logprobs=0)],
    ids=["top1", "top3", "top0"],
)
async def test_stream_logprobs_match_non_stream_derender(tokenizer_dir, sampling_kwargs):
    """The streamed logprob entries, put together, equal what the existing
    non-streaming derender mode returns for the same engine output."""
    stream_outputs = _logprob_outputs()
    events = await _stream(
        _serving(_engine_yielding(tokenizer_dir, stream_outputs), parser_cls=None),
        _request(sampling_params=SamplingParams(max_tokens=10, **sampling_kwargs)),
    )
    streamed = [e for c in _choices(events) for e in c["logprobs"]["content"]]

    merged = _out(
        [10, 13, 14],
        "w10 w13 w14",
        finish_reason="stop",
        logprobs=[lp for o in _logprob_outputs() for lp in o.outputs[0].logprobs],
    )
    full = await _serving(
        _engine_yielding(tokenizer_dir, [merged]), parser_cls=None
    ).serve_tokens(
        _request(
            stream=False,
            sampling_params=SamplingParams(max_tokens=10, **sampling_kwargs),
        )
    )
    assert isinstance(full, GenerateDerenderResponse)
    expected = json.loads(full.model_dump_json())["choices"][0]["logprobs"]["content"]

    assert streamed == expected


@pytest.mark.asyncio
async def test_no_logprobs_requested_means_null_logprobs(tokenizer_dir):
    engine = _engine_yielding(tokenizer_dir, [_out([10], "a", finish_reason="stop")])
    serving = _serving(engine)

    choices = _choices(await _stream(serving, _request()))

    assert choices[0]["logprobs"] is None
    assert choices[0]["token_ids"] == [10]


# --------------------------------------------------------------------------
# Existing behaviour that must stay as it is
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_text_mode_stream_unchanged(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "Hel"),
            _out([], ""),  # nothing to send
            _out([], "lo"),  # text released without token ids
            _out([30], " world", finish_reason="stop"),
        ],
    )
    serving = _serving(engine)
    request = _request(
        output_mode="text", stream_options=StreamOptions(include_usage=True)
    )

    events = await _stream(serving, request)

    *data, usage = events
    assert {e["output_mode"] for e in events} == {"text"}
    assert [e["choices"][0]["text"] for e in data] == ["Hel", "lo", " world"]
    assert [e["choices"][0]["token_ids"] for e in data] == [[10], [], [30]]
    assert all("delta" not in e["choices"][0] for e in data)
    assert data[-1]["choices"][0]["finish_reason"] == "stop"
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 2
    assert not ScriptParser.created


@pytest.mark.asyncio
async def test_tokens_mode_stream_unchanged(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir,
        [
            _out([10], "a", logprobs=[{10: Logprob(logprob=-0.5), 11: Logprob(logprob=-1.0)}]),
            _out([], "held"),  # no token ids, not finished: skipped
            _out([11], "b", finish_reason="stop", logprobs=[{11: Logprob(logprob=-0.1), 12: Logprob(logprob=-2.0)}]),
        ],
    )
    serving = _serving(engine)
    request = _request(
        output_mode="tokens",
        sampling_params=SamplingParams(max_tokens=10, logprobs=1),
    )

    events = await _stream(serving, request)

    choices = _choices(events)
    assert [c["token_ids"] for c in choices] == [[10], [11]]
    assert all("delta" not in c and "text" not in c for c in choices)
    first = choices[0]["logprobs"]["content"][0]
    assert first["token_id"] == 10
    # tokens mode keeps every candidate the engine returned
    assert len(first["top_logprobs"]) == 2
    assert not ScriptParser.created


@pytest.mark.asyncio
async def test_non_stream_derender_unchanged(tokenizer_dir):
    engine = _engine_yielding(
        tokenizer_dir, [_out([10, 11], "hello there", finish_reason="stop")]
    )
    serving = _serving(engine, parser_cls=None)

    response = await serving.serve_tokens(_request(stream=False))

    assert isinstance(response, GenerateDerenderResponse)
    choice = response.choices[0]
    assert choice.message.role == "assistant"
    assert choice.message.content == "hello there"
    assert choice.finish_reason == "stop"
    assert choice.token_ids == [10, 11]
