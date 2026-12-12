"""Drives the two streaming paths of the OpenAI-compatible server with a fake
engine: no model, no tokenizer files, no network, CPU only.

run_chat      -> /v1/chat/completions streaming (OpenAIServingChat._generate_chat_stream)
run_responses -> /v1/responses streaming (OpenAIServingResponses.responses_stream_generator_non_harmony)

Both entry points exist in the starting code; the tests only look at the
frames they send to the client.
"""
try:
    import torch
    _orig_compile = torch.compile
    def _identity_compile(fn=None, **kwargs):
        if fn is None:
            return lambda inner: inner
        return fn
    torch.compile = _identity_compile
except ImportError:  # pragma: no cover
    torch = None

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import asyncio
import json
from unittest.mock import Mock

from fastapi import Request

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    RequestResponseMetadata,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs

if torch is not None:
    torch.compile = _orig_compile


class FakeTokenizerManager:
    def __init__(self):
        self.model_config = Mock(is_multimodal=False, vocab_size=32000, context_len=4096)
        self.model_config.get_default_sampling_params.return_value = {}
        hf = Mock(model_type="llama", architectures=["LlamaForCausalLM"])
        hf.to_dict.return_value = {}
        self.model_config.hf_config = hf
        self.server_args = Mock(
            model_path="model",
            revision=None,
            enable_cache_report=False,
            tool_call_parser=None,
            reasoning_parser=None,
            stream_response_default_include_usage=False,
            default_chat_template_kwargs=None,
            return_input_ids=False,
            return_output_ids=False,
            incremental_streaming_output=False,
            grammar_backend="xgrammar",
            tokenizer_metrics_allowed_custom_labels=None,
        )
        self.model_path = "model"
        self.served_model_name = "x"
        self.lora_registry = None
        self._config_overrides = {}
        self.chat_template_name = "llama-3"
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2, 3]
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1
        self.tokenizer.response_template = None
        self.tokenizer.init_kwargs = {}
        self.num_reserved_tokens = 0
        self.generate_request = Mock()
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    def config_value(self, name):
        if name in self._config_overrides:
            return self._config_overrides[name]
        return getattr(self.server_args, name)


class FakeTemplateManager:
    chat_template_name = "llama-3"
    jinja_template_content_format = None
    completion_template_name = None
    reasoning_config = None
    force_reasoning = False
    jinja_template_may_reorder_tool_results = False
    python_chat_template = None


def _publish():
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")


def _engine_chunks(deltas, log, sent):
    """Cumulative-text engine outputs, as the engine produces them.

    Before handing out a piece, records how many frames the server had sent
    so far, so a test can tell which frames each piece produced.
    """

    async def gen():
        text = ""
        for i, delta in enumerate(deltas):
            log.append(len(sent))
            text += delta
            last = i == len(deltas) - 1
            yield {
                "text": text,
                "meta_info": {
                    "id": "rid",
                    "prompt_tokens": 5,
                    "completion_tokens": i + 1,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None} if last else None,
                },
                "index": 0,
            }
        log.append(len(sent))

    return gen()


def run_chat(parser_name, deltas, tools, tool_choice="auto"):
    """Returns (frames, marks): frames = parsed `data:` payloads in order,
    marks[i] = number of frames sent before engine piece i was requested
    (one extra entry for the end of the engine stream)."""
    _publish()
    tm = FakeTokenizerManager()
    chat = OpenAIServingChat(tm, FakeTemplateManager())
    chat.tool_call_parser = parser_name
    request = ChatCompletionRequest(
        model="x",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        tool_choice=tool_choice,
        stream=True,
    )
    raw = Mock(spec=Request)
    raw.headers = {}
    frames, marks = [], []
    tm.generate_request = Mock(return_value=_engine_chunks(deltas, marks, frames))
    adapted = GenerateReqInput(text="hi", sampling_params={}, stream=True)

    async def collect():
        async for line in chat._generate_chat_stream(adapted, request, raw):
            if line.startswith("data: ") and "[DONE]" not in line:
                frames.append(json.loads(line[len("data: "):]))

    asyncio.run(collect())
    reset_context()
    return frames, marks


def run_responses(parser_name, deltas, tools, tool_choice="auto"):
    """Same as run_chat for the Responses API; frames are the event payloads."""
    _publish()
    tm = FakeTokenizerManager()
    serving = OpenAIServingResponses(tm, FakeTemplateManager())
    serving.tool_call_parser = parser_name
    request = ResponsesRequest(
        model="x", input="hi", stream=True, store=False, tools=tools,
        tool_choice=tool_choice,
    )
    frames, marks = [], []

    async def collect():
        async for chunk in serving.responses_stream_generator_non_harmony(
            request,
            sampling_params={},
            result_generator=_engine_chunks(deltas, marks, frames),
            model_name="x",
            tokenizer=Mock(),
            request_metadata=RequestResponseMetadata(request_id=request.request_id),
            require_reasoning=False,
        ):
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    frames.append(json.loads(line[len("data: "):]))

    asyncio.run(collect())
    reset_context()
    return frames, marks
