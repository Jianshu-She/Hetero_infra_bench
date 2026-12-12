"""Refusals as seen by an HTTP client, and the error objects behind them.

The real chat-completions and completions routes, the real endpoint classes
and the server's real exception handlers are used. The engine client is a
stand-in with a fixed number of free places; prompt rendering is a stand-in
too, so no tokenizer or model is needed.
"""

import json
from dataclasses import dataclass, field
from http import HTTPStatus
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from _helpers import exc_class
from vllm.config import MultiModalConfig
from vllm.entrypoints.openai.chat_completion.api_router import (
    router as chat_router,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.completion.api_router import (
    router as completion_router,
)
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.models.serving import (
    BaseModelPath,
    OpenAIServingModels,
)
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.entrypoints.serve.exception_handling.register import (
    init_exception_handler,
)
from vllm.exceptions import VLLMError, VLLMValidationError
from vllm.outputs import CompletionOutput, RequestOutput

MODEL = "stand-in-model"


# ---------------------------------------------------------------------------
# Stand-ins
# ---------------------------------------------------------------------------


@dataclass
class _HFConfig:
    model_type: str = "any"


@dataclass
class _ModelConfig:
    task = "generate"
    runner_type = "generate"
    model = MODEL
    tokenizer = MODEL
    trust_remote_code = False
    tokenizer_mode = "auto"
    max_model_len = 100
    tokenizer_revision = None
    multimodal_config = MultiModalConfig()
    hf_config = _HFConfig()
    hf_text_config = _HFConfig()
    logits_processors: list[str] | None = None
    diff_sampling_param: dict | None = None
    allowed_local_media_path: str = ""
    allowed_media_domains: list[str] | None = None
    encoder_config = None
    generation_config: str = "auto"
    override_generation_config: dict[str, Any] = field(default_factory=dict)
    media_io_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    renderer_num_workers: int = 1
    enable_prompt_embeds: bool = False

    def get_diff_sampling_param(self):
        return self.diff_sampling_param or {}


class _Engine:
    """Engine client stand-in with `free` places.

    check_admission follows the documented interface. generate() produces one
    finished output per call.
    """

    def __init__(self, free: int | None, error: str = "QueueOverflowError"):
        self.free = free
        self.error = error
        self.model_config = _ModelConfig()
        self.input_processor = MagicMock()
        self.renderer = MagicMock()
        self.errored = False
        self.dead_error = RuntimeError("engine dead")
        self.asked: list[int] = []
        self.generate_calls = 0

    def check_admission(self, n: int = 1, request_id: str | None = None) -> None:
        self.asked.append(n)
        if self.free is not None and n > self.free:
            raise exc_class(self.error)()

    def generate(self, prompt, sampling_params, request_id, **kwargs):
        self.generate_calls += 1
        n = getattr(sampling_params, "n", 1) or 1

        async def stream():
            yield RequestOutput(
                request_id=request_id,
                prompt="hello",
                prompt_token_ids=[1, 2, 3],
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=i,
                        text="world",
                        token_ids=[4, 5],
                        cumulative_logprob=None,
                        logprobs=None,
                        finish_reason="stop",
                    )
                    for i in range(n)
                ],
                finished=True,
            )

        return stream()

    async def is_tracing_enabled(self) -> bool:
        return False


class _OnlineRenderer:
    """Prompt rendering stand-in: every prompt becomes three tokens."""

    def __init__(self):
        self.calls = 0

    @staticmethod
    def _engine_input():
        return {"type": "token", "prompt_token_ids": [1, 2, 3], "prompt": "hello"}

    async def render_chat(self, request, **kwargs):
        self.calls += 1
        return [{"role": "user", "content": "hello"}], [self._engine_input()]

    async def render_completion(self, request, **kwargs):
        self.calls += 1
        return [self._engine_input()]


def _client(engine: _Engine) -> TestClient:
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=[BaseModelPath(name=MODEL, model_path=MODEL)],
    )
    online_renderer = _OnlineRenderer()
    app = FastAPI()
    init_exception_handler(app)
    app.include_router(chat_router)
    app.include_router(completion_router)
    app.state.args = SimpleNamespace(log_error_stack=False, sse_keep_alive_interval=0)
    app.state.enable_server_load_tracking = False
    app.state.openai_serving_chat = OpenAIServingChat(
        engine,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        chat_template=None,
        chat_template_content_format="auto",
        request_logger=None,
    )
    app.state.openai_serving_completion = OpenAIServingCompletion(
        engine,
        models,
        online_renderer=online_renderer,
        request_logger=None,
    )
    return TestClient(app, raise_server_exceptions=False)


def _post(client: TestClient, endpoint: str, **extra):
    if endpoint == "chat":
        body = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}]}
        url = "/v1/chat/completions"
    else:
        body = {"model": MODEL, "prompt": "hello"}
        url = "/v1/completions"
    body.update(extra)
    return client.post(url, json=body)


def _assert_refused(response, engine: _Engine):
    assert response.status_code == 503, response.text
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["code"] == 503
    assert error["type"] == "Service Unavailable"
    assert error["message"]
    assert engine.generate_calls == 0


ENDPOINTS = ["chat", "completion"]

# ---------------------------------------------------------------------------
# Existing behaviour that must stay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_request_is_served_when_there_is_room(endpoint):
    engine = _Engine(free=None)
    response = _post(_client(engine), endpoint)
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    text = choice["message"]["content"] if endpoint == "chat" else choice["text"]
    assert text == "world"
    assert engine.generate_calls == 1


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_stream_is_served_when_there_is_room(endpoint):
    engine = _Engine(free=None)
    response = _post(_client(engine), endpoint, stream=True)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in response.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[len("data: ") :]) for ln in lines[:-1]]
    assert all("error" not in chunk for chunk in chunks)
    assert "world" in response.text
    assert engine.generate_calls == 1


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_unknown_model_is_still_a_404(endpoint):
    engine = _Engine(free=None)
    response = _post(_client(engine), endpoint, model="no-such-model")
    assert response.status_code == 404
    assert engine.generate_calls == 0


def test_other_errors_keep_their_mapping():
    response = create_error_response(VLLMValidationError("bad", parameter="top_p"))
    assert response.error.code == 400
    assert response.error.type == "BadRequestError"
    assert response.error.param == "top_p"
    response = create_error_response(RuntimeError("boom"))
    assert response.error.code == 500
    assert response.error.type == "InternalServerError"


# ---------------------------------------------------------------------------
# Refusal before the response starts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("error", ["QueueOverflowError", "MaxQueuedTokensError"])
def test_full_server_answers_503(endpoint, stream, error):
    engine = _Engine(free=0, error=error)
    response = _post(_client(engine), endpoint, stream=stream)
    _assert_refused(response, engine)
    assert response.json()["error"]["message"] == str(exc_class(error)())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_request_for_n_results_needs_n_places(endpoint, stream):
    engine = _Engine(free=2)
    client = _client(engine)

    response = _post(client, endpoint, n=3, stream=stream)
    _assert_refused(response, engine)

    response = _post(client, endpoint, n=2, stream=stream)
    assert response.status_code == 200, response.text
    assert engine.generate_calls == 1

    response = _post(client, endpoint, stream=stream)
    assert response.status_code == 200, response.text
    assert engine.generate_calls == 2


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_endpoint_asks_with_the_number_of_results(endpoint):
    engine = _Engine(free=None)
    client = _client(engine)
    assert _post(client, endpoint).status_code == 200
    assert _post(client, endpoint, n=4).status_code == 200
    assert 1 in engine.asked
    assert 4 in engine.asked


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_unknown_model_is_reported_even_when_full(endpoint):
    """A request that can never succeed is not told to retry elsewhere."""
    engine = _Engine(free=0)
    response = _post(_client(engine), endpoint, model="no-such-model")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# The error classes and their mapping
# ---------------------------------------------------------------------------


def test_graceful_http_error_carries_message_and_status():
    graceful = exc_class("GracefulHTTPError")
    assert issubclass(graceful, VLLMError)
    error = graceful("come back later", HTTPStatus.TOO_MANY_REQUESTS)
    assert error.message == "come back later"
    assert str(error) == "come back later"
    assert error.http_status == HTTPStatus.TOO_MANY_REQUESTS


@pytest.mark.parametrize("name", ["QueueOverflowError", "MaxQueuedTokensError"])
def test_refusal_errors(name):
    graceful = exc_class("GracefulHTTPError")
    error = exc_class(name)()
    assert isinstance(error, graceful)
    assert isinstance(error, VLLMError)
    assert error.http_status == HTTPStatus.SERVICE_UNAVAILABLE
    assert error.message == str(error)
    text = error.message.lower()
    assert "again" in text or "later" in text or "retry" in text


def test_the_two_refusals_are_different_classes():
    overflow = exc_class("QueueOverflowError")
    tokens = exc_class("MaxQueuedTokensError")
    assert not issubclass(overflow, tokens)
    assert not issubclass(tokens, overflow)
    assert overflow().message != tokens().message


@pytest.mark.parametrize("name", ["QueueOverflowError", "MaxQueuedTokensError"])
def test_refusal_maps_to_503_body(name):
    error = exc_class(name)()
    response = create_error_response(error)
    assert response.error.code == 503
    assert response.error.type == "Service Unavailable"
    assert response.error.param is None
    assert response.error.message == error.message


@pytest.mark.parametrize(
    "status", [HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE]
)
def test_any_graceful_error_maps_to_its_own_status(status):
    graceful = exc_class("GracefulHTTPError")
    response = create_error_response(graceful("custom text", status))
    assert response.error.code == status.value
    assert response.error.type == status.phrase
    assert response.error.param is None
    assert response.error.message == "custom text"
