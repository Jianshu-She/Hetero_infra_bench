"""Shared stand-ins for the hidden check. No engine process, no model, no GPU."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor

WAIT = 5.0  # generous upper bound in seconds; nothing here needs real time


def sampling_params() -> SamplingParams:
    return SamplingParams(
        detokenize=False, output_kind=RequestOutputKind.DELTA, max_tokens=8
    )


def make_core_request(
    request_id: str,
    token_ids: list[int],
    *,
    resumable: bool = False,
    external_req_id: str | None = None,
    params: SamplingParams | None = None,
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(token_ids),
        mm_features=None,
        sampling_params=params or sampling_params(),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
        external_req_id=external_req_id,
    )


class FakeInputProcessor:
    """Turns a token prompt into an EngineCoreRequest; nothing is tokenized."""

    assign_request_id = staticmethod(InputProcessor.assign_request_id)

    def process_inputs(
        self, request_id, prompt, params, supported_tasks=None, resumable=False, **_
    ):
        return make_core_request(
            request_id,
            prompt["prompt_token_ids"],
            resumable=resumable,
            params=params,
        )


class FakeEngine:
    """Stands in for the engine client of AsyncLLM and models what the real
    engine process does with what it is sent:

    * an ADD for an id it does not know creates a session for that id
      (this is what happens when a chunk arrives after the engine has
      already ended the session);
    * a non-resumable ADD for a known session is the end-of-stream marker
      and closes it;
    * an ABORT removes the session;
    * ``end_session`` is the engine ending a session by itself (it aborted
      it or hit an error) and reporting that to the frontend.
    """

    def __init__(self, yield_on_send: bool):
        self.resources = SimpleNamespace(engine_dead=False)
        self.yield_on_send = yield_on_send
        self.live: set[str] = set()
        self.log: list[tuple] = []
        self._out: asyncio.Queue[EngineCoreOutputs] = asyncio.Queue()

    # --- interface used by AsyncLLM -------------------------------------
    async def get_supported_tasks_async(self):
        return ("generate",)

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        rid = request.request_id
        self.log.append(("add", rid, request.resumable))
        if rid in self.live and not request.resumable:
            self.live.discard(rid)
        else:
            self.live.add(rid)
        if self.yield_on_send:
            await asyncio.sleep(0)

    async def abort_requests_async(self, request_ids) -> None:
        ids = list(request_ids)
        self.log.append(("abort", ids))
        self.live.difference_update(ids)
        if self.yield_on_send:
            await asyncio.sleep(0)

    async def get_output_async(self) -> EngineCoreOutputs:
        return await self._out.get()

    def shutdown(self, timeout=None) -> None:
        pass

    # --- driven by the tests --------------------------------------------
    def emit(self, request_id: str, token_ids, finish_reason=None) -> None:
        self._out.put_nowait(
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request_id=request_id,
                        new_token_ids=list(token_ids),
                        finish_reason=finish_reason,
                    )
                ]
            )
        )

    def end_session(self, request_id: str, finish_reason: FinishReason) -> None:
        self.live.discard(request_id)
        self._out.put_nowait(
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request_id=request_id,
                        new_token_ids=[],
                        finish_reason=finish_reason,
                    )
                ],
                finished_requests={request_id},
            )
        )

    def adds(self) -> list[tuple]:
        return [e for e in self.log if e[0] == "add"]

    def aborted_ids(self) -> list[str]:
        return [rid for e in self.log if e[0] == "abort" for rid in e[1]]


def make_async_llm(engine: FakeEngine) -> AsyncLLM:
    """AsyncLLM without its constructor (which would start an engine), wired
    to a real OutputProcessor and the fake engine. The real output-handler
    loop of AsyncLLM is used."""
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False)
    )
    llm.model_config = MagicMock()
    llm.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=None, max_num_queued_tokens=None
    )
    llm.observability_config = SimpleNamespace(otlp_traces_endpoint=None)
    llm.log_requests = False
    llm.log_stats = False
    llm.logger_manager = None
    llm.admission_stats = None
    llm.renderer = SimpleNamespace(
        mm_processor_cache=None,
        stat_mm_cache=lambda: None,
        tokenizer=None,
        shutdown=lambda *a, **k: None,
    )
    llm.input_processor = FakeInputProcessor()
    llm.output_processor = OutputProcessor(None, log_stats=False)
    llm.engine_core = engine
    llm.output_handler = None
    return llm


def chunk(*token_ids: int) -> StreamingInput:
    return StreamingInput(prompt={"type": "token", "prompt_token_ids": list(token_ids)})


async def wait_until(predicate, what: str, timeout: float = WAIT) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for: {what}")
        await asyncio.sleep(0.005)


async def settle() -> None:
    """Let every task that is ready to run do so."""
    for _ in range(50):
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)
    for _ in range(50):
        await asyncio.sleep(0)


def stop_background(llm: AsyncLLM) -> None:
    if llm.output_handler is not None:
        llm.output_handler.cancel()
