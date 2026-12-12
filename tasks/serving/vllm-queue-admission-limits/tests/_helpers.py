"""Shared helpers for the hidden admission-limit tests.

Nothing here imports a name that only a solution adds at module import time,
so tests that guard existing behaviour still run on the starting code.
"""

import asyncio
import re
import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import vllm.exceptions as vllm_exceptions
from vllm.config.scheduler import SchedulerConfig
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor


def exc_class(name: str) -> type[Exception]:
    """Return vllm.exceptions.<name>, failing the test if it does not exist."""
    cls = getattr(vllm_exceptions, name, None)
    if cls is None:
        pytest.fail(f"vllm.exceptions.{name} does not exist")
    return cls


def make_scheduler_config(**limits) -> SchedulerConfig:
    try:
        return SchedulerConfig(
            runner_type="generate",
            max_model_len=4096,
            is_encoder_decoder=False,
            **limits,
        )
    except (TypeError, ValidationError) as e:
        pytest.fail(f"SchedulerConfig does not accept {sorted(limits)}: {e}")


class FakeEngineCore:
    """Stands in for the client of the engine process."""

    def __init__(self):
        self.resources = SimpleNamespace(engine_dead=False)
        self.added: list[str] = []
        self.aborted: list[str] = []

    async def add_request_async(self, request):
        # Give other tasks a chance to run, as the real socket send does.
        await asyncio.sleep(0)
        self.added.append(request.request_id)

    async def abort_requests_async(self, request_ids):
        self.aborted.extend(request_ids)

    async def get_supported_tasks_async(self):
        await asyncio.sleep(0)
        return ("generate",)

    def shutdown(self, timeout=None):
        pass


class FakeInputProcessor:
    """Stands in for tokenization: a prompt of k words becomes k tokens.

    Like the real one, the asynchronous variant lets other tasks run while
    it works.
    """

    assign_request_id = staticmethod(InputProcessor.assign_request_id)

    def process_inputs(self, request_id, prompt, params, *args, **kwargs):
        text = prompt["prompt"]
        request, _ = make_request(request_id, len(text.split()))
        if isinstance(params, PoolingParams):
            request.sampling_params, request.pooling_params = None, params
        else:
            request.sampling_params = params
        return request

    async def process_inputs_async(self, request_id, prompt, params, *args, **kwargs):
        for _ in range(3):
            await asyncio.sleep(0)
        return self.process_inputs(request_id, prompt, params)


class _RunningHandler:
    """Stands in for the background output task (never finished)."""

    def done(self) -> bool:
        return False

    def cancel(self) -> None:
        pass


class _BareAsyncLLM(AsyncLLM):
    def __del__(self):  # the stand-ins need no cleanup
        pass


def make_llm(**limits) -> AsyncLLM:
    """An AsyncLLM without an engine process, as described in the task text."""
    scheduler_config = make_scheduler_config(**limits)
    llm = AsyncLLM.__new__(_BareAsyncLLM)
    llm.vllm_config = SimpleNamespace(
        scheduler_config=scheduler_config,
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
    )
    llm.scheduler_config = scheduler_config
    llm.model_config = SimpleNamespace(is_encoder_decoder=False)
    llm.log_requests = False
    llm.log_stats = False
    llm.logger_manager = None
    llm.input_processor = FakeInputProcessor()
    llm.output_processor = OutputProcessor(None, log_stats=False)
    llm.engine_core = FakeEngineCore()
    llm.output_handler = _RunningHandler()
    return llm


def make_request(request_id: str, prompt_len: int = 4, n: int = 1, pooling=False):
    if pooling:
        sampling, pool = None, PoolingParams()
    else:
        sampling, pool = SamplingParams(n=n, max_tokens=8, detokenize=False), None
    request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(range(prompt_len)),
        mm_features=None,
        sampling_params=sampling,
        pooling_params=pool,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return request, (pool if pooling else sampling)


async def submit(
    llm: AsyncLLM,
    request_id: str,
    prompt_len: int = 4,
    n: int = 1,
    pooling: bool = False,
):
    request, params = make_request(request_id, prompt_len, n, pooling)
    return await llm.add_request(request_id, request, params)


async def submit_text(llm: AsyncLLM, request_id: str, text: str):
    """Submit a prompt that still has to be tokenized (the usual server path)."""
    params = SamplingParams(max_tokens=8, detokenize=False)
    return await llm.add_request(request_id, {"prompt": text}, params)


def unfinished(llm: AsyncLLM) -> int:
    return llm.output_processor.get_num_unfinished_requests()


def internal_ids(llm: AsyncLLM, request_id: str) -> list[str]:
    """Engine-side ids of the (child) requests created for request_id.

    The engine-side id is the caller's id plus a random suffix; with n > 1
    each child id additionally starts with "<index>_".
    """
    pattern = re.compile(r"^(\d+_)?" + re.escape(request_id) + "-")
    return [i for i in llm.engine_core.added if pattern.match(i)]


def first_token(llm: AsyncLLM, internal_id: str) -> None:
    """The engine reports the first generated token: the prompt is processed."""
    llm.output_processor.process_outputs(
        [EngineCoreOutput(request_id=internal_id, new_token_ids=[7])]
    )


def finish(llm: AsyncLLM, internal_id: str) -> None:
    """The engine reports the last token of the request."""
    llm.output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id=internal_id,
                new_token_ids=[7],
                finish_reason=FinishReason.LENGTH,
            )
        ]
    )
