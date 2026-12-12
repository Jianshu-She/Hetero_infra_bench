# SPDX-License-Identifier: Apache-2.0
"""Hidden check: two-stage ("flash") late-interaction scoring must release the
cached queries and stop its engine requests when the request fails or is
cancelled.

The real handler `ServingScores.flash_late_interaction` is driven end to end
against a small in-memory stand-in for the engine. No model, no network, no
GPU. Only the three engine calls named in the task text are available on the
stand-in: `encode`, `abort` and `collective_rpc`.
"""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from vllm.entrypoints.pooling.scoring import serving as scoring_serving
from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.entrypoints.pooling.types import PoolingEngineInput, PoolingServeContext
from vllm.exceptions import GenerationError
from vllm.inputs import tokens_input
from vllm.outputs import PoolingOutput, PoolingRequestOutput, RequestError
from vllm.pooling_params import PoolingParams

RELEASE = "release_late_interaction_query_cache"
TIMEOUT_NAME = "_LATE_INTERACTION_CLEANUP_TIMEOUT_SECONDS"
# Upper limit for anything that should be "prompt". Far above what a correct
# solution needs (milliseconds), so a loaded machine does not matter.
PROMPT = 10.0


async def _ok(engine):
    return "ok"


async def _hang(engine):
    await asyncio.Event().wait()


async def _fail(engine):
    return "fail"


def _fail_when_started(n_streams):
    """Fail only after `n_streams` streams of the current stage are running."""

    async def behaviour(engine):
        while len(engine.open_streams) < n_streams:
            await asyncio.sleep(0)
        return "fail"

    return behaviour


class FakeEngine:
    """Stand-in for the engine: per-request result streams, a query cache,
    `abort` and the cache-release call.

    - `running`: request ids the engine is still working on. A request leaves
      this set when it finishes by itself or when `abort` names it. Closing or
      cancelling the result stream does NOT remove it (a real request can
      already be queued in the engine at that moment).
    - `open_streams`: result streams (the async generators returned by
      `encode`) that have started and are still working: they have neither
      produced their final output nor been closed or cancelled.
    - `cache`: query key -> remaining uses.
    """

    def __init__(self, plan=None):
        self.plan = plan or {}
        self.running: set[str] = set()
        self.open_streams: set[str] = set()
        self.cache: dict[str, int] = {}
        self.kinds: dict[str, str] = {}
        self.counts = {"query": 0, "doc": 0}
        self.abort_calls: list[tuple[list[str], set[str]]] = []
        self.release_calls: list[tuple[list[str], set[str]]] = []
        self.abort_entered = asyncio.Event()
        self.release_entered = asyncio.Event()
        self.abort_gate: asyncio.Event | None = None
        self.release_gate: asyncio.Event | None = None
        self.abort_error: Exception | None = None
        self.release_error: Exception | None = None
        self.doc_done: dict[int, asyncio.Event] = {}

    # -- the three calls the serving code may use -------------------------

    def encode(
        self,
        prompt,
        pooling_params,
        request_id,
        lora_request=None,
        trace_headers=None,
        priority=0,
        **kwargs,
    ):
        params = pooling_params.late_interaction_params
        assert params is not None, "request without late-interaction parameters"
        kind = "query" if params.mode == "cache_query" else "doc"
        index = self.counts[kind]
        self.counts[kind] += 1
        self.kinds[request_id] = kind
        return self._stream(request_id, kind, index, params)

    async def _stream(self, request_id, kind, index, params):
        self.open_streams.add(request_id)
        self.running.add(request_id)
        try:
            outcome = await self.plan.get((kind, index), _ok)(self)
            error = None
            score = 0.0
            if outcome == "fail":
                error = RequestError("failed", "scoring failed")
            elif kind == "query":
                self.cache[params.query_key] = params.query_uses
            elif params.query_key not in self.cache:
                error = RequestError("failed", "query cache miss")
            else:
                score = float(index + 1)
                left = self.cache[params.query_key] - 1
                if left <= 0:
                    del self.cache[params.query_key]
                else:
                    self.cache[params.query_key] = left
            self.running.discard(request_id)
            # The final output is ready: from here on the stream does no work.
            self.open_streams.discard(request_id)
            if kind == "doc":
                self.doc_done.setdefault(index, asyncio.Event()).set()
            data = torch.empty(0) if error else torch.tensor(score)
            yield PoolingRequestOutput(
                request_id, PoolingOutput(data), [1], 0, True, error=error
            )
        finally:
            self.open_streams.discard(request_id)

    async def abort(self, request_id, *args, **kwargs):
        ids = [request_id] if isinstance(request_id, str) else list(request_id)
        self.abort_calls.append((ids, set(self.open_streams)))
        self.abort_entered.set()
        if self.abort_gate is not None:
            await self.abort_gate.wait()
        if self.abort_error is not None:
            raise self.abort_error
        self.running.difference_update(ids)

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        assert method == RELEASE, f"unexpected engine call {method!r}"
        keys = list(args[0])
        self.release_calls.append(
            (keys, {r for r in self.running if self.kinds.get(r) == "doc"})
        )
        self.release_entered.set()
        if self.release_gate is not None:
            async with asyncio.timeout(timeout):
                await self.release_gate.wait()
        if self.release_error is not None:
            raise self.release_error
        for key in keys:
            self.cache.pop(key, None)
        return [None]

    # -- helpers for the tests -------------------------------------------

    def gate(self, stage):
        gate = asyncio.Event()
        if stage == "abort":
            self.abort_gate = gate
            return gate, self.abort_entered
        self.release_gate = gate
        return gate, self.release_entered

    def open_all(self):
        for gate in (self.abort_gate, self.release_gate):
            if gate is not None:
                gate.set()

    def assert_everything_released(self):
        assert not self.running, f"engine requests still running: {self.running}"
        assert not self.cache, f"cached queries not released: {self.cache}"
        assert not self.open_streams

    def assert_streams_closed_before_abort(self):
        assert self.abort_calls, "abort was never called"
        for _, still_open in self.abort_calls:
            assert not still_open, (
                f"abort was called while result streams were still open: {still_open}"
            )


def _engine_input(token):
    return PoolingEngineInput(
        prompts=tokens_input(prompt_token_ids=[token]),
        params=PoolingParams(task="token_embed"),
        lora_requests=None,
        priorities=0,
    )


def _make(engine, n_queries, n_docs):
    ctx = PoolingServeContext(
        request=Mock(),
        model_name="model",
        request_id="score-test",
        pooling_params=PoolingParams(task="token_embed"),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
        engine_inputs=[_engine_input(i + 1) for i in range(n_queries + n_docs)],
        n_queries=n_queries,
    )
    serving = object.__new__(ServingScores)
    serving.engine_client = engine
    serving.io_processor = Mock()
    # No pooler defaults to merge into the request parameters.
    serving.model_config = Mock(pooler_config=None)
    serving.request_logger = None
    serving._init_ctx = AsyncMock(return_value=ctx)
    serving._preprocessing = AsyncMock()

    async def postprocessing(io_processor, c):
        return ("response", c)

    serving._postprocessing_async = postprocessing
    return serving, ctx


async def _until(predicate, limit=PROMPT):
    loop = asyncio.get_running_loop()
    end = loop.time() + limit
    while not predicate():
        if loop.time() > end:
            return False
        await asyncio.sleep(0.005)
    return True


async def _finish(handler, engine, limit=PROMPT):
    """Wait for the handler; on failure make sure nothing is left blocked."""
    done, _ = await asyncio.wait({handler}, timeout=limit)
    return handler in done


async def _tidy(handler, engine):
    engine.open_all()
    if not handler.done():
        handler.cancel()
    await asyncio.gather(handler, return_exceptions=True)
    for _ in range(20):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Behaviour that already works on the starting code and must keep working
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("n_queries", "n_docs"), [(1, 3), (2, 2), (1, 1)])
async def test_scores_are_returned_in_document_order(n_queries, n_docs):
    def wait_for_next(index):
        async def behaviour(engine):
            await engine.doc_done.setdefault(index + 1, asyncio.Event()).wait()
            return "ok"

        return behaviour

    # Documents finish in reverse order; results must still be in input order.
    plan = {("doc", i): wait_for_next(i) for i in range(n_docs - 1)}
    engine = FakeEngine(plan)
    serving, ctx = _make(engine, n_queries, n_docs)

    result = await asyncio.wait_for(serving.flash_late_interaction(), PROMPT)

    assert result == ("response", ctx)
    assert ctx.late_interaction_doc_keys is not None
    assert len(ctx.late_interaction_doc_keys) == n_docs
    assert [r.request_id for r in ctx.final_res_batch] == (
        ctx.late_interaction_doc_keys
    )
    assert [float(r.outputs.data) for r in ctx.final_res_batch] == [
        float(i + 1) for i in range(n_docs)
    ]
    assert ctx.query_final_res_batch is not None
    assert [r.request_id for r in ctx.query_final_res_batch] == (
        ctx.late_interaction_query_keys
    )
    engine.assert_everything_released()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_stage", ["query", "doc"])
async def test_single_failed_request_is_cleaned_up(failed_stage):
    engine = FakeEngine({(failed_stage, 0): _fail})
    serving, ctx = _make(engine, 1, 1)

    with pytest.raises(GenerationError, match="scoring failed"):
        await asyncio.wait_for(serving.flash_late_interaction(), PROMPT)
    await _until(lambda: bool(engine.release_calls), 1.0)

    assert engine.release_calls, "cached queries were not released"
    for keys, running_docs in engine.release_calls:
        assert keys == ctx.late_interaction_query_keys
        assert not running_docs, "queries released while documents still ran"
    aborted = {i for ids, _ in engine.abort_calls for i in ids}
    assert set(ctx.late_interaction_query_keys) <= aborted
    assert set(ctx.late_interaction_doc_keys or []) <= aborted
    engine.assert_everything_released()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken_call", ["abort", "release"])
async def test_cleanup_error_does_not_replace_the_request_error(broken_call):
    engine = FakeEngine({("doc", 0): _fail})
    if broken_call == "abort":
        engine.abort_error = RuntimeError("abort failed")
    else:
        engine.release_error = RuntimeError("release failed")
    serving, _ = _make(engine, 1, 2)

    with pytest.raises(GenerationError, match="scoring failed"):
        await asyncio.wait_for(serving.flash_late_interaction(), PROMPT)
    await _until(lambda: bool(engine.release_calls), 1.0)

    # The release is attempted even when abort raised.
    assert engine.abort_calls
    assert engine.release_calls


# ---------------------------------------------------------------------------
# The reported problems
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_stage", ["query", "doc"])
async def test_failure_stops_the_other_streams_before_abort(failed_stage):
    """One request of a stage fails while the others are still pending."""
    if failed_stage == "query":
        n_queries, n_docs = 3, 3
        plan = {
            ("query", 0): _hang,
            ("query", 1): _fail_when_started(3),
            ("query", 2): _hang,
        }
    else:
        n_queries, n_docs = 1, 3
        plan = {
            ("doc", 0): _hang,
            ("doc", 1): _fail_when_started(3),
            ("doc", 2): _hang,
        }
    engine = FakeEngine(plan)
    serving, _ = _make(engine, n_queries, n_docs)
    handler = asyncio.create_task(serving.flash_late_interaction())
    try:
        assert await _finish(handler, engine), "handler did not return"
        with pytest.raises(GenerationError, match="scoring failed"):
            handler.result()
        engine.assert_streams_closed_before_abort()
        engine.assert_everything_released()
    finally:
        await _tidy(handler, engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["query", "doc"])
async def test_cancellation_stops_streams_then_aborts_and_releases(stage):
    """The client goes away while a stage is waiting for the engine."""
    n_queries, n_docs = (3, 3) if stage == "query" else (1, 3)
    engine = FakeEngine({(stage, i): _hang for i in range(3)})
    serving, _ = _make(engine, n_queries, n_docs)
    handler = asyncio.create_task(serving.flash_late_interaction())
    try:
        expected = 3 if stage == "query" else 1 + 3
        assert await _until(lambda: len(engine.kinds) == expected)
        assert await _until(lambda: len(engine.open_streams) == 3)
        handler.cancel()
        assert await _finish(handler, engine), "handler did not return"
        assert handler.cancelled()
        engine.assert_streams_closed_before_abort()
        engine.assert_everything_released()
    finally:
        await _tidy(handler, engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_call", ["abort", "release"])
async def test_repeated_cancellation_does_not_interrupt_cleanup(blocked_call):
    """Cancellation arrives again while cleanup is waiting for the engine."""
    engine = FakeEngine({("doc", i): _hang for i in range(2)})
    gate, entered = engine.gate(blocked_call)
    serving, _ = _make(engine, 1, 2)
    handler = asyncio.create_task(serving.flash_late_interaction())
    try:
        assert await _until(lambda: len(engine.open_streams) == 2)
        handler.cancel()
        await asyncio.wait_for(entered.wait(), PROMPT)
        for _ in range(3):
            handler.cancel()
            await asyncio.sleep(0.01)
        assert not handler.done(), "handler returned before cleanup finished"
        gate.set()
        assert await _finish(handler, engine), "handler did not return"
        assert handler.cancelled()
        engine.assert_everything_released()
    finally:
        await _tidy(handler, engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_call", ["abort", "release"])
async def test_cancellation_during_cleanup_after_a_request_error(blocked_call):
    """A request fails, cleanup starts, then the client goes away."""
    # Document 1 never finishes by itself, so only `abort` can stop it.
    engine = FakeEngine({("doc", 0): _fail_when_started(2), ("doc", 1): _hang})
    gate, entered = engine.gate(blocked_call)
    serving, _ = _make(engine, 1, 2)
    handler = asyncio.create_task(serving.flash_late_interaction())
    try:
        await asyncio.wait_for(entered.wait(), PROMPT)
        handler.cancel()
        await asyncio.sleep(0.01)
        assert not handler.done(), "handler returned before cleanup finished"
        gate.set()
        assert await _finish(handler, engine), "handler did not return"
        # Cleanup completed and the cancellation was not swallowed.
        assert handler.cancelled()
        engine.assert_everything_released()
    finally:
        await _tidy(handler, engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_call", ["abort", "release"])
async def test_stalled_cleanup_does_not_block_the_handler_for_ever(
    stalled_call, monkeypatch
):
    """The engine never answers the cleanup call: the wait has a time limit."""
    monkeypatch.setattr(scoring_serving, TIMEOUT_NAME, 0.3, raising=False)
    engine = FakeEngine({("doc", 0): _fail})
    engine.gate(stalled_call)  # never opened before the handler returns
    serving, _ = _make(engine, 1, 2)
    handler = asyncio.create_task(serving.flash_late_interaction())
    try:
        assert await _finish(handler, engine), (
            "handler still waiting for cleanup long after the time limit"
        )
        # The caller sees the request's own error, not the cleanup timeout.
        with pytest.raises(GenerationError, match="scoring failed"):
            handler.result()
        if stalled_call == "abort":
            assert await _until(lambda: bool(engine.release_calls)), (
                "release was not attempted after abort ran out of time"
            )
    finally:
        await _tidy(handler, engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_call", ["abort", "release"])
async def test_stalled_cleanup_has_one_time_limit_under_repeated_cancellation(
    stalled_call, monkeypatch
):
    """Cancellation every few milliseconds neither cuts the wait short nor
    restarts the time limit."""
    limit = 0.5
    monkeypatch.setattr(scoring_serving, TIMEOUT_NAME, limit, raising=False)
    engine = FakeEngine({("doc", 0): _fail})
    _, entered = engine.gate(stalled_call)
    serving, _ = _make(engine, 1, 2)
    loop = asyncio.get_running_loop()
    handler = asyncio.create_task(serving.flash_late_interaction())

    async def keep_cancelling():
        while not handler.done():
            handler.cancel()
            await asyncio.sleep(0.01)

    canceller = None
    try:
        await asyncio.wait_for(entered.wait(), PROMPT)
        start = loop.time()
        canceller = asyncio.create_task(keep_cancelling())
        assert await _finish(handler, engine), (
            "handler still waiting for cleanup long after the time limit"
        )
        waited = loop.time() - start
        assert handler.cancelled()
        assert waited >= 0.4 * limit, (
            f"cancellation ended the wait for cleanup after {waited:.3f}s"
        )
    finally:
        if canceller is not None:
            canceller.cancel()
            await asyncio.gather(canceller, return_exceptions=True)
        await _tidy(handler, engine)
