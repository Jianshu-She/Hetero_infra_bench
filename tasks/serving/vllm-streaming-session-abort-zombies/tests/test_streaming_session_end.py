"""Hidden check, part 1: a streaming-input session must really end when the
engine ends it with an abort or an error, and must leave nothing behind in
the frontend or in the engine.

The frontend objects are real (OutputProcessor, AsyncLLM.generate and its
output-handler loop); only the engine process and the tokenizer are replaced.
"""

import asyncio

import pytest

from vllm.outputs import RequestOutput
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.sampling_params import RequestOutputKind

from _helpers import (
    WAIT,
    FakeEngine,
    chunk,
    make_async_llm,
    make_core_request,
    sampling_params,
    settle,
    stop_background,
    wait_until,
)

END_REASONS = [FinishReason.ABORT, FinishReason.ERROR]


# --------------------------------------------------------------------------
# OutputProcessor on its own
# --------------------------------------------------------------------------
def _processor_with_session(queued_chunk: bool):
    processor = OutputProcessor(None, log_stats=False)
    queue = RequestOutputCollector(RequestOutputKind.DELTA, request_id="s1")
    processor.add_request(
        make_core_request("s1", [1, 2, 3], resumable=True, external_req_id="s1-ext"),
        None,
        queue=queue,
    )
    if queued_chunk:
        processor.add_request(
            make_core_request("s1", [7, 8], resumable=True, external_req_id="s1-ext"),
            None,
        )
    return processor, queue


@pytest.mark.parametrize("queued_chunk", [False, True])
@pytest.mark.parametrize("reason", [FinishReason.STOP, FinishReason.LENGTH])
def test_processor_normal_finish_of_a_chunk_keeps_session_open(reason, queued_chunk):
    """Existing behaviour that must stay: 'stop'/'length' on a session whose
    input is still open only ends the current chunk."""
    processor, queue = _processor_with_session(queued_chunk)
    processor.process_outputs(
        [EngineCoreOutput(request_id="s1", new_token_ids=[4], finish_reason=reason)]
    )
    assert processor.get_num_unfinished_requests() == 1
    assert processor.has_request("s1")
    out = queue.get_nowait()
    assert out is not None
    assert out.finished is False
    assert out.outputs[0].finish_reason == str(reason)


@pytest.mark.parametrize("queued_chunk", [False, True])
@pytest.mark.parametrize("reason", END_REASONS)
def test_processor_abort_or_error_ends_the_session(reason, queued_chunk):
    processor, queue = _processor_with_session(queued_chunk)
    processor.process_outputs(
        [EngineCoreOutput(request_id="s1", new_token_ids=[], finish_reason=reason)]
    )
    out = queue.get_nowait()
    assert out is not None, "no output was delivered for the ended session"
    assert out.outputs[0].finish_reason == str(reason)
    assert out.finished is True, (
        f"finish_reason={reason} on a streaming-input session was reported "
        "with finished=False, so the caller keeps waiting"
    )
    assert not processor.has_request("s1")
    assert processor.get_num_unfinished_requests() == 0

    # A late output for the ended session is ignored.
    processor.process_outputs(
        [EngineCoreOutput(request_id="s1", new_token_ids=[5], finish_reason=None)]
    )
    assert queue.get_nowait() is None
    assert processor.get_num_unfinished_requests() == 0


@pytest.mark.parametrize("reason", END_REASONS)
def test_processor_abort_or_error_on_ordinary_request_unchanged(reason):
    processor = OutputProcessor(None, log_stats=False)
    queue = RequestOutputCollector(RequestOutputKind.DELTA, request_id="r1")
    processor.add_request(
        make_core_request("r1", [1, 2, 3], external_req_id="r1-ext"), None, queue=queue
    )
    processor.process_outputs(
        [EngineCoreOutput(request_id="r1", new_token_ids=[], finish_reason=reason)]
    )
    out = queue.get_nowait()
    assert out is not None and out.finished is True
    assert out.outputs[0].finish_reason == str(reason)
    assert processor.get_num_unfinished_requests() == 0


# --------------------------------------------------------------------------
# AsyncLLM.generate with a streaming input, end to end against a fake engine
# --------------------------------------------------------------------------
class Session:
    """One generate() call with a streaming input, consumed in a task."""

    def __init__(self, llm, input_stream, request_id="sess"):
        self.outputs: list[RequestOutput] = []
        self.task = asyncio.create_task(self._consume(llm, input_stream, request_id))

    async def _consume(self, llm, input_stream, request_id):
        async for out in llm.generate(input_stream, sampling_params(), request_id):
            self.outputs.append(out)

    async def wait_finished(self):
        done, _ = await asyncio.wait({self.task}, timeout=WAIT)
        if not done:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            raise AssertionError(
                "generate() did not finish after the engine ended the session"
            )
        self.task.result()


def _session_id(engine: FakeEngine) -> str:
    ids = {e[1] for e in engine.adds()}
    assert len(ids) == 1, f"one session must use one engine request id, got {ids}"
    return ids.pop()


def _assert_nothing_left(llm, engine: FakeEngine):
    assert llm.output_processor.get_num_unfinished_requests() == 0, (
        "the frontend still tracks a request for the ended session"
    )
    assert not engine.live, (
        "the engine still holds a session that the frontend has given up on; "
        f"messages sent to the engine: {engine.log}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_on_send", [False, True])
async def test_generate_normal_streaming_session(yield_on_send):
    """Existing behaviour that must stay: chunks, then end of input."""
    engine = FakeEngine(yield_on_send)
    llm = make_async_llm(engine)
    gate = asyncio.Event()
    end = asyncio.Event()

    async def inputs():
        yield chunk(1, 2, 3)
        await gate.wait()
        yield chunk(7, 8)
        await end.wait()

    sess = Session(llm, inputs())
    try:
        await wait_until(lambda: len(engine.adds()) == 1, "first chunk sent")
        rid = _session_id(engine)
        engine.emit(rid, [4])
        engine.emit(rid, [5], FinishReason.STOP)
        await wait_until(
            lambda: sum(len(o.outputs[0].token_ids) for o in sess.outputs) == 2,
            "outputs of first chunk",
        )
        assert all(o.finished is False for o in sess.outputs)
        gate.set()
        await wait_until(lambda: len(engine.adds()) == 2, "second chunk sent")
        engine.emit(rid, [6], FinishReason.STOP)
        await wait_until(
            lambda: sum(len(o.outputs[0].token_ids) for o in sess.outputs) == 3,
            "output of second chunk",
        )
        assert not sess.task.done()
        end.set()
        await sess.wait_finished()
        await settle()
        assert [(k, r) for k, _, r in engine.adds()] == [
            ("add", True),
            ("add", True),
            ("add", False),
        ]
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_on_send", [False, True])
async def test_generate_cancelled_by_caller_cleans_up(yield_on_send):
    """Existing behaviour that must stay: the caller goes away mid-session."""
    engine = FakeEngine(yield_on_send)
    llm = make_async_llm(engine)
    never = asyncio.Event()

    async def inputs():
        yield chunk(1, 2, 3)
        await never.wait()
        yield chunk(9)

    sess = Session(llm, inputs())
    try:
        await wait_until(lambda: len(engine.adds()) == 1, "first chunk sent")
        await settle()
        sess.task.cancel()
        await asyncio.gather(sess.task, return_exceptions=True)
        await settle()
        assert len(engine.adds()) == 1
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_on_send", [False, True])
@pytest.mark.parametrize("reason", END_REASONS)
async def test_generate_ends_when_engine_ends_session_while_input_idle(
    reason, yield_on_send
):
    """The engine ends the session while the input stream is waiting for its
    next chunk."""
    engine = FakeEngine(yield_on_send)
    llm = make_async_llm(engine)
    never = asyncio.Event()

    async def inputs():
        yield chunk(1, 2, 3)
        await never.wait()
        yield chunk(9)

    sess = Session(llm, inputs())
    try:
        await wait_until(lambda: len(engine.adds()) == 1, "first chunk sent")
        rid = _session_id(engine)
        engine.emit(rid, [4])
        await wait_until(lambda: len(sess.outputs) == 1, "first output")
        engine.end_session(rid, reason)

        await sess.wait_finished()
        last = sess.outputs[-1]
        assert last.finished is True
        assert last.outputs[0].finish_reason == str(reason)
        await settle()
        assert len(engine.adds()) == 1, (
            f"input was sent for a session that had ended: {engine.log}"
        )
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)


# What the input stream does after the chunk that races with the end of the
# session: stop, wait for ever, or produce more chunks straight away.
TAILS = ["stream_ends", "stream_waits", "more_chunks_at_once"]


def _racing_inputs(gate: asyncio.Event, tail: str):
    never = asyncio.Event()

    async def inputs():
        yield chunk(1, 2, 3)
        await gate.wait()
        yield chunk(7, 8)
        if tail == "stream_waits":
            await never.wait()
        elif tail == "more_chunks_at_once":
            yield chunk(9)
            yield chunk(10)

    return inputs()


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_on_send", [False, True])
@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("reason", END_REASONS)
async def test_chunk_sent_before_frontend_learns_session_ended(
    reason, tail, yield_on_send
):
    """The engine has ended the session, but its report has not been read yet
    when the next chunk goes out. The engine treats that chunk as a new
    session. Once the frontend reads the report, nothing may be left."""
    engine = FakeEngine(yield_on_send)
    llm = make_async_llm(engine)
    gate = asyncio.Event()

    sess = Session(llm, _racing_inputs(gate, tail))
    try:
        await wait_until(lambda: len(engine.adds()) == 1, "first chunk sent")
        rid = _session_id(engine)
        await settle()
        # The input task is woken first, the output handler second.
        gate.set()
        engine.end_session(rid, reason)

        await sess.wait_finished()
        last = sess.outputs[-1]
        assert last.finished is True
        assert last.outputs[0].finish_reason == str(reason)
        await settle()
        assert len(engine.adds()) >= 2, "test did not produce the intended race"
        assert _session_id(engine) == rid
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_on_send", [False, True])
@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("reason", END_REASONS)
async def test_chunk_ready_just_after_frontend_learns_session_ended(
    reason, tail, yield_on_send
):
    """The frontend reads the engine's report first; the input stream has a
    chunk ready in the same moment. Nothing may be left afterwards."""
    engine = FakeEngine(yield_on_send)
    llm = make_async_llm(engine)
    gate = asyncio.Event()

    sess = Session(llm, _racing_inputs(gate, tail))
    try:
        await wait_until(lambda: len(engine.adds()) == 1, "first chunk sent")
        rid = _session_id(engine)
        await settle()
        # The output handler is woken first, the input task second.
        engine.end_session(rid, reason)
        gate.set()

        await sess.wait_finished()
        last = sess.outputs[-1]
        assert last.finished is True
        assert last.outputs[0].finish_reason == str(reason)
        await settle()
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", END_REASONS)
async def test_other_sessions_are_not_disturbed(reason):
    """Ending one session leaves a second, healthy session running."""
    engine = FakeEngine(False)
    llm = make_async_llm(engine)
    never = asyncio.Event()
    end_b = asyncio.Event()

    async def inputs_a():
        yield chunk(1, 2, 3)
        await never.wait()

    async def inputs_b():
        yield chunk(4, 5, 6)
        await end_b.wait()

    a = Session(llm, inputs_a(), "sess-a")
    await wait_until(lambda: len(engine.adds()) == 1, "session a started")
    rid_a = engine.adds()[0][1]
    b = Session(llm, inputs_b(), "sess-b")
    try:
        await wait_until(lambda: len(engine.adds()) == 2, "session b started")
        rid_b = engine.adds()[1][1]
        assert rid_a != rid_b

        engine.end_session(rid_a, reason)
        await a.wait_finished()
        await settle()
        assert not b.task.done()
        assert rid_b in engine.live
        assert rid_b not in engine.aborted_ids()
        assert llm.output_processor.get_num_unfinished_requests() == 1

        engine.emit(rid_b, [7], FinishReason.STOP)
        await wait_until(lambda: len(b.outputs) == 1, "output of session b")
        assert b.outputs[0].finished is False
        end_b.set()
        await b.wait_finished()
        await settle()
        _assert_nothing_left(llm, engine)
    finally:
        stop_background(llm)
