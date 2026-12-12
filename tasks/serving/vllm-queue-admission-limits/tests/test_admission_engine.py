"""Admission limits enforced by the engine client in the API process.

The tests drive the real AsyncLLM.add_request / generate / abort and the real
OutputProcessor. Only the engine process is replaced by a small fake.
"""

import asyncio

import pytest

from _helpers import (
    exc_class,
    finish,
    first_token,
    internal_ids,
    make_llm,
    make_request,
    submit,
    submit_text,
    unfinished,
)
from vllm.engine.protocol import EngineClient

# ---------------------------------------------------------------------------
# Existing behaviour that must stay
# ---------------------------------------------------------------------------


async def test_without_limits_everything_is_admitted():
    llm = make_llm()
    for i in range(40):
        await submit(llm, f"req{i}", prompt_len=500)
    await submit(llm, "many", n=6)
    assert unfinished(llm) == 46
    assert len(llm.engine_core.added) == 46


async def test_without_limits_requests_finish_normally():
    llm = make_llm()
    await submit(llm, "a")
    await submit(llm, "b")
    finish(llm, internal_ids(llm, "a")[0])
    assert unfinished(llm) == 1
    await llm.abort("b")
    assert unfinished(llm) == 0


# ---------------------------------------------------------------------------
# Limit on the number of unfinished requests
# ---------------------------------------------------------------------------


async def test_request_limit_rejects_the_request_over_the_limit():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=3)
    for i in range(3):
        await submit(llm, f"req{i}")
    with pytest.raises(overflow):
        await submit(llm, "one-too-many")
    # The rejected request left nothing behind and never reached the engine.
    assert unfinished(llm) == 3
    assert len(llm.engine_core.added) == 3
    assert internal_ids(llm, "one-too-many") == []


async def test_request_limit_counts_running_requests_too():
    """A request that already produces tokens still occupies its place."""
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=2)
    await submit(llm, "a")
    await submit(llm, "b")
    first_token(llm, internal_ids(llm, "a")[0])
    first_token(llm, internal_ids(llm, "b")[0])
    with pytest.raises(overflow):
        await submit(llm, "c")


async def test_place_is_free_again_after_finish_and_after_abort():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=2)
    await submit(llm, "a")
    await submit(llm, "b")
    with pytest.raises(overflow):
        await submit(llm, "c")

    finish(llm, internal_ids(llm, "a")[0])
    await submit(llm, "d")
    with pytest.raises(overflow):
        await submit(llm, "e")

    await llm.abort("b")
    await submit(llm, "f")
    with pytest.raises(overflow):
        await submit(llm, "g")
    assert unfinished(llm) == 2


async def test_request_with_n_results_counts_n_times():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=4)
    await submit(llm, "three", n=3)
    assert unfinished(llm) == 3

    # 3 + 2 > 4: refused as a whole, none of its parts is registered or sent.
    with pytest.raises(overflow):
        await submit(llm, "two", n=2)
    assert unfinished(llm) == 3
    assert len(llm.engine_core.added) == 3

    # 3 + 1 == 4 still fits.
    await submit(llm, "one")
    assert unfinished(llm) == 4
    with pytest.raises(overflow):
        await submit(llm, "another")


@pytest.mark.parametrize("n, fits", [(3, True), (4, False), (7, False)])
async def test_request_with_n_results_on_an_empty_server(n, fits):
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=3)
    if fits:
        await submit(llm, "multi", n=n)
        assert unfinished(llm) == n
    else:
        with pytest.raises(overflow):
            await submit(llm, "multi", n=n)
        assert unfinished(llm) == 0
        assert llm.engine_core.added == []


async def test_request_limit_zero_rejects_everything():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=0)
    with pytest.raises(overflow):
        await submit(llm, "a")
    assert unfinished(llm) == 0


async def test_pooling_request_counts_as_one():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=2)
    await submit(llm, "p1", pooling=True)
    await submit(llm, "p2", pooling=True)
    with pytest.raises(overflow):
        await submit(llm, "p3", pooling=True)
    assert unfinished(llm) == 2


async def test_concurrent_requests_cannot_take_the_same_place():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=5)
    results = await asyncio.gather(
        *(submit(llm, f"req{i}") for i in range(20)), return_exceptions=True
    )
    rejected = [r for r in results if isinstance(r, overflow)]
    unexpected = [
        r for r in results if isinstance(r, BaseException) and r not in rejected
    ]
    assert unexpected == []
    assert len(rejected) == 15
    assert unfinished(llm) == 5
    assert len(llm.engine_core.added) == 5


async def test_concurrent_requests_that_still_need_tokenizing():
    """The usual server path: the prompt is tokenized (other tasks run in the
    meantime) before the request is registered."""
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=4)
    await submit_text(llm, "first", "one two three")
    results = await asyncio.gather(
        *(submit_text(llm, f"req{i}", "a b c d") for i in range(12)),
        return_exceptions=True,
    )
    rejected = [r for r in results if isinstance(r, overflow)]
    unexpected = [
        r for r in results if isinstance(r, BaseException) and r not in rejected
    ]
    assert unexpected == []
    assert len(rejected) == 9
    assert unfinished(llm) == 4
    assert len(llm.engine_core.added) == 4


async def test_text_prompts_without_limits_are_all_admitted():
    llm = make_llm()
    results = await asyncio.gather(
        *(submit_text(llm, f"req{i}", "a b c d") for i in range(12))
    )
    assert len(results) == 12
    assert unfinished(llm) == 12


async def test_token_limit_with_text_prompts():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=6)
    await submit_text(llm, "a", "one two three")
    await submit_text(llm, "b", "one two three")
    with pytest.raises(too_many_tokens):
        await submit_text(llm, "c", "one")
    assert unfinished(llm) == 2


# ---------------------------------------------------------------------------
# Limit on prompt tokens that still wait to be processed
# ---------------------------------------------------------------------------


async def test_token_limit_rejects_when_waiting_prompt_tokens_reach_it():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=60)  # 0 waiting before it
    await submit(llm, "b", prompt_len=60)  # 60 waiting before it
    # 120 waiting now: refused, however short the new prompt is.
    with pytest.raises(too_many_tokens):
        await submit(llm, "c", prompt_len=1)
    assert unfinished(llm) == 2
    assert len(llm.engine_core.added) == 2


async def test_token_limit_ignores_the_new_requests_own_prompt():
    llm = make_llm(max_num_queued_tokens=100)
    # Nothing is waiting, so even a prompt longer than the limit is admitted.
    await submit(llm, "long", prompt_len=500)
    assert unfinished(llm) == 1


async def test_token_limit_is_reached_at_exactly_the_limit():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=99)
    await submit(llm, "b", prompt_len=1)
    with pytest.raises(too_many_tokens):
        await submit(llm, "c", prompt_len=1)


async def test_token_limit_counts_only_prompts_not_yet_processed():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=70)
    await submit(llm, "b", prompt_len=50)
    with pytest.raises(too_many_tokens):
        await submit(llm, "c", prompt_len=10)

    # "a" produced its first token: its 70 prompt tokens no longer wait.
    first_token(llm, internal_ids(llm, "a")[0])
    await submit(llm, "d", prompt_len=10)  # 50 waiting before it
    await submit(llm, "e", prompt_len=45)  # 60 waiting before it
    with pytest.raises(too_many_tokens):  # 105 waiting
        await submit(llm, "f", prompt_len=10)

    # Finishing or aborting a waiting request removes its tokens as well.
    await llm.abort("e")
    await submit(llm, "g", prompt_len=10)  # 60 waiting before it
    assert unfinished(llm) == 4  # a (running), b, d, g


async def test_token_limit_zero_rejects_everything():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=0)
    with pytest.raises(too_many_tokens):
        await submit(llm, "a", prompt_len=1)
    assert unfinished(llm) == 0


async def test_token_limit_alone_does_not_limit_the_number_of_requests():
    llm = make_llm(max_num_queued_tokens=1000)
    for i in range(30):
        await submit(llm, f"req{i}", prompt_len=10)
        first_token(llm, internal_ids(llm, f"req{i}")[0])
    assert unfinished(llm) == 30


# ---------------------------------------------------------------------------
# Both limits together
# ---------------------------------------------------------------------------


async def test_both_limits_each_one_applies():
    overflow = exc_class("QueueOverflowError")
    too_many_tokens = exc_class("MaxQueuedTokensError")

    llm = make_llm(max_num_queued_reqs=10, max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=100)
    with pytest.raises(too_many_tokens):
        await submit(llm, "b")

    llm = make_llm(max_num_queued_reqs=2, max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=10)
    await submit(llm, "b", prompt_len=10)
    with pytest.raises(overflow):
        await submit(llm, "c")


async def test_request_limit_is_reported_when_both_are_exceeded():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=2, max_num_queued_tokens=100)
    await submit(llm, "a", prompt_len=10)
    await submit(llm, "b", prompt_len=200)
    with pytest.raises(overflow):
        await submit(llm, "c")


# ---------------------------------------------------------------------------
# check_admission(): the question "would this request be admitted now?"
# ---------------------------------------------------------------------------


async def test_check_admission_reflects_the_current_load():
    overflow = exc_class("QueueOverflowError")
    llm = make_llm(max_num_queued_reqs=4)
    assert llm.check_admission() is None
    assert llm.check_admission(4) is None
    with pytest.raises(overflow):
        llm.check_admission(5)

    await submit(llm, "a", n=2)
    assert llm.check_admission(n=2, request_id="x") is None
    with pytest.raises(overflow):
        llm.check_admission(n=3, request_id="x")
    # Asking does not reserve anything.
    assert unfinished(llm) == 2
    assert llm.check_admission(2) is None

    await submit(llm, "b", n=2)
    with pytest.raises(overflow):
        llm.check_admission()


async def test_check_admission_token_limit():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=50)
    assert llm.check_admission() is None
    await submit(llm, "a", prompt_len=50)
    with pytest.raises(too_many_tokens):
        llm.check_admission()
    first_token(llm, internal_ids(llm, "a")[0])
    assert llm.check_admission() is None


async def test_check_admission_without_limits_never_rejects():
    llm = make_llm()
    if not hasattr(llm, "check_admission"):
        pytest.fail("AsyncLLM.check_admission does not exist")
    for i in range(10):
        await submit(llm, f"req{i}", prompt_len=1000)
    assert llm.check_admission() is None
    assert llm.check_admission(1000) is None


def test_engine_client_interface_accepts_everything_by_default():
    """Other engine clients need not know about the limits."""
    if not hasattr(EngineClient, "check_admission"):
        pytest.fail("EngineClient.check_admission does not exist")
    assert "check_admission" not in EngineClient.__abstractmethods__
    stand_in = object()
    assert EngineClient.check_admission(stand_in) is None
    assert EngineClient.check_admission(stand_in, 10**6) is None
    assert EngineClient.check_admission(stand_in, n=3, request_id="abc") is None


# ---------------------------------------------------------------------------
# generate(): the rejection reaches the caller unchanged
# ---------------------------------------------------------------------------


async def _consume(llm, request_id, n=1):
    request, params = make_request(request_id, n=n)

    async def collect():
        return [out async for out in llm.generate(request, params, request_id)]

    # If the request is wrongly admitted, generate() waits for engine output
    # that never comes; do not wait long for that.
    return await asyncio.wait_for(collect(), timeout=10)


@pytest.mark.parametrize("n", [1, 2])
async def test_generate_raises_the_rejection_itself(n):
    overflow = exc_class("QueueOverflowError")
    graceful = exc_class("GracefulHTTPError")
    llm = make_llm(max_num_queued_reqs=2)
    await submit(llm, "a")
    await submit(llm, "b")
    with pytest.raises(graceful) as info:
        await _consume(llm, "c", n=n)
    assert type(info.value) is overflow
    assert int(info.value.http_status) == 503
    # Nothing was started, so there is nothing to abort.
    assert unfinished(llm) == 2
    assert llm.engine_core.aborted == []


async def test_generate_token_rejection():
    too_many_tokens = exc_class("MaxQueuedTokensError")
    llm = make_llm(max_num_queued_tokens=10)
    await submit(llm, "a", prompt_len=10)
    with pytest.raises(too_many_tokens):
        await _consume(llm, "b")
    assert unfinished(llm) == 1


@pytest.mark.parametrize("limits", [{}, {"max_num_queued_reqs": 2}])
async def test_generate_still_delivers_outputs_below_the_limit(limits):
    llm = make_llm(**limits)
    request, params = make_request("a")
    stream = llm.generate(request, params, "a")
    task = asyncio.ensure_future(stream.__anext__())
    for _ in range(5):
        await asyncio.sleep(0)
    (internal,) = internal_ids(llm, "a")
    finish(llm, internal)
    out = await asyncio.wait_for(task, timeout=10)
    assert out.finished
    assert out.request_id == "a"
    assert unfinished(llm) == 0
