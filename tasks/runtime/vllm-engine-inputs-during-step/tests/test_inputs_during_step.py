"""Hidden check: inputs that reach the engine core while it waits for a step's
model output.

Every test runs the real engine loop (see engine_harness.py) and looks only at
what the loop does to the scheduler and what it puts on its output queue, in
which order relative to the moment the worker's answer is released. No private
name of any particular solution is used.

Timing. Nothing here needs a fast machine:
  - "the engine did X before the answer arrived" is checked by not releasing the
    answer until X has been seen (or PATIENCE_S has passed);
  - "the engine did not do Y before the answer arrived" is checked by giving it
    GRACE_S to do Y by mistake, then comparing positions in the event log;
  - the two tests in which an input arrives from another thread while the engine
    is already waiting deliver it SETTLE_S after the wait began and measure how
    late it really was. An attempt in which this test process itself was too
    slow (later than LATE_S after the wait began; the instruction promises
    half a second)
    proves nothing and is repeated on the next step;
  - the CPU test compares CPU time of the engine thread (not wall time) with a
    bound that is 2.4 times what the reference solution uses.
"""

from __future__ import annotations

import threading
import time

import pytest

from engine_harness import PATIENCE_S, Rig, has

GRACE_S = 0.5
SETTLE_S = 0.05
LATE_S = 0.3
ATTEMPTS = 6

MODES = ["plain", "queued"]


@pytest.fixture(params=MODES)
def rig(request):
    r = Rig(request.param)
    yield r
    r.close()
    assert not r.thread.is_alive(), "engine loop did not stop at the end of the test"


def pause(seconds: float) -> None:
    threading.Event().wait(seconds)


def start_with(rig: Rig, *request_ids: str) -> None:
    """Add requests while the engine is idle and wait until it waits for step 1."""
    for request_id in request_ids:
        rig.add(request_id)
    rig.wait_until_waiting_for(1)
    for request_id in request_ids:
        assert rig.log.find("add", lambda v: v == request_id) is not None


# ---------------------------------------------------------------------------
# Behaviour that already works and must keep working
# ---------------------------------------------------------------------------


def test_steps_and_outputs_without_inputs_during_the_wait(rig: Rig):
    start_with(rig, "r0")
    for step in range(1, 6):
        rig.wait_until_waiting_for(step)
        rig.reply(step)
        rig.wait_output(step)
    outputs = [v for k, v in rig.log.kinds() if k == "output"]
    assert outputs[:5] == [(n, f"out-{n}") for n in range(1, 6)]
    # The outputs are handed to the client in the same order.
    deadline = time.monotonic() + PATIENCE_S
    while len(rig.step_outputs()) < 5 and time.monotonic() < deadline:
        pause(0.01)
    assert rig.step_outputs()[:5] == [(n, f"out-{n}") for n in range(1, 6)]


def test_inputs_between_steps_and_while_idle(rig: Rig):
    # Idle engine: everything is handled at once, in arrival order.
    rig.utility(call_id=7)
    assert rig.log.wait_for("utility") is not None
    rig.add("r0")
    rig.add("r1")
    rig.abort("r1")
    rig.wait_until_waiting_for(1)
    kinds = [(k, v) for k, v in rig.log.kinds() if k in ("utility", "add", "abort")]
    assert kinds[:4] == [
        ("utility", "reset_prefix_cache"),
        ("add", "r0"),
        ("add", "r1"),
        ("abort", ("r1",)),
    ]
    assert rig.utility_results() == [7]
    rig.reply(1)
    rig.wait_output(1)
    assert "r1" not in rig.scheduler.requests and "r0" in rig.scheduler.requests


def test_executor_with_plain_futures_still_works():
    """Not every executor is the multi-process one. With futures that are plain
    `concurrent.futures.Future` objects the loop must work as before."""
    rig = Rig("plain", plain_futures=True)
    try:
        rig.add("r0")
        for step in range(1, 4):
            assert rig.log.wait_for("rpc", lambda n, s=step: n == s) is not None
            assert rig.log.wait_for("grammar", lambda n, s=step: n == s) is not None
            if step == 2:
                rig.add("r1")
                rig.utility(call_id=3)
                pause(0.2)
                assert rig.log.find("utility") is None
            rig.executor.futures[step - 1].set_result(f"out-{step}")
            output = rig.wait_output(step)
            assert rig.log.entries[output][1] == (step, f"out-{step}")
        assert rig.log.wait_for("add", lambda v: v == "r1") is not None
        assert rig.log.wait_for("utility") is not None
        assert rig.log.find("utility") > rig.log.find("output", lambda v: v[0] == 2)
        assert rig.utility_results() == [3]
    finally:
        rig.close()
    assert not rig.thread.is_alive()


def test_waiting_for_a_long_step_does_not_keep_a_cpu_busy(rig: Rig):
    """A step that takes several seconds: the engine thread must not spin for
    the whole time, and an input that arrives late in such a step is not lost."""
    wall = 5.0
    start_with(rig, "r0")
    cpu_before = rig.engine_cpu_seconds()
    pause(wall)
    cpu_used = rig.engine_cpu_seconds() - cpu_before
    assert rig.log.find("output") is None

    rig.add("late")
    rig.abort("r0")
    rig.reply(1)
    rig.wait_output(1)
    assert rig.log.wait_for("add", lambda v: v == "late") is not None
    assert rig.log.wait_for("abort", has("r0")) is not None
    i = rig.log.wait_for("schedule", lambda v: "late" in v[1])
    assert i is not None and rig.log.entries[i][1][1] == ("late",)

    assert cpu_used < 0.48 * wall, (
        f"the engine thread used {cpu_used:.2f} s of CPU while waiting {wall:.0f} s"
        " for one output"
    )


# ---------------------------------------------------------------------------
# New behaviour
# ---------------------------------------------------------------------------


def _deliver_while_waiting(rig: Rig, deliver, seen) -> None:
    """Deliver one input from this thread shortly after the engine has begun to
    wait for a step's output, and require that the engine handles it before the
    output arrives.

    deliver(tag) puts the input; seen(tag) says whether an event log value shows
    it handled. An attempt in which this thread was slower than LATE_S is not
    counted and the next step is used instead.
    """
    start_with(rig, "r0")
    for step in range(1, ATTEMPTS + 1):
        wait_began = rig.wait_until_waiting_for(step)
        tag = f"n{step}"
        # Not at the very instant the wait begins: an engine that only looks at
        # its inputs once before it blocks must not pass by luck.
        pause(SETTLE_S)
        deliver(tag)
        lateness = time.monotonic() - wait_began
        kind, match = seen(tag)
        handled = rig.log.wait_for(kind, match, PATIENCE_S)
        # Nothing has been released, so the output cannot have arrived.
        assert rig.log.find("output", lambda v: v[0] == step) is None
        if handled is not None:
            marker = rig.reply(step)
            output = rig.wait_output(step)
            assert handled < marker < output
            return
        if lateness <= LATE_S:
            rig.reply(step)
            rig.wait_output(step)
            pytest.fail(
                f"input delivered {lateness * 1000:.0f} ms after the engine began to"
                f" wait for step {step} was not handled before the output arrived"
                f" (waited {PATIENCE_S:.0f} s)"
            )
        rig.reply(step)
        rig.wait_output(step)
    pytest.fail(f"this machine was too slow in all {ATTEMPTS} attempts")


def test_request_arriving_during_the_wait_is_added_before_the_output(rig: Rig):
    _deliver_while_waiting(
        rig,
        deliver=rig.add,
        seen=lambda tag: ("add", lambda v: v == tag),
    )


def test_abort_arriving_during_the_wait_is_applied_before_the_output(rig: Rig):
    # Abort a request that is not known: harmless, and still has to be passed on.
    _deliver_while_waiting(
        rig,
        deliver=rig.abort,
        seen=lambda tag: ("abort", has(tag)),
    )


def test_inputs_keep_being_handled_as_they_come(rig: Rig):
    """One input is already there when the wait begins; each of the next two is
    delivered at the moment the one before has been handled."""
    rig.when_waiting_for(1, lambda: rig.add("a"))
    rig.scheduler.on_add = lambda rid: rig.abort("a") if rid == "a" else None
    rig.scheduler.on_abort = lambda ids: rig.add("b") if ids == ("a",) else None
    start_with(rig, "r0")

    assert rig.log.wait_for("add", lambda v: v == "b") is not None, rig.log.kinds()
    marker = rig.reply(1)
    output = rig.wait_output(1)

    before = [(k, v) for k, v in rig.log.kinds()[:marker] if k in ("add", "abort")]
    assert before == [("add", "r0"), ("add", "a"), ("abort", ("a",)), ("add", "b")]
    # The step that was running is not disturbed ...
    assert rig.log.entries[output][1] == (1, "out-1")
    # ... and the first step scheduled afterwards sees the new state.
    i = rig.log.wait_for("schedule", start=output)
    assert i is not None and rig.log.entries[i][1][1] == ("r0", "b")


@pytest.mark.parametrize("held_back", ["utility", "other"])
def test_other_inputs_and_everything_behind_them_wait_for_the_step(
    rig: Rig, held_back: str
):
    def deliver_all() -> None:
        rig.add("a")
        rig.abort("x")
        if held_back == "utility":
            rig.utility(call_id=41)
        else:
            rig.other_input()
        rig.add("b")
        rig.abort("a")
        rig.add("c")

    rig.when_waiting_for(1, deliver_all)
    start_with(rig, "r0", "x")

    # The add and the abort in front are handled during the wait.
    assert rig.log.wait_for("abort", has("x")) is not None, rig.log.kinds()
    # Give a wrong engine time to go on with the rest.
    pause(GRACE_S)
    marker = rig.reply(1)
    output = rig.wait_output(1)
    c_added = rig.log.wait_for("add", lambda v: v == "c")
    assert c_added is not None, rig.log.kinds()

    during_wait = rig.log.kinds()[:marker]
    assert ("add", "a") in during_wait
    assert during_wait.index(("add", "a")) < rig.log.find("abort", has("x"))
    assert ("utility", "reset_prefix_cache") not in during_wait
    assert ("add", "b") not in during_wait
    assert ("add", "c") not in during_wait
    assert not any(k == "abort" and "a" in v for k, v in during_wait)
    assert rig.utility_results() == ([41] if held_back == "utility" else [])

    # After the step: the held-back inputs, in the order in which they came.
    b_added = rig.log.find("add", lambda v: v == "b")
    assert b_added is not None and output < b_added < c_added
    if held_back == "utility":
        utility = rig.log.find("utility")
        assert utility is not None and output < utility < b_added
        assert rig.log.count("utility") == 1
    a_aborted_last = max(
        i for i, (k, v) in enumerate(rig.log.kinds()) if k == "abort" and "a" in v
    )
    assert b_added < a_aborted_last < c_added
    assert [v for k, v in rig.log.kinds() if k == "add"] == ["r0", "x", "a", "b", "c"]

    i = rig.log.wait_for("schedule", start=c_added)
    assert i is not None and rig.log.entries[i][1][1] == ("r0", "b", "c")


def test_executor_failure_during_the_wait_stops_the_engine_at_once(rig: Rig):
    rig.when_waiting_for(1, lambda: rig.failure_callback())
    rig.add("r0")
    rig.wait_until_waiting_for(1)
    # No answer is released.
    stopped = rig.log.wait_for("engine_stopped")
    assert stopped is not None, "engine kept waiting for an output that will not come"
    assert isinstance(rig.thread_error, RuntimeError), repr(rig.thread_error)
    assert "Executor failed" in str(rig.thread_error)
    assert rig.log.find("output") is None


def test_outputs_stay_matched_to_their_steps(rig: Rig):
    """Inputs are handled during several waits in a row; in the two-call mode
    the first of a step's two answers arrives well before the second."""
    start_with(rig, "r0")
    for step in range(1, 5):
        tag = f"n{step}"
        rig.when_waiting_for(step, lambda tag=tag: rig.add(tag))
    # when_waiting_for(1) was registered after step 1's calls went out.
    rig.add("n1")
    for step in range(1, 5):
        rig.wait_until_waiting_for(step)
        if step > 1:
            assert rig.log.wait_for("add", lambda v, s=step: v == f"n{s}") is not None
        if rig.mode == "queued":
            rig.reply(step, part="first")
            pause(0.2)
            assert rig.log.find("output", lambda v, s=step: v[0] == s) is None
            rig.reply(step, part="second")
        else:
            rig.reply(step)
        output = rig.wait_output(step)
        assert rig.log.entries[output][1] == (step, f"out-{step}")
    assert [v for k, v in rig.log.kinds() if k == "output"][:4] == [
        (n, f"out-{n}") for n in range(1, 5)
    ]
