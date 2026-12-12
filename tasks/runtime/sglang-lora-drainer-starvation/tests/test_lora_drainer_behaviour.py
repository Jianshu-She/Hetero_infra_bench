"""Hidden check for the LoRA drainer. CPU only, no model, no server.

Everything is observed through the two public methods of `LoRADrainer`:
`update_draining_state(waiting_queue, running_reqs, pinned_loras=...)` and
`can_schedule(req)`. Requests are real `Req` objects. No clock is patched:
"starving" requests entered the queue 1000 or more seconds ago and the
threshold is 30 seconds, so the result does not depend on timing.
"""

import itertools
import time
from array import array
from typing import Optional

import pytest

from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

THRESHOLD = 30.0
STARVING = 1000.0  # seconds waited by a request that counts as starving
HUGE = 1_000_000  # more tokens than any running request has left

_ids = itertools.count()


def make_req(
    lora_id: Optional[str],
    max_new_tokens: int = 10,
    generated: int = 0,
    waited: float = 0.0,
) -> Req:
    req = Req(
        f"req-{next(_ids)}",
        "",
        array("i", [1, 2, 3]),
        SamplingParams(max_new_tokens=max_new_tokens),
        lora_id=lora_id,
    )
    req.time_stats.wait_queue_entry_time = time.monotonic() - waited
    req.output_ids.extend([7] * generated)
    assert not req.finished() and not req.is_retracted
    return req


def starving(lora_id: Optional[str], waited: float = STARVING) -> Req:
    return make_req(lora_id, waited=waited)


def finish(req: Req) -> None:
    req.finished_reason = object()
    assert req.finished()


def make_drainer(max_loras_per_batch: int) -> LoRADrainer:
    return LoRADrainer(max_loras_per_batch, THRESHOLD)


def admits(drainer: LoRADrainer, lora_id: Optional[str], max_new_tokens: int) -> bool:
    return bool(drainer.can_schedule(make_req(lora_id, max_new_tokens=max_new_tokens)))


def is_drained(drainer: LoRADrainer, lora_id: Optional[str]) -> bool:
    """A drained adapter refuses a request that would outlast everything running."""
    return not admits(drainer, lora_id, HUGE)


# --------------------------------------------------------------------------
# Behaviour that the starting code already has and that must be kept
# --------------------------------------------------------------------------


def test_starving_adapter_drains_the_running_adapter():
    drainer = make_drainer(1)
    drainer.update_draining_state([starving("A")], [make_req("B", 50)])
    assert is_drained(drainer, "B")
    assert not is_drained(drainer, "A")
    assert not is_drained(drainer, "C")
    assert admits(drainer, "B", 1)


def test_no_drain_below_the_wait_threshold():
    drainer = make_drainer(1)
    drainer.update_draining_state([make_req("A", waited=1.0)], [make_req("B", 50)])
    assert not is_drained(drainer, "B")


def test_no_drain_while_a_slot_is_free():
    drainer = make_drainer(2)
    drainer.update_draining_state([starving("A")], [make_req("B", 50)])
    assert not is_drained(drainer, "B")


def test_nothing_is_drained_before_any_update():
    drainer = make_drainer(1)
    assert admits(drainer, "A", HUGE)
    assert admits(drainer, None, HUGE)


def test_one_starving_adapter_drains_only_one_adapter_and_the_drain_persists():
    drainer = make_drainer(2)
    waiting = [starving("A")]
    running = [make_req("C", 100), make_req("B", 5)]
    for _ in range(3):
        drainer.update_draining_state(waiting, running)
        assert is_drained(drainer, "B")  # B leaves the batch first
        assert not is_drained(drainer, "C")


def test_drain_ends_when_the_drained_adapter_leaves_the_batch():
    drainer = make_drainer(1)
    waiting = [starving("A")]
    drainer.update_draining_state(waiting, [make_req("B", 50)])
    assert is_drained(drainer, "B")
    drainer.update_draining_state(waiting, [])
    assert not is_drained(drainer, "B")


def test_base_model_in_the_batch_can_be_drained():
    drainer = make_drainer(1)
    drainer.update_draining_state([starving("A")], [make_req(None, 50)])
    assert is_drained(drainer, None)
    assert not is_drained(drainer, "A")


# --------------------------------------------------------------------------
# Which adapter is drained for which
# --------------------------------------------------------------------------


@pytest.mark.parametrize("waiting_order", [("A", "D"), ("D", "A")])
@pytest.mark.parametrize("running_order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
@pytest.mark.parametrize("gone", ["A", "D"])
def test_longest_waiting_adapter_gets_the_adapter_that_leaves_soonest(
    waiting_order, running_order, gone
):
    """A waited longest. C leaves the batch soonest: its longest request has 40
    tokens left, B's has 60 (B also has a short request, which does not count).
    So C is drained for A and B for D. The pairing is observed by withdrawing
    one starving adapter's requests: only its partner may be released."""
    drainer = make_drainer(2)
    wait_of = {"A": 2 * STARVING, "D": STARVING}
    waiting = [starving(name, wait_of[name]) for name in waiting_order]
    pool = [
        make_req("B", max_new_tokens=5),
        make_req("B", max_new_tokens=200, generated=140),  # 60 left
        make_req("C", max_new_tokens=40),
    ]
    running = [pool[i] for i in running_order]

    drainer.update_draining_state(waiting, running)
    assert is_drained(drainer, "B")
    assert is_drained(drainer, "C")

    still_waiting = [req for req in waiting if req.lora_id != gone]
    drainer.update_draining_state(still_waiting, running)
    released, kept = ("C", "B") if gone == "A" else ("B", "C")
    assert not is_drained(drainer, released)
    assert is_drained(drainer, kept)


def test_adapter_in_the_batch_does_not_drain_others():
    drainer = make_drainer(2)
    # If A could drain for its own queued requests it would pick B (fewer tokens left).
    running = [make_req("A", 100), make_req("B", 10)]
    drainer.update_draining_state([starving("A")], running)
    assert not is_drained(drainer, "B")
    assert not is_drained(drainer, "A")


def test_base_model_can_trigger_a_drain():
    drainer = make_drainer(1)
    drainer.update_draining_state([starving(None)], [make_req("B", 50)])
    assert is_drained(drainer, "B")
    assert not is_drained(drainer, None)


def test_finished_requests_do_not_hold_a_slot():
    drainer = make_drainer(2)
    done = make_req("C", 100, generated=3)
    finish(done)
    # If C still held a slot the batch would be full and B would be drained.
    drainer.update_draining_state([starving("A")], [make_req("B", 10), done])
    assert not is_drained(drainer, "B")
    assert not is_drained(drainer, "C")


def test_finished_request_does_not_decide_when_an_adapter_leaves():
    drainer = make_drainer(2)
    done = make_req("B", 500)
    finish(done)
    # B's only live request has 5 tokens left, so B (not C) leaves first.
    running = [done, make_req("B", 5), make_req("C", 100)]
    drainer.update_draining_state([starving("A")], running)
    assert is_drained(drainer, "B")
    assert not is_drained(drainer, "C")


# --------------------------------------------------------------------------
# What a drained adapter may still admit
# --------------------------------------------------------------------------


def test_drained_adapter_admits_only_requests_that_fit_exactly():
    drainer = make_drainer(1)
    waiting = [starving("A")]
    longest = make_req("B", max_new_tokens=100)
    running = [make_req("B", max_new_tokens=20), longest]
    drainer.update_draining_state(waiting, running)

    # B's longest request has 100 tokens left: 100 fits, 101 does not.
    assert admits(drainer, "B", 100)
    assert admits(drainer, "B", 1)
    assert not admits(drainer, "B", 101)
    assert not admits(drainer, "B", 120)

    # The limit follows that request as it generates.
    longest.output_ids.extend([7] * 30)
    for req in running[:1]:
        req.output_ids.extend([7] * 19)
    drainer.update_draining_state(waiting, running)
    assert admits(drainer, "B", 70)
    assert not admits(drainer, "B", 71)


@pytest.mark.parametrize("reason", ["finished", "retracted"])
def test_drained_adapter_admits_nothing_once_its_limiting_request_stops(reason):
    drainer = make_drainer(1)
    waiting = [starving("A")]
    limiting = make_req("B", max_new_tokens=100)
    other = make_req("B", max_new_tokens=50)
    drainer.update_draining_state(waiting, [other, limiting])
    assert admits(drainer, "B", 100)
    assert not admits(drainer, "B", 101)

    # The limiting request stops early; the shorter one keeps B in the batch.
    limiting.output_ids.extend([7] * 10)
    other.output_ids.extend([7] * 10)
    if reason == "finished":
        finish(limiting)
    else:
        limiting.is_retracted = True
        limiting.time_stats.wait_queue_entry_time = time.monotonic()
        waiting = waiting + [limiting]
    drainer.update_draining_state(waiting, [other])
    assert not admits(drainer, "B", 1)
    assert not admits(drainer, "B", 40)

    # Once B has left the batch the drain is over.
    drainer.update_draining_state(waiting, [])
    assert admits(drainer, "B", HUGE)


# --------------------------------------------------------------------------
# A drain ends as soon as it is no longer needed
# --------------------------------------------------------------------------


def test_drain_ends_when_the_starving_adapter_got_a_slot():
    drainer = make_drainer(2)
    running_b = make_req("B", 5)
    running_c = make_req("C", 100)
    drainer.update_draining_state([starving("A")], [running_b, running_c])
    assert is_drained(drainer, "B")

    # C left on its own and A took that slot; A still has requests queued.
    drainer.update_draining_state([starving("A")], [make_req("A", 30), running_b])
    assert not is_drained(drainer, "B")
    assert not is_drained(drainer, "A")


def test_drain_ends_when_the_starving_adapter_has_nothing_waiting():
    drainer = make_drainer(2)
    running = [make_req("B", 5), make_req("C", 100)]
    drainer.update_draining_state([starving("A")], running)
    assert is_drained(drainer, "B")

    # A's requests were aborted. Other adapters' queued requests do not keep the drain.
    drainer.update_draining_state([make_req("B", waited=1.0)], running)
    assert not is_drained(drainer, "B")
    assert not is_drained(drainer, "C")


def test_a_new_drain_can_start_after_one_ended():
    drainer = make_drainer(1)
    running = [make_req("B", 50)]
    drainer.update_draining_state([starving("A")], running)
    assert is_drained(drainer, "B")
    drainer.update_draining_state([], running)
    assert not is_drained(drainer, "B")
    drainer.update_draining_state([starving("E")], running)
    assert is_drained(drainer, "B")
    assert not admits(drainer, "B", 51)
    assert admits(drainer, "B", 50)


# --------------------------------------------------------------------------
# Pinned adapters
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pin_running", [False, True])
def test_pinned_adapter_holds_a_slot_and_is_never_drained(pin_running):
    drainer = make_drainer(2)
    running = [make_req("A", 100)]
    if pin_running:
        # P would leave sooner than A, but finishing P's requests frees no slot.
        running.append(make_req("P", 5))
    drainer.update_draining_state([starving("B")], running, pinned_loras={"P"})
    assert is_drained(drainer, "A")
    assert not is_drained(drainer, "P")


def test_no_drain_when_only_pinned_adapters_could_be_drained():
    drainer = make_drainer(2)
    running = [make_req("P", 5), make_req("A", 100)]
    waiting = [starving("B", 2 * STARVING), starving("C")]
    drainer.update_draining_state(waiting, running, pinned_loras={"P"})
    assert is_drained(drainer, "A")
    assert not is_drained(drainer, "P")

    # B's requests go away: A was drained for B (longest wait), so A is released
    # and is then drained again, this time for C. P stays untouched throughout.
    drainer.update_draining_state(waiting[1:], running, pinned_loras={"P"})
    assert is_drained(drainer, "A")
    assert not is_drained(drainer, "P")


def test_starving_pinned_adapter_does_not_drain_others():
    drainer = make_drainer(2)
    # P owns a slot whether or not it is running, so it never needs one freed.
    drainer.update_draining_state(
        [starving("P")], [make_req("A", 100)], pinned_loras={"P"}
    )
    assert not is_drained(drainer, "A")


def test_pinned_argument_is_optional_and_may_be_empty_or_none():
    for kwargs in ({}, {"pinned_loras": None}, {"pinned_loras": set()}):
        drainer = make_drainer(1)
        drainer.update_draining_state([starving("A")], [make_req("B", 50)], **kwargs)
        assert is_drained(drainer, "B")
