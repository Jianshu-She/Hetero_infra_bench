# SPDX-License-Identifier: Apache-2.0
"""Hidden check: cost of admitting asynchronous KV loads while many are parked.

Two groups of tests.

1. Decisions are unchanged. The scheduler under test and the scheduler of the
   starting code (baseline_scheduler.py) are driven through the same sequence
   of events; everything they decide must be equal at every step.
2. The work done to admit one more asynchronous KV load does not grow with
   the number of loads that are already parked. Work is counted (Python
   function calls and Python bytecode instructions executed inside
   Scheduler.schedule()), never timed, so the result is the same on every
   machine.

Nothing here reads an attribute that only a particular solution would have.
"""

import random
import sys

import pytest
from sched_helpers import (
    create_requests,
    create_scheduler,
    load_baseline_scheduler_cls,
    model_output,
    sliding_window_spec,
)

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

BaselineScheduler = load_baseline_scheduler_cls()
PARKED = RequestStatus.WAITING_FOR_REMOTE_KVS


# --------------------------------------------------------------------------
# Part 1: decisions
# --------------------------------------------------------------------------


def _snapshot(s, output):
    """Everything observable that one scheduling step decided."""
    return (
        sorted(output.num_scheduled_tokens.items()),
        [
            (req_id, r.status.name, r.num_computed_tokens)
            for req_id, r in sorted(s.requests.items())
        ],
        sorted(r.request_id for r in s.running),
        round(s.kv_cache_manager.usage, 9),
    )


def _run_random_events(scheduler_cls, spec, num_spec_tokens, seed, steps=60):
    """Random arrivals, finished loads, failed loads, invalid blocks and aborts
    on a small block pool. Returns the decisions of every step and the kinds of
    event that happened."""
    rng = random.Random(seed)
    s = create_scheduler(
        scheduler_cls=scheduler_cls,
        num_blocks=64,
        kv_cache_spec=spec,
        num_speculative_tokens=num_spec_tokens,
        recompute_kv_load_failures=True,
    )

    def match(request, computed):
        if rng.random() < 0.1:
            return None, False  # lookup not ready yet, ask again later
        tokens = min(rng.randrange(12), (request.num_tokens - computed) // 16) * 16
        return (tokens, True) if tokens else (0, False)

    s.connector.get_num_new_matched_tokens = match
    group = s.kv_cache_manager.coordinator.single_type_managers[0]
    decisions, events = [], set()
    was_parked: set[str] = set()
    for step in range(steps):
        for i in range(rng.choice((0, 1, 2, 6))):
            tokens, max_tokens = rng.randrange(16, 400), rng.randrange(1, 8)
            s.add_request(
                create_requests(
                    [f"{step}.{i}"], tokens, max_tokens=max_tokens, ignore_eos=True
                )[0]
            )
        output = s.schedule()
        decisions.append(_snapshot(s, output))
        requests = sorted(s.requests.items())
        finished: set[str] = set()
        failed: set[str] = set()
        invalid: set[int] = set()
        for req_id, r in requests:
            if r.status == PARKED:
                was_parked.add(req_id)
            elif req_id in was_parked and r.status == RequestStatus.WAITING:
                events.add("load_done_but_not_yet_running")
            if r.status == PARKED and req_id not in s.finished_recving_kv_req_ids:
                x, blocks = rng.random(), group.req_to_blocks.get(req_id, ())
                if x < 0.4:
                    (failed if x < 0.15 else finished).add(req_id)
                elif x < 0.5 and blocks and not blocks[0].is_null:
                    invalid.add(blocks[0].block_id)
        events |= {"received"} if finished else set()
        events |= {"failed"} if failed else set()
        events |= {"invalid_blocks"} if invalid else set()
        s.update_from_output(
            output,
            model_output(
                [s.requests[i] for i in sorted(output.num_scheduled_tokens)],
                finished_recving=finished | failed,
                failed_recving=failed,
                invalid_block_ids=invalid,
            ),
        )
        for req_id in sorted(s.requests):
            if rng.random() < 0.02:
                s.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
                events.add("aborted")
        decisions.append(_snapshot(s, output))
    return decisions, events


@pytest.mark.parametrize(
    "spec,num_spec_tokens",
    [
        (None, None),
        (None, 2),
        (sliding_window_spec(sliding_window=64), None),
    ],
    ids=["full_attention", "full_attention_spec_decode", "sliding_window"],
)
def test_random_event_sequences_decide_like_the_starting_code(spec, num_spec_tokens):
    seen = set()
    for seed in range(12):
        expected, events = _run_random_events(
            BaselineScheduler, spec, num_spec_tokens, seed
        )
        actual, _ = _run_random_events(Scheduler, spec, num_spec_tokens, seed)
        for step, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert a == e, (
                f"seed {seed}: first difference from the starting code at "
                f"half-step {step}"
            )
        seen |= events
    # the sequences really went through every kind of transition
    assert seen == {
        "received",
        "failed",
        "invalid_blocks",
        "aborted",
        "load_done_but_not_yet_running",
    }


def _both(**kwargs):
    return [
        create_scheduler(scheduler_cls=cls, **kwargs)
        for cls in (Scheduler, BaselineScheduler)
    ]


@pytest.mark.parametrize("which", ["under_test", "starting_code"])
def test_second_load_is_held_back_while_first_needs_the_pool(which):
    """A (8 blocks) and B (5 blocks) both want to load a 4-block prefix into a
    pool with 9 usable blocks. Admitting both would leave neither able to
    finish, so B must wait until A is done."""
    s = _both(
        num_blocks=10, max_num_seqs=4, max_num_batched_tokens=256, matched_tokens=64
    )[which == "starting_code"]
    [a] = create_requests(["a"], num_tokens=128)
    [b] = create_requests(["b"], num_tokens=80)
    blocks = s.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks
    s.add_request(a)
    s.add_request(b)

    out = s.schedule()
    assert a.status == PARKED and a.num_computed_tokens == 64
    assert b.status == RequestStatus.WAITING and "b" not in blocks
    assert not s.running
    s.update_from_output(out, model_output())

    out = s.schedule()
    assert not s.running and b.status == RequestStatus.WAITING
    s.update_from_output(out, model_output(finished_recving={"a"}))

    out = s.schedule()
    assert a.status == RequestStatus.RUNNING
    assert "a" in {r.req_id for r in out.scheduled_new_reqs}
    assert b.status == RequestStatus.WAITING and b.num_preemptions == 0
    assert "b" not in blocks


@pytest.mark.parametrize("which", ["under_test", "starting_code"])
def test_failed_load_still_keeps_new_loads_out(which):
    """A load fails and is retried. While the retry waits for its lookup it
    holds no blocks, but it still needs room for its whole sequence, so a new
    load must not be let in."""
    s = _both(num_blocks=16, matched_tokens=96, recompute_kv_load_failures=True)[
        which == "starting_code"
    ]
    failed, new = create_requests(["failed", "new"], num_tokens=160)
    s.add_request(failed)
    out = s.schedule()
    assert failed.status == PARKED
    s.update_from_output(
        out, model_output(finished_recving={"failed"}, failed_recving={"failed"})
    )

    lookups = {"failed": (None, False), "new": (96, True)}
    s.connector.get_num_new_matched_tokens = lambda r, _: lookups[r.request_id]
    s.schedule()
    assert failed.status == RequestStatus.WAITING
    s.add_request(new)
    s.schedule()
    assert new.status == RequestStatus.WAITING

    lookups["failed"] = (0, False)
    s.schedule()
    assert failed.status == RequestStatus.RUNNING


def _fill_then_release(s, release):
    """Parks loads until the pool's reservations are used up, checks that one
    more is refused, then lets `release(s, parked_ids)` remove some of them and
    returns what the scheduler looks like after each of the following steps."""
    ids = [f"p{i}" for i in range(12)]
    for r in create_requests(ids, num_tokens=160, max_tokens=2, ignore_eos=True):
        s.add_request(r)
    trace = []
    out = s.schedule()
    trace.append(_snapshot(s, out))
    s.update_from_output(out, model_output())
    parked = [i for i in ids if s.requests[i].status == PARKED]
    waiting = [i for i in ids if s.requests[i].status == RequestStatus.WAITING]
    assert parked and waiting, "scenario must fill the pool"
    extra = release(s, parked)
    for _ in range(6):
        out = s.schedule()
        trace.append(_snapshot(s, out))
        scheduled = [s.requests[i] for i in sorted(out.num_scheduled_tokens)]
        s.update_from_output(out, model_output(scheduled, **extra))
        extra = {}
    return parked, waiting, trace


def _release_by_abort(s, parked):
    s.finish_requests(parked[:2], RequestStatus.FINISHED_ABORTED)
    return {}


def _release_by_finished_load(s, parked):
    return {"finished_recving": set(parked[:2])}


def _release_by_failed_load(s, parked):
    return {"finished_recving": set(parked[:2]), "failed_recving": set(parked[:2])}


@pytest.mark.parametrize(
    "release",
    [_release_by_abort, _release_by_finished_load, _release_by_failed_load],
    ids=["abort", "finished_load", "failed_load"],
)
def test_room_given_back_by_a_parked_load_is_used_again(release):
    """When a parked load is aborted, finishes or fails, exactly the loads
    that the starting code would admit next are admitted next."""
    kwargs = dict(
        num_blocks=41,
        matched_tokens=96,
        max_num_seqs=64,
        recompute_kv_load_failures=True,
    )
    new, old = _both(**kwargs)
    parked_new, waiting_new, trace_new = _fill_then_release(new, release)
    parked_old, waiting_old, trace_old = _fill_then_release(old, release)
    assert (parked_new, waiting_new) == (parked_old, waiting_old)
    assert trace_new == trace_old
    # 40 usable blocks, 10 per request: four fit, the fifth is refused.
    assert len(parked_new) == 4
    if release is _release_by_abort:
        # the room of the aborted loads is used: a load that was refused
        # before is admitted in the very next step
        statuses = {i: st for i, st, _ in trace_new[1][1]}
        assert sum(statuses[i] == PARKED.name for i in waiting_new) >= 1


# --------------------------------------------------------------------------
# Part 2: work per admission
# --------------------------------------------------------------------------


class _WorkCounter:
    """Counts Python function calls (including generator resumptions) and
    Python bytecode instructions executed while it is active."""

    def __init__(self):
        self.calls = 0
        self.instructions = 0

    def __enter__(self):
        mon = sys.monitoring
        self.tool = next(i for i in range(6) if mon.get_tool(i) is None)
        mon.use_tool_id(self.tool, "hidden-check-work-counter")
        ev = mon.events

        def on_call(code, offset):
            self.calls += 1

        def on_instruction(code, offset):
            self.instructions += 1

        mon.register_callback(self.tool, ev.PY_START, on_call)
        mon.register_callback(self.tool, ev.PY_RESUME, on_call)
        mon.register_callback(self.tool, ev.INSTRUCTION, on_instruction)
        mon.set_events(self.tool, ev.PY_START | ev.PY_RESUME | ev.INSTRUCTION)
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        mon.set_events(self.tool, 0)
        for e in (mon.events.PY_START, mon.events.PY_RESUME, mon.events.INSTRUCTION):
            mon.register_callback(self.tool, e, None)
        mon.free_tool_id(self.tool)


def _parked_scheduler(scheduler_cls, num_parked):
    """A scheduler with `num_parked` asynchronous KV loads in progress and
    plenty of free blocks."""
    s = create_scheduler(
        scheduler_cls=scheduler_cls,
        max_num_seqs=num_parked + 64,
        num_blocks=20 * (num_parked + 64),
        matched_tokens=64,
    )
    ids = [f"parked{i}" for i in range(num_parked)]
    for r in create_requests(ids, num_tokens=80):
        s.add_request(r)
    s.update_from_output(s.schedule(), model_output())
    assert all(s.requests[i].status == PARKED for i in ids)
    return s


def _admission_step(scheduler_cls, num_parked, num_new, wrap=None):
    """Work done by the one schedule() call that sees `num_new` new requests
    while `num_parked` loads are parked."""
    s = _parked_scheduler(scheduler_cls, num_parked)
    if wrap is not None:
        wrap(s)
    ids = [f"new{i}" for i in range(num_new)]
    for r in create_requests(ids, num_tokens=80):
        s.add_request(r)
    with _WorkCounter() as work:
        s.schedule()
    assert all(s.requests[i].status == PARKED for i in ids)
    return work


def _work_per_admission(scheduler_cls, num_parked, num_new=8):
    with_new = _admission_step(scheduler_cls, num_parked, num_new)
    without = _admission_step(scheduler_cls, num_parked, 0)
    return (
        (with_new.calls - without.calls) / num_new,
        (with_new.instructions - without.instructions) / num_new,
    )


def test_work_counter_sees_the_cost_of_the_starting_code():
    """Self-check of the measurement: in the starting code the work per
    admission grows with the number of parked loads, and the counter shows it.
    (Passes whatever the code under test does.)"""
    small = _work_per_admission(BaselineScheduler, 32)
    large = _work_per_admission(BaselineScheduler, 256)
    assert large[0] > 4 * small[0]
    assert large[1] > 4 * small[1]


def test_work_per_admission_does_not_grow_with_parked_loads():
    small_calls, small_instr = _work_per_admission(Scheduler, 32)
    large_calls, large_instr = _work_per_admission(Scheduler, 512)
    # 16 times as many parked loads. The starting code needs about 16 times
    # the work per admission; a constant-cost admission needs the same.
    assert large_calls <= 1.25 * small_calls + 5, (small_calls, large_calls)
    assert large_instr <= 1.25 * small_instr + 100, (small_instr, large_instr)


def test_admission_is_not_dearer_than_in_the_starting_code_with_few_parked():
    """The saving must not be bought with a large fixed cost per admission."""
    new_calls, new_instr = _work_per_admission(Scheduler, 4)
    old_calls, old_instr = _work_per_admission(BaselineScheduler, 4)
    assert new_calls <= 1.5 * old_calls + 10, (new_calls, old_calls)
    assert new_instr <= 1.5 * old_instr + 200, (new_instr, old_instr)


@pytest.mark.parametrize("num_parked", [64, 512])
def test_remaining_blocks_helper_is_not_called_for_parked_loads(num_parked):
    """`_request_remaining_blocks` exists in the starting code and is the
    expensive part. While new loads are admitted it must not be called for
    loads that are already parked, and only a bounded number of times for each
    new one."""
    seen: list[str] = []

    def wrap(s):
        original = s._request_remaining_blocks

        def counting(request, *args, **kwargs):
            seen.append(request.request_id)
            return original(request, *args, **kwargs)

        s._request_remaining_blocks = counting

    _admission_step(Scheduler, num_parked, 8, wrap=wrap)
    assert not [i for i in seen if i.startswith("parked")]
    assert len(seen) <= 4 * 8


def test_total_work_of_a_burst_of_loads():
    """300 requests arrive at once and all become asynchronous KV loads in one
    scheduling step. The starting code spends about 45 000 helper evaluations
    on this (every admission looks at all loads admitted before it); the work
    must now be at most a quarter of the starting code's (the merged
    upstream change needs about one thirteenth of the calls and one twelfth of
    the instructions)."""

    def burst(scheduler_cls):
        s = create_scheduler(
            scheduler_cls=scheduler_cls,
            max_num_seqs=400,
            num_blocks=8000,
            matched_tokens=64,
        )
        ids = [f"r{i}" for i in range(300)]
        for r in create_requests(ids, num_tokens=80):
            s.add_request(r)
        with _WorkCounter() as work:
            s.schedule()
        assert all(s.requests[i].status == PARKED for i in ids)
        return work

    old, new = burst(BaselineScheduler), burst(Scheduler)
    assert new.calls * 4 <= old.calls, (new.calls, old.calls)
    assert new.instructions * 4 <= old.instructions, (
        new.instructions,
        old.instructions,
    )
