# SPDX-License-Identifier: Apache-2.0
"""Hidden check for the cache-aware admission option of the scheduler.

Everything is observed from outside: the tests configure a scheduler through
`SchedulerConfig`, add requests, call `schedule()` and look at which requests
were admitted, in which order, and how many tokens each has to compute. No
helper or attribute that a particular implementation might introduce is used.

Vocabulary used below:
  warm  = a request whose prompt starts with something already in the prefix
          cache (left there by an earlier request that has finished)
  cold  = a request whose prompt shares nothing with the cache
"""

import pytest
import torch

from sched_helpers import (
    abort,
    create_scheduler,
    free_blocks,
    local_model_dir,
    make_request,
    model_output,
    seed_cache,
    step,
)
from vllm.config import SchedulerConfig
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import RequestStatus

# Prompts are 48 tokens = 3 blocks of 16. A fully cached prompt still has its
# last block computed again, so a warm request computes 16 tokens, not 48.
WARM = [7] * 48


def cold_prompt(n: int) -> list[int]:
    return [100 + n] * 48


def add(scheduler, *requests):
    for request in requests:
        scheduler.add_request(request)


# --------------------------------------------------------------------------
# Existing behaviour that must stay (these pass on the starting code too)
# --------------------------------------------------------------------------


def test_default_configuration_admits_in_arrival_order():
    scheduler = create_scheduler()
    seed_cache(scheduler, WARM)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    output, admitted = step(scheduler)
    assert admitted == ["cold", "warm"]
    # The prefix cache itself works as before.
    assert output.num_scheduled_tokens == {"cold": 48, "warm": 16}


def test_default_configuration_lets_a_cold_request_evict_a_cached_prefix():
    """The situation the new option is for, with the option off: 4 usable
    blocks, 3 of them hold the cached prompt. The cold request arrives first,
    takes 3 blocks and so destroys most of what the warm request could have
    reused."""
    scheduler = create_scheduler(num_blocks=5)
    seed_cache(scheduler, WARM)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    output, admitted = step(scheduler)
    assert admitted[0] == "cold"
    assert output.num_scheduled_tokens["cold"] == 48
    abort(scheduler, "cold")
    total_warm = output.num_scheduled_tokens.get("warm", 0)
    for _ in range(4):
        output, _ = step(scheduler)
        total_warm += output.num_scheduled_tokens.get("warm", 0)
    # 16 prompt tokens would have been enough with the cache intact (plus one
    # token per decode step); the eviction made it recompute more.
    assert total_warm > 16 + 4


# --------------------------------------------------------------------------
# The option
# --------------------------------------------------------------------------


def _scheduler_config(**options) -> SchedulerConfig:
    return SchedulerConfig(max_model_len=8192, is_encoder_decoder=False, **options)


def test_new_options_have_documented_defaults_and_bounds():
    config = _scheduler_config()
    assert config.cache_aware_admission_window == 0
    assert config.cache_aware_admission_threshold == 0.5

    config = _scheduler_config(
        cache_aware_admission_window=3, cache_aware_admission_threshold=1.0
    )
    assert config.cache_aware_admission_window == 3
    assert config.cache_aware_admission_threshold == 1.0

    for bad in (
        {"cache_aware_admission_window": -1},
        {"cache_aware_admission_threshold": -0.1},
        {"cache_aware_admission_threshold": 1.5},
    ):
        with pytest.raises(ValueError):
            _scheduler_config(**bad)


def test_new_options_are_command_line_arguments():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    model = ["--model", local_model_dir()]

    args = EngineArgs.from_cli_args(parser.parse_args(model))
    assert args.cache_aware_admission_window == 0
    assert args.cache_aware_admission_threshold == 0.5

    args = EngineArgs.from_cli_args(
        parser.parse_args(
            model
            + [
                "--cache-aware-admission-window",
                "8",
                "--cache-aware-admission-threshold",
                "0.25",
            ]
        )
    )
    assert args.cache_aware_admission_window == 8
    assert args.cache_aware_admission_threshold == 0.25
    # ... and they reach the scheduler's configuration.
    scheduler_config = args.create_engine_config().scheduler_config
    assert scheduler_config.cache_aware_admission_window == 8
    assert scheduler_config.cache_aware_admission_threshold == 0.25


def test_cached_prefix_is_admitted_first():
    scheduler = create_scheduler(window=4, threshold=0.0)
    seed_cache(scheduler, WARM)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    output, admitted = step(scheduler)
    assert admitted == ["warm", "cold"]
    assert output.num_scheduled_tokens == {"cold": 48, "warm": 16}


def test_single_free_slot_goes_to_the_cached_request():
    """With room for one running request, the order decides who runs at all."""
    scheduler = create_scheduler(window=4, threshold=0.0, max_num_seqs=1)
    seed_cache(scheduler, WARM)
    add(
        scheduler,
        make_request("cold-a", cold_prompt(0)),
        make_request("cold-b", cold_prompt(1)),
        make_request("warm", WARM),
    )

    _, admitted = step(scheduler)
    assert admitted == ["warm"]
    _, admitted = step(scheduler)
    assert admitted == []  # the slot is taken
    abort(scheduler, "warm")
    # The two cold requests are still in their arrival order.
    _, admitted = step(scheduler)
    assert admitted == ["cold-a"]
    abort(scheduler, "cold-a")
    _, admitted = step(scheduler)
    assert admitted == ["cold-b"]


def test_deeper_cached_prefix_first_and_arrival_order_between_equals():
    scheduler = create_scheduler(window=8, threshold=0.0)
    base = [1] * 64
    seed_cache(scheduler, base)
    one_block = [1] * 16 + [2] * 32  # 16 tokens cached
    two_blocks = [1] * 32 + [3] * 16  # 32 tokens cached
    add(
        scheduler,
        make_request("cold-a", cold_prompt(0)),
        make_request("one-a", one_block),
        make_request("cold-b", cold_prompt(1)),
        make_request("two", two_blocks),
        make_request("one-b", [1] * 16 + [4] * 32),
        make_request("cold-c", cold_prompt(2)),
    )

    output, admitted = step(scheduler)
    assert admitted == ["two", "one-a", "one-b", "cold-a", "cold-b", "cold-c"]
    assert output.num_scheduled_tokens["two"] == 16
    assert output.num_scheduled_tokens["one-a"] == 32
    assert output.num_scheduled_tokens["one-b"] == 32


@pytest.mark.parametrize(
    "window, expected",
    [
        (1, ["cold-a", "cold-b", "warm-a", "cold-c", "warm-b"]),
        (2, ["cold-a", "cold-b", "warm-a", "cold-c", "warm-b"]),
        (3, ["warm-a", "cold-a", "cold-b", "cold-c", "warm-b"]),
        (4, ["warm-a", "cold-a", "cold-b", "cold-c", "warm-b"]),
        (5, ["warm-a", "warm-b", "cold-a", "cold-b", "cold-c"]),
        (64, ["warm-a", "warm-b", "cold-a", "cold-b", "cold-c"]),
    ],
)
def test_only_the_first_n_waiting_requests_are_considered(window, expected):
    scheduler = create_scheduler(window=window, threshold=0.0)
    seed_cache(scheduler, WARM)
    add(
        scheduler,
        make_request("cold-a", cold_prompt(0)),
        make_request("cold-b", cold_prompt(1)),
        make_request("warm-a", WARM),
        make_request("cold-c", cold_prompt(2)),
        make_request("warm-b", WARM),
    )

    _, admitted = step(scheduler)
    assert admitted == expected


def _scheduler_with_65_percent_usage(**options):
    """20 usable blocks; a running request holds 13 of them, and 3 of the free
    ones still contain the cached prompt."""
    scheduler = create_scheduler(num_blocks=21, **options)
    seed_cache(scheduler, WARM)
    scheduler.add_request(make_request("holder", [9] * 192))
    _, admitted = step(scheduler)
    assert admitted == ["holder"]
    assert 0.6 <= scheduler.kv_cache_manager.usage <= 0.7
    return scheduler


@pytest.mark.parametrize(
    "threshold, expected",
    [
        (0.0, ["warm", "cold"]),
        (0.5, ["warm", "cold"]),
        (None, ["warm", "cold"]),  # option not given: default 0.5
        (0.9, ["cold", "warm"]),
        (1.0, ["cold", "warm"]),
    ],
)
def test_usage_threshold_with_a_busy_cache(threshold, expected):
    scheduler = _scheduler_with_65_percent_usage(window=4, threshold=threshold)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    _, admitted = step(scheduler)
    assert admitted == expected


@pytest.mark.parametrize(
    "threshold, expected",
    [
        (0.0, ["warm", "cold"]),
        (None, ["cold", "warm"]),  # default 0.5: an almost empty cache is below it
        (0.5, ["cold", "warm"]),
    ],
)
def test_usage_threshold_with_an_almost_empty_cache(threshold, expected):
    scheduler = create_scheduler(window=4, threshold=threshold)
    seed_cache(scheduler, WARM)
    assert scheduler.kv_cache_manager.usage < 0.01
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    _, admitted = step(scheduler)
    assert admitted == expected


def test_cached_prefix_is_protected_from_eviction():
    """Same situation as the second test of this file, option on: the warm
    request goes first and is admitted against its cached prefix."""
    scheduler = create_scheduler(window=4, threshold=0.0, num_blocks=5)
    seed_cache(scheduler, WARM)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    output, admitted = step(scheduler)
    assert admitted[0] == "warm"
    assert output.num_scheduled_tokens["warm"] == 16


def test_blocked_request_keeps_its_place_and_nothing_moves_past_it():
    """Queue: cold, blocked, warm, tail. `blocked` is waiting for something
    else (here: a grammar) and cannot start yet. Only `cold` and `warm` may
    change places; `blocked` stays second, so once it becomes ready it is
    still ahead of `cold`."""
    scheduler = create_scheduler(window=4, threshold=0.0, max_num_seqs=1)
    seed_cache(scheduler, WARM)
    blocked = make_request("blocked", cold_prompt(1))
    add(
        scheduler,
        make_request("cold", cold_prompt(0)),
        blocked,
        make_request("warm", WARM),
        make_request("tail", cold_prompt(2)),
    )
    # The state is changed while the request is queued, as happens for a
    # request that is waiting for its grammar to be compiled.
    blocked.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

    _, admitted = step(scheduler)
    assert admitted == ["warm"]
    abort(scheduler, "warm")

    blocked.status = RequestStatus.WAITING
    order = []
    for _ in range(3):
        _, admitted = step(scheduler)
        assert len(admitted) == 1
        order += admitted
        abort(scheduler, admitted[0])
    assert order == ["blocked", "cold", "tail"]


def test_blocked_request_at_the_head_is_not_overtaken_for_good():
    """Queue: blocked, cold, warm. While `blocked` cannot start, `warm` is
    admitted ahead of `cold`. `blocked` is still first in line afterwards."""
    scheduler = create_scheduler(window=4, threshold=0.0, max_num_seqs=1)
    seed_cache(scheduler, WARM)
    blocked = make_request("blocked", cold_prompt(1))
    add(
        scheduler,
        blocked,
        make_request("cold", cold_prompt(0)),
        make_request("warm", WARM),
    )
    blocked.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

    _, admitted = step(scheduler)
    assert admitted == ["warm"]
    abort(scheduler, "warm")

    blocked.status = RequestStatus.WAITING
    _, admitted = step(scheduler)
    assert admitted == ["blocked"]
    abort(scheduler, "blocked")
    _, admitted = step(scheduler)
    assert admitted == ["cold"]


def test_blocked_requests_count_towards_the_window():
    """Queue: blocked, cold, warm with a window of 2: the window covers
    `blocked` and `cold`, so `warm` is outside it."""
    scheduler = create_scheduler(window=2, threshold=0.0)
    seed_cache(scheduler, WARM)
    blocked = make_request("blocked", cold_prompt(1))
    add(
        scheduler,
        blocked,
        make_request("cold", cold_prompt(0)),
        make_request("warm", WARM),
    )
    blocked.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

    _, admitted = step(scheduler)
    assert admitted == ["cold", "warm"]


def test_looking_at_the_queue_changes_nothing():
    """A request that is looked at but not admitted must hold no blocks, must
    not be counted in the prefix cache statistics, and its cached prefix must
    still be there when its turn comes."""
    scheduler = create_scheduler(window=4, threshold=0.0, max_num_seqs=1)
    other = [8] * 48
    seed_cache(scheduler, WARM, other)
    scheduler.kv_cache_manager.make_prefix_cache_stats()  # reset the counters
    free_at_start = free_blocks(scheduler)

    add(
        scheduler,
        make_request("warm-a", WARM),
        make_request("cold", cold_prompt(0)),
        make_request("warm-b", other),
    )
    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["warm-a"]
    assert output.num_scheduled_tokens == {"warm-a": 16}
    stats = scheduler.kv_cache_manager.make_prefix_cache_stats()
    assert (stats.requests, stats.queries, stats.hits) == (1, 48, 32)
    # 3 blocks for the 48 prompt tokens of warm-a, nothing for the others.
    assert free_at_start - free_blocks(scheduler) == 3
    scheduler.update_from_output(output, model_output(output))

    for _ in range(3):
        output = scheduler.schedule()
        assert output.scheduled_new_reqs == []
        stats = scheduler.kv_cache_manager.make_prefix_cache_stats()
        assert (stats.requests, stats.queries, stats.hits) == (0, 0, 0)
        scheduler.update_from_output(output, model_output(output))
    # warm-a has grown by a few decoded tokens: still fewer than 5 blocks.
    assert free_at_start - free_blocks(scheduler) <= 4

    abort(scheduler, "warm-a")
    assert free_blocks(scheduler) == free_at_start
    output, admitted = step(scheduler)
    assert admitted == ["warm-b"]
    assert output.num_scheduled_tokens == {"warm-b": 16}


def test_priority_policy_ignores_the_option():
    scheduler = create_scheduler(window=4, threshold=0.0, policy="priority")
    seed_cache(scheduler, WARM)
    add(
        scheduler,
        make_request("warm-low", WARM, priority=5),
        make_request("cold-mid", cold_prompt(0), priority=1),
        make_request("warm-mid", WARM, priority=1),
        make_request("cold-high", cold_prompt(1), priority=0),
    )

    _, admitted = step(scheduler)
    assert admitted == ["cold-high", "cold-mid", "warm-mid", "warm-low"]


def test_option_without_prefix_caching_is_harmless():
    scheduler = create_scheduler(window=4, threshold=0.0, enable_prefix_caching=False)
    seed_cache(scheduler, WARM)
    add(scheduler, make_request("cold", cold_prompt(0)), make_request("warm", WARM))

    output, admitted = step(scheduler)
    assert admitted == ["cold", "warm"]
    assert output.num_scheduled_tokens == {"cold": 48, "warm": 48}


def test_option_works_with_a_state_space_model_cache():
    """A cache group that is not ordinary attention (here a Mamba state cache)
    must not make the scheduler fail when the option is on."""
    scheduler = create_scheduler(
        window=4,
        threshold=0.0,
        kv_cache_spec=MambaSpec(
            block_size=16,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
        ),
    )
    add(
        scheduler,
        make_request("a", cold_prompt(0)),
        make_request("b", cold_prompt(1)),
        make_request("c", cold_prompt(2)),
    )
    _, admitted = step(scheduler)
    assert admitted == ["a", "b", "c"]
    abort(scheduler, "a", "b", "c")

    # Second round, now with prompts the cache has seen before.
    add(
        scheduler,
        make_request("d", cold_prompt(3)),
        make_request("a2", cold_prompt(0)),
    )
    output, admitted = step(scheduler)
    assert sorted(admitted) == ["a2", "d"]
    assert set(output.num_scheduled_tokens) == {"a2", "d"}
