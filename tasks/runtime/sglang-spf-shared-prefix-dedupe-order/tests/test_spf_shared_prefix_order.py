"""Hidden check: which request of a shared-prefix group runs first.

Everything is driven through SchedulePolicy.calc_priority (the order in which
the scheduler admits waiting requests). CPU only, no model, no network.
"""

from array import array

import pytest
import torch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

# Number of leading tokens two waiting requests must have in common to be
# treated as "sharing a prefix" (the project default).
SHARE = 32


@pytest.fixture(autouse=True)
def _server_args():
    override = get_context().override_server_args()
    override.install()
    yield
    override.restore()


def make_policy(name="shortest-prefill-first", tree_cache=None):
    return SchedulePolicy(
        policy=name,
        tree_cache=tree_cache or RadixCache.create_simulated(),
        enable_hierarchical_cache=True,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
    )


def make_req(rid, ids, arrived, **kwargs):
    req = Req(rid, "", array("q", ids), SamplingParams(), **kwargs)
    req.full_untruncated_fill_ids = req.origin_input_ids[:]
    req.time_stats.wait_queue_entry_time = arrived
    return req


def order(policy, queue):
    return [r.rid for r in policy.calc_priority(list(queue))]


def prefix(group):
    """SHARE tokens that are unique to `group`."""
    base = 100_000 * (group + 1)
    return list(range(base, base + SHARE))


def tail(seed, n):
    base = 1_000_000 * (seed + 1)
    return list(range(base, base + n))


# ---------------------------------------------------------------- the bug


def test_short_request_is_not_held_behind_long_one_with_same_prefix():
    # The scenario of the upstream regression test.
    shared = list(range(32))
    long = make_req("long", shared + list(range(1000, 5000)), 0)
    other = make_req("other", list(range(20000, 26000)), 1)
    short = make_req("short", shared + list(range(9000, 9393)), 2)
    assert order(make_policy(), [long, other, short]) == ["short", "other", "long"]


def test_three_way_group_runs_only_its_shortest():
    p = prefix(0)
    long = make_req("long", p + tail(1, 3000), 0)
    mid = make_req("mid", p + tail(2, 800), 1)
    short = make_req("short", p + tail(3, 100), 2)
    lone = make_req("lone", tail(4, 2000), 3)
    # short runs for the group; lone is unrelated; the two held requests come
    # last, shorter one first.
    assert order(make_policy(), [long, mid, short, lone]) == [
        "short",
        "lone",
        "mid",
        "long",
    ]


def test_shortest_in_the_middle_of_the_queue():
    p = prefix(0)
    mid = make_req("mid", p + tail(1, 900), 0)
    short = make_req("short", p + tail(2, 50), 1)
    long = make_req("long", p + tail(3, 5000), 2)
    assert order(make_policy(), [mid, short, long]) == ["short", "mid", "long"]


def test_two_groups_each_run_their_own_shortest():
    a, b = prefix(0), prefix(1)
    a_long = make_req("a_long", a + tail(1, 4000), 0)
    b_long = make_req("b_long", b + tail(2, 3000), 1)
    b_short = make_req("b_short", b + tail(3, 500), 2)
    a_short = make_req("a_short", a + tail(4, 200), 3)
    assert order(make_policy(), [a_long, b_long, b_short, a_short]) == [
        "a_short",
        "b_short",
        "b_long",
        "a_long",
    ]


def test_group_is_per_extra_key():
    # Same tokens under a different extra_key are a different cache entry, so
    # they do not belong to the same group.
    p = prefix(0)
    long_a = make_req("long_a", p + tail(1, 4000), 0, extra_key="A")
    short_b = make_req("short_b", p + tail(2, 400), 1, extra_key="B")
    mid_a = make_req("mid_a", p + tail(3, 1000), 2, extra_key="A")
    assert order(make_policy(), [long_a, short_b, mid_a]) == [
        "short_b",
        "mid_a",
        "long_a",
    ]


def test_result_is_stable_across_repeated_calls():
    # The scheduler calls calc_priority every step with the same waiting
    # requests; the answer must not flip between calls.
    p = prefix(0)
    long = make_req("long", p + tail(1, 2500), 0)
    short = make_req("short", p + tail(2, 300), 1)
    other = make_req("other", tail(3, 1200), 2)
    policy = make_policy()
    queue = [long, short, other]
    for _ in range(3):
        queue = policy.calc_priority(queue)
        assert [r.rid for r in queue] == ["short", "other", "long"]


def test_shared_part_longer_than_the_threshold():
    # The two requests agree on far more than SHARE tokens; still one group.
    common = prefix(0) + tail(9, 700)
    long = make_req("long", common + tail(1, 3000), 0)
    short = make_req("short", common + tail(2, 20), 1)
    other = make_req("other", tail(3, 1500), 2)
    assert order(make_policy(), [long, short, other]) == ["short", "other", "long"]


def test_comparison_tree_keeps_only_the_deciding_tokens():
    # Only the first SHARE tokens of a request can decide whether it shares a
    # prefix with another waiting request. Whatever is stored for that
    # comparison must not grow with the prompt length.
    policy = make_policy()
    reqs = [make_req(f"r{i}", prefix(i) + tail(i, 6000), i) for i in range(4)]
    reqs.append(make_req("dup", prefix(0) + tail(50, 10), 9))
    got = order(policy, reqs)
    assert got == ["dup", "r1", "r2", "r3", "r0"]
    assert policy.waiting_queue_radix_tree.total_size() <= SHARE * len(reqs)


# ------------------------------------------- behaviour that must not change


def test_already_shortest_first_group_is_unchanged():
    p = prefix(0)
    short = make_req("short", p + tail(1, 100), 0)
    long = make_req("long", p + tail(2, 4000), 1)
    other = make_req("other", tail(3, 1000), 2)
    assert order(make_policy(), [short, long, other]) == ["short", "other", "long"]


def test_requests_sharing_fewer_tokens_are_not_grouped():
    # 31 common tokens is below the threshold: nobody is held, plain
    # shortest-first order.
    almost = prefix(0)[: SHARE - 1]
    long = make_req("long", almost + tail(1, 4000), 0)
    short = make_req("short", almost + tail(2, 300), 1)
    other = make_req("other", tail(3, 1000), 2)
    assert order(make_policy(), [long, short, other]) == ["short", "other", "long"]


def test_prompts_shorter_than_the_threshold_are_never_held():
    same = list(range(500, 520))
    a = make_req("a", same, 0)
    b = make_req("b", same, 1)
    c = make_req("c", tail(1, 200), 2)
    assert order(make_policy(), [c, a, b]) == ["a", "b", "c"]


def test_requests_with_a_cached_prefix_are_not_held():
    # Both requests continue a prefix that is already in the real cache, so
    # neither has to wait for the other: plain shortest-first order.
    cache = RadixCache.create_simulated()
    cached = prefix(0) + tail(9, 96)
    cache.insert(
        InsertParams(
            key=RadixKey(token_ids=array("q", cached), extra_key=None),
            value=torch.empty(len(cached), dtype=torch.bool),
        )
    )
    long = make_req("long", cached + tail(1, 3000), 0)
    short = make_req("short", cached + tail(2, 200), 1)
    cold = make_req("cold", tail(3, 1000), 2)
    assert order(make_policy(tree_cache=cache), [long, short, cold]) == [
        "short",
        "cold",
        "long",
    ]
    assert long.prefix_len == len(cached) and short.prefix_len == len(cached)


def test_longest_prefix_policy_still_keeps_the_first_arrival():
    # Only shortest-prefill-first changes. Under "lpm" the first request of a
    # shared-prefix group in queue order keeps running and later ones are held.
    p = prefix(0)
    long = make_req("long", p + tail(1, 4000), 0)
    other = make_req("other", tail(2, 6000), 1)
    short = make_req("short", p + tail(3, 400), 2)
    assert order(make_policy("lpm"), [long, other, short]) == [
        "long",
        "other",
        "short",
    ]
