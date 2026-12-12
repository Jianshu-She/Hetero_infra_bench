"""Hidden check: an admission pass must keep room, in every sliding-window
pool, for the rows that already-running requests will still add while they
decode.

Everything here goes through `PrefillAdder`, the object the scheduler builds
once per admission pass. Two things are observed:

* whether a waiting request is admitted (`add_one_req`, `can_run_list`);
* `PrefillAdder(...).memory_budget.window_offsets`, the per-window count of
  rows the pass has committed so far (an attribute that exists before the
  fix; the instruction names it).

CPU only, no model, no network.
"""

import contextlib
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Imported up front on purpose: `_retire_at_once` patches a name in each of
# these modules, and a module first imported while another patch is active
# would keep the patched function for good.
import sglang.srt.managers.scheduler  # noqa: F401
import sglang.srt.mem_cache.prefill_budget  # noqa: F401
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement, window_retirement
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.test_utils import published_topology
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    setup_allocator_context,
)

_RETIREMENT_NAMES = (
    "sglang.srt.mem_cache.kv.alloc.demand.window_retirement",
    "sglang.srt.mem_cache.prefill_budget.window_retirement",
    "sglang.srt.managers.scheduler.window_retirement",
)


@contextlib.contextmanager
def _retire_at_once():
    """Window rows retire as soon as they leave the window (no lag, no
    batching), whichever module the code under test reads the rule from."""
    with contextlib.ExitStack() as stack:
        for target in _RETIREMENT_NAMES:
            stack.enter_context(
                patch(target, return_value=WindowRetirement(0, 0, 1))
            )
        yield


# --------------------------------------------------------------------------
# Part 1: admission on a real (CPU) unified allocator
# --------------------------------------------------------------------------


def _shared_allocator(*, page_size, pool_tokens, window=8):
    """A token pool plus one sliding-window pool named "window", sharing one
    memory, each sized to ``pool_tokens`` rows."""
    setup_allocator_context()
    allocator = build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=page_size,
        start_layer=0,
        end_layer=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
        full_max_total_num_tokens=pool_tokens,
        swa_max_total_num_tokens=pool_tokens,
    ).token_to_kv_pool_allocator
    allocator.storage.bind_window_retention(window, None)
    return allocator


def _admission_cache():
    return SimpleNamespace(
        sliding_window_size=8,
        window_retain_size=lambda name: 8 if name == "window" else 32,
        full_evictable_size=lambda: 0,
        window_evictable_size=lambda component: 0,
        supports_prefix_sharing=lambda: True,
        window_checkpoint_interval=lambda: 0,
        transfers_in_flight=lambda: False,
        supports_mamba=lambda: False,
        lock=lambda node: None,
        unlock=lambda lock: None,
        finish_storage_prefetch_admission=lambda *args, **kwargs: None,
    )


PAGE, PROMPT, MAX_NEW = 4, 12, 32


def _request(rid):
    req = Req(
        rid, None, array("q", [1] * PROMPT), SamplingParams(max_new_tokens=MAX_NEW)
    )
    req.refresh_fill_ids()
    return req


def _adder(allocator, cache, running):
    return PrefillAdder(
        page_size=PAGE,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=SimpleNamespace(reqs=running),
        new_token_ratio=1.0,
        rem_input_tokens=1024,
        rem_chunk_tokens=16,
    )


def _next_pass(pool_tokens, *, running=1, still_running=True):
    """Admit ``running`` identical requests one pass after another into an
    empty pool and let each one's prefill run: the prefix tree takes over its
    12 prompt rows and it has sampled 1 of its 32 tokens. Then build the next
    pass, with those requests as its running batch (or, if ``still_running``
    is false, with an empty running batch although their rows are still
    taken), and offer it request B, identical to the others.

    Returns (adder of that pass, result of add_one_req(B)); the adder also
    carries ``offsets_before_adding``, a copy of
    ``memory_budget.window_offsets`` taken before B was offered."""
    with _retire_at_once():
        allocator = _shared_allocator(page_size=PAGE, pool_tokens=pool_tokens)
        cache = _admission_cache()
        decoding = []
        for i in range(running):
            req = _request(f"A{i}")
            adder = _adder(allocator, cache, list(decoding))
            result = adder.add_one_req(
                req, has_chunked_req=False, truncation_align_size=None
            )
            assert result == AddReqResult.CONTINUE and adder.can_run_list == [req], (
                f"setup: request A{i} must be admitted into a pool of "
                f"{pool_tokens} rows beside {i} running request(s)"
            )
            assert allocator.alloc(PROMPT) is not None
            req.kv.req_pool_idx = i
            req.kv.protect_prefix(PROMPT)
            req.kv.kv_allocated_len = req.kv.kv_committed_len = PROMPT
            req.output_ids.append(7)
            decoding.append(req)
        adder = _adder(allocator, cache, decoding if still_running else [])
        adder.offsets_before_adding = dict(adder.memory_budget.window_offsets)
        result = adder.add_one_req(
            _request("B"), has_chunked_req=False, truncation_align_size=None
        )
        return adder, result


class TestAdmissionBesideRunningRequests(unittest.TestCase):
    # Row counts below were measured, not guessed. With the starting code B is
    # admitted from 72 rows up beside one running request and from 128 rows
    # up beside three. Each running request still adds 12 rows to the window
    # pool (8 retained rows that straddle up to 3 pages of 4). Reserving
    # exactly that moves the thresholds to 76 and 144; reserving 4 pages more
    # per request (the most the instruction allows) moves them to 84 and 168.

    def test_refuses_what_only_fits_in_the_running_requests_window_rows(self):
        for running, pool_tokens in ((1, 72), (3, 128), (3, 136)):
            with self.subTest(running=running, pool_tokens=pool_tokens):
                adder, result = _next_pass(pool_tokens, running=running)
                self.assertEqual(adder.can_run_list, [])
                self.assertEqual(result, AddReqResult.NO_TOKEN)

    def test_still_admits_when_there_is_room_for_all(self):
        # Not a blanket refusal and not a gross over-estimate.
        for running, pool_tokens in ((1, 84), (1, 96), (3, 168), (3, 176)):
            with self.subTest(running=running, pool_tokens=pool_tokens):
                adder, _ = _next_pass(pool_tokens, running=running)
                self.assertEqual(len(adder.can_run_list), 1)

    def test_nothing_is_reserved_without_running_requests(self):
        # Same memory state, but the earlier requests are not in the running
        # batch: nothing is held back for them (as before the fix).
        for running, pool_tokens in ((1, 72), (3, 128)):
            with self.subTest(running=running, pool_tokens=pool_tokens):
                adder, _ = _next_pass(
                    pool_tokens, running=running, still_running=False
                )
                self.assertEqual(adder.offsets_before_adding, {"window": 0})
                self.assertEqual(len(adder.can_run_list), 1)

    def test_reservation_is_in_window_offsets_before_any_request_is_added(self):
        for running in (1, 3):
            with self.subTest(running=running):
                adder, _ = _next_pass(176, running=running)
                committed = adder.offsets_before_adding["window"]
                self.assertGreaterEqual(committed, 12 * running)
                self.assertLessEqual(committed, (12 + 4 * PAGE) * running)

    def test_mixed_decode_rows_are_still_counted(self):
        # Existing behaviour: a pass that also runs decode steps ("mixed"
        # chunked prefill) starts every window's count at that many rows.
        with _retire_at_once():
            allocator = _shared_allocator(page_size=PAGE, pool_tokens=96)
            adder = PrefillAdder(
                page_size=PAGE,
                tree_cache=_admission_cache(),
                token_to_kv_pool_allocator=allocator,
                running_batch=SimpleNamespace(reqs=[]),
                new_token_ratio=1.0,
                rem_input_tokens=1024,
                rem_chunk_tokens=16,
                num_mixed_decode_tokens=4,
            )
            self.assertEqual(dict(adder.memory_budget.window_offsets), {"window": 4})


class TestPoolWithoutWindows(unittest.TestCase):
    def test_plain_token_pool_admission_is_unchanged(self):
        # A pool with no sliding window must keep working with a running
        # batch (this passes before the fix and must keep passing).
        # 900 tokens remain free. A new 600-token prompt with 100 output tokens
        # fits only if the running request can stop before its remaining 300.
        for ignore_eos, decoded, should_admit in (
            (True, 100, False),
            (True, 350, True),
            (False, 100, True),
        ):
            with (
                self.subTest(ignore_eos=ignore_eos, decoded=decoded),
                published_topology(),
            ):
                allocator = TokenToKVPoolAllocator(
                    2048, torch.bfloat16, "cpu", None, False
                )
                allocator.alloc(1148)
                cache = RadixCache.create_simulated(mock_allocator=allocator)
                running = Req(
                    "running",
                    None,
                    array("q", [1]),
                    SamplingParams(max_new_tokens=400, ignore_eos=ignore_eos),
                )
                running.output_ids.extend([1] * decoded)
                waiting = Req(
                    "waiting",
                    None,
                    array("q", [2] * 600),
                    SamplingParams(max_new_tokens=100, ignore_eos=True),
                )
                waiting.init_next_round_input(cache)
                adder = PrefillAdder(
                    page_size=1,
                    tree_cache=cache,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=SimpleNamespace(reqs=[running]),
                    new_token_ratio=0.1,
                    rem_input_tokens=8192,
                    rem_chunk_tokens=8192,
                )
                result = adder.add_one_req(
                    waiting, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(bool(adder.can_run_list), should_admit)
                if not should_admit:
                    self.assertEqual(result, AddReqResult.NO_TOKEN)


# --------------------------------------------------------------------------
# Part 2: the reservation tracks what the scheduler's own window retirement
# really lets a decoding request add, at every step of its decode
# --------------------------------------------------------------------------


class _RetiringWindows(RadixCache):
    """A prefix-sharing cache with several sliding windows. Rows are retired
    by the scheduler's own code (`ScheduleBatch.maybe_evict_swa` ->
    `retire_window_rows`); this class only counts how many rows each window
    has freed."""

    swa_retain_window = None

    def __init__(self, windows, *, page_size, rows):
        self.disable = False
        self.windows = dict(windows)
        self.freed = dict.fromkeys(self.windows, 0)
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(rows).reshape(1, -1)
        )
        cache = self

        class Storage:
            def advance(self, req, frontier, *, window, window_sub_pool, **kwargs):
                def free(ids, start_pos):
                    cache.freed[window_sub_pool] += len(ids)

                retire_window_rows(
                    req,
                    frontier,
                    window_sub_pool=window_sub_pool,
                    sliding_window_size=window,
                    page_size=page_size,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=None,
                    supports_prefix_sharing=kwargs["shares_prefixes"],
                    retain_floor=kwargs["retain_floor"],
                    eviction_interval=kwargs["eviction_interval"],
                    free_segment=free,
                )

        self.token_to_kv_pool_allocator = SimpleNamespace(
            storage=Storage(),
            page_size=page_size,
            mamba_allocator=None,
            request_allocators={},
            window_pool_names=lambda: tuple(self.windows),
            free_group_begin=lambda: None,
            free_group_end=lambda: None,
            # read by PrefillAdder / create_prefill_budget
            pools_share_memory=True,
            has_window_pool=True,
        )

    def supports_swa(self):
        return True

    def supports_mamba(self):
        return False

    def supports_prefix_sharing(self):
        return True

    def window_lengths(self):
        return tuple(self.windows.items())

    def window_sub_pools(self):
        return self.window_lengths()

    def window_retention(self, req):
        return tuple((name, window, None) for name, window in self.windows.items())

    def window_retain_size(self, name):
        return self.windows[name]

    def window_checkpoint_interval(self):
        return 0


def _decode_trace(*, page, interval, prompt, new_tokens, windows):
    """Decode one request for ``new_tokens`` steps. Before every step, build
    the admission pass's `PrefillAdder` with the request as its running batch
    and record `memory_budget.window_offsets`. Also record, after every step,
    how many rows the request occupies in each window (its allocated rows,
    rounded up to pages, minus the rows that window has freed)."""
    cache = _RetiringWindows(windows, page_size=page, rows=prompt + new_tokens + page)
    allocator = cache.token_to_kv_pool_allocator
    req = Req(
        "R", None, array("q", [1] * prompt), SamplingParams(max_new_tokens=new_tokens)
    )
    req.kv.req_pool_idx = 0
    req.kv.set_row_len(prompt)
    batch = ScheduleBatch(
        reqs=[req],
        tree_cache=cache,
        req_to_token_pool=cache.req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        forward_mode=ForwardMode.DECODE,
    )

    def held():
        rows = -(-req.kv.kv_allocated_len // page) * page
        return {name: rows - freed for name, freed in cache.freed.items()}

    states, commitments = [held()], []
    for step in range(new_tokens):
        # `step` tokens are out, so the pass reserves for new_tokens - step.
        assert len(req.output_ids) == step
        adder = PrefillAdder(
            page_size=page,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=SimpleNamespace(reqs=[req]),
            new_token_ratio=1.0,
            rem_input_tokens=4096,
            rem_chunk_tokens=64,
        )
        commitments.append(dict(adder.memory_budget.window_offsets))
        if step == 0:
            # The prefill's result arrives after the first pass: from now on
            # the prefix tree owns the prompt rows.
            req.kv.protect_prefix(prompt)
        req.decode_batch_idx = step
        batch.maybe_evict_swa()
        req.kv.allocate_decode(1)
        req.output_ids.append(7)
        req.decode_batch_idx = step + 1
        states.append(held())
    return states, commitments


class TestReservationTracksRetirement(unittest.TestCase):
    # Rows are single-row pages here, so "pages" and "rows" are the same.
    CASES = (
        dict(page=1, interval=8, prompt=12, new_tokens=96, windows={"near": 8, "far": 20}),
        dict(page=1, interval=1, prompt=12, new_tokens=60, windows={"w": 8}),
        dict(page=1, interval=16, prompt=40, new_tokens=120, windows={"a": 4, "b": 32}),
        dict(page=1, interval=5, prompt=3, new_tokens=70, windows={"a": 16}),
        # shorter than both windows: nothing is ever retired
        dict(page=1, interval=8, prompt=12, new_tokens=10, windows={"near": 8, "far": 20}),
    )
    # A pass may commit this many pages more than the request really adds.
    SLACK_PAGES = 4

    def test_reserved_rows_cover_future_growth_without_gross_excess(self):
        for case in self.CASES:
            page, interval = case["page"], case["interval"]
            with self.subTest(**case), contextlib.ExitStack() as stack:
                setup_allocator_context()
                stack.enter_context(
                    envs.SGLANG_SWA_EVICTION_INTERVAL.override(interval)
                )
                stack.enter_context(
                    envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False)
                )
                # Precondition of the scenario, true before and after the fix:
                # decode allocates one row ahead and retires every `interval`.
                self.assertEqual(
                    window_retirement(shares_prefixes=True),
                    WindowRetirement(0, 1, interval),
                )
                states, commitments = _decode_trace(**case)
                for step, committed in enumerate(commitments):
                    for name in case["windows"]:
                        adds = max(s[name] for s in states[step:]) - states[step][name]
                        at = f"window {name}, pass {step}: committed {committed[name]}, request still adds {adds}"
                        self.assertGreaterEqual(committed[name], adds, at)
                        self.assertLessEqual(
                            committed[name] - adds, self.SLACK_PAGES * page, at
                        )


if __name__ == "__main__":
    unittest.main()
