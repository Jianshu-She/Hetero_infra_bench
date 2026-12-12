"""Hidden check: finding the end of reasoning for structured outputs.

Two kinds of tests:

* "result" tests: what the manager decides (is reasoning over, where, which
  bitmask rows are constrained, what is left in the grammar). They use plain
  lists as token history. Most of them pass on the starting code and guard
  existing behaviour.
* "cost" tests: the same scenarios with a token history that counts how many
  of its elements are read (CountingHistory). With an engine-based reasoning
  parser, one call may read only a number of elements proportional to the
  step's new tokens, never to the length of the history. Nothing is timed.
"""

import pytest
from so_helpers import (
    FILLER,
    FULL,
    THINK_END,
    THINK_START,
    CountingHistory,
    FakeGrammar,
    StubRequest,
    engine_reasoner_cls,
    make_engine_reasoner,
    make_manager,
    make_stub_tokenizer,
    rows_of,
    state_mask,
)

from vllm.reasoning.abs_reasoning_parsers import ReasoningParser

A, B, C = 31, 32, 33  # tokens the fake grammar accepts
X = 77  # a token the fake grammar rejects
SMALL = 40
LARGE = 200_000


def make_data(n: int) -> list[int]:
    """Prompt, an opening think marker, then ordinary reasoning tokens."""
    assert n >= 8
    return [1, 2, 3, THINK_START] + [FILLER] * (n - 4)


def budget(window: int) -> int:
    """Element reads allowed in one call for a step of `window` new tokens."""
    return 4 * window + 8


def setup(n: int, tail=(), *, counting: bool, reasoner=None, request_id="r0"):
    data = make_data(n) + list(tail)
    history = CountingHistory(data) if counting else data
    reasoner = reasoner if reasoner is not None else make_engine_reasoner()
    grammar = FakeGrammar({A, B, C})
    request = StubRequest(request_id, history, grammar, reasoner)
    manager = make_manager()
    manager.reasoner_cls = type(reasoner)
    return manager, request, grammar, history, data


def reads_of(history) -> int:
    return history.reads if isinstance(history, CountingHistory) else 0


# --------------------------------------------------------------------------
# should_advance with the step's new tokens
# --------------------------------------------------------------------------


def advance_with_new_tokens(n, new_token_ids, *, counting):
    manager, request, grammar, history, data = setup(
        n, new_token_ids, counting=counting
    )
    result = manager.should_advance(request, new_token_ids=list(new_token_ids))
    sreq = request.structured_output_request
    trimmed = manager.trim_reasoning_for_advance(request, list(new_token_ids))
    return (
        result,
        sreq.reasoning_ended,
        sreq.reasoning_end_token_index,
        trimmed,
        reads_of(history),
    )


ADVANCE_CASES = {
    # name: (new tokens, expected result, offset of the marker or None, trimmed)
    "marker_in_middle": ([FILLER, 198, THINK_END, A], True, 2, [A]),
    "marker_first": ([THINK_END, A, B], True, 0, [A, B]),
    "marker_last": ([FILLER, FILLER, THINK_END], True, 2, []),
    "marker_alone": ([THINK_END], True, 0, []),
    "no_marker": ([FILLER, 198, 271], False, None, [FILLER, 198, 271]),
    "no_marker_one_token": ([FILLER], False, None, [FILLER]),
}


@pytest.mark.parametrize("case", ADVANCE_CASES)
def test_advance_new_tokens_result(case):
    new, want, offset, want_trim = ADVANCE_CASES[case]
    result, ended, index, trimmed, _ = advance_with_new_tokens(
        SMALL, new, counting=False
    )
    assert bool(result) is want
    assert bool(ended) is want
    assert index == (None if offset is None else SMALL + offset)
    assert trimmed == want_trim


@pytest.mark.parametrize("case", ADVANCE_CASES)
def test_advance_new_tokens_cost(case):
    new, want, offset, want_trim = ADVANCE_CASES[case]
    for n in (LARGE, SMALL):
        result, ended, index, trimmed, reads = advance_with_new_tokens(
            n, new, counting=True
        )
        assert bool(result) is want
        assert bool(ended) is want
        assert index == (None if offset is None else n + offset)
        assert trimmed == want_trim
        assert reads <= budget(len(new)), (
            f"history of {n + len(new)} tokens, step of {len(new)} new tokens: "
            f"{reads} elements of the history were read"
        )


# --------------------------------------------------------------------------
# should_advance without new tokens (the caller that validates draft tokens)
# --------------------------------------------------------------------------


def advance_without_new_tokens(n, tail, placeholders, *, counting):
    manager, request, grammar, history, data = setup(n, tail, counting=counting)
    request.num_computed_tokens = len(data)
    request.num_output_placeholders = placeholders
    result = manager.should_advance(request)
    sreq = request.structured_output_request
    return result, sreq.reasoning_ended, sreq.reasoning_end_token_index, reads_of(
        history
    )


NO_NEW_CASES = {
    # name: (last tokens of the history, placeholders, result, marker offset)
    "marker_then_one": ([THINK_END, A], 2, True, 0),
    "marker_is_newest": ([FILLER, THINK_END], 2, True, 1),
    "marker_single": ([THINK_END], 1, True, 0),
    "no_marker": ([FILLER, FILLER, FILLER], 3, False, None),
}


@pytest.mark.parametrize("case", NO_NEW_CASES)
def test_advance_placeholder_window_result(case):
    tail, placeholders, want, offset = NO_NEW_CASES[case]
    result, ended, index, _ = advance_without_new_tokens(
        SMALL, tail, placeholders, counting=False
    )
    assert bool(result) is want
    assert bool(ended) is want
    assert index == (None if offset is None else SMALL + offset)


@pytest.mark.parametrize("case", NO_NEW_CASES)
def test_advance_placeholder_window_cost(case):
    tail, placeholders, want, offset = NO_NEW_CASES[case]
    for n in (LARGE, SMALL):
        result, ended, index, reads = advance_without_new_tokens(
            n, tail, placeholders, counting=True
        )
        assert bool(result) is want
        assert bool(ended) is want
        assert index == (None if offset is None else n + offset)
        assert reads <= budget(placeholders), (
            f"history of {n + len(tail)} tokens, window of {placeholders} "
            f"tokens: {reads} elements of the history were read"
        )


# --------------------------------------------------------------------------
# grammar_bitmask with draft tokens
# --------------------------------------------------------------------------


def bitmask_for_drafts(n, drafts, *, counting, reasoner=None):
    manager, request, grammar, history, data = setup(
        n, counting=counting, reasoner=reasoner
    )
    bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={request.request_id: list(drafts)},
    )
    assert bitmask is not None
    sreq = request.structured_output_request
    return (
        rows_of(bitmask),
        list(grammar.accepted),
        sreq.reasoning_ended,
        sreq.reasoning_end_token_index,
        reads_of(history),
    )


S0, S1, S2 = state_mask(0), state_mask(1), state_mask(2)

BITMASK_CASES = {
    # name: (draft tokens, expected rows: one per draft + one bonus row)
    "no_marker": ([FILLER, FILLER, FILLER, FILLER], [FULL] * 5),
    "marker_then_valid": (
        [FILLER, THINK_END, A, B],
        [FULL, FULL, S0, S1, S2],
    ),
    "marker_then_valid_then_padding": (
        [FILLER, THINK_END, A, -1],
        [FULL, FULL, S0, S1, FULL],
    ),
    "marker_first": ([THINK_END, A, B, C], [FULL, S0, S1, S2, state_mask(3)]),
    "marker_last": ([FILLER, FILLER, FILLER, THINK_END], [FULL] * 4 + [S0]),
    "marker_then_rejected_draft": (
        [FILLER, THINK_END, X, A],
        [FULL, FULL, S0, S0, S1],
    ),
    "marker_then_padding": ([THINK_END, -1, -1, -1], [FULL, S0, FULL, FULL, FULL]),
    "all_padding": ([-1, -1, -1, -1], [FULL] * 5),
    "one_draft_marker": ([THINK_END], [FULL, S0]),
    "eight_drafts": (
        [FILLER] * 5 + [THINK_END, A, B],
        [FULL] * 6 + [S0, S1, S2],
    ),
}


def check_bitmask_outcome(case, rows, accepted, ended, index):
    drafts, want_rows = BITMASK_CASES[case]
    assert rows == want_rows
    # Draft tokens are only tried out: the grammar is left as it was and
    # nothing about the request is recorded as final.
    assert accepted == []
    assert ended is False
    assert index is None


@pytest.mark.parametrize("case", BITMASK_CASES)
def test_bitmask_drafts_result(case):
    drafts, _ = BITMASK_CASES[case]
    rows, accepted, ended, index, _ = bitmask_for_drafts(
        SMALL, drafts, counting=False
    )
    check_bitmask_outcome(case, rows, accepted, ended, index)


@pytest.mark.parametrize("case", BITMASK_CASES)
def test_bitmask_drafts_cost(case):
    drafts, _ = BITMASK_CASES[case]
    for n in (LARGE, SMALL):
        rows, accepted, ended, index, reads = bitmask_for_drafts(
            n, drafts, counting=True
        )
        check_bitmask_outcome(case, rows, accepted, ended, index)
        assert reads <= budget(len(drafts)), (
            f"history of {n} tokens, {len(drafts)} draft tokens: "
            f"{reads} elements of the history were read"
        )


def test_bitmask_two_requests_in_one_batch():
    """One request still reasoning, one already past it."""
    manager, req_a, grammar_a, hist_a, _ = setup(LARGE, counting=True)
    reasoner = req_a.structured_output_request.reasoner
    data_b = make_data(LARGE) + [THINK_END, A]
    hist_b = CountingHistory(data_b)
    grammar_b = FakeGrammar({A, B, C})
    grammar_b.accepted.append(A)
    req_b = StubRequest("r1", hist_b, grammar_b, reasoner=None)
    req_b.structured_output_request.reasoning_ended = True
    req_b.structured_output_request.reasoning_end_token_index = LARGE

    bitmask = manager.grammar_bitmask(
        requests={"r0": req_a, "r1": req_b},
        structured_output_request_ids=["r0", "r1"],
        scheduled_spec_decode_tokens={
            "r0": [FILLER, THINK_END, A],
            "r1": [B, C, -1],
        },
    )
    assert rows_of(bitmask) == [
        FULL,
        FULL,
        S0,
        S1,  # r0: three drafts + bonus row
        S1,
        S2,
        state_mask(3),
        state_mask(3),  # r1: three drafts + bonus row
    ]
    assert grammar_a.accepted == []
    assert grammar_b.accepted == [A]
    assert hist_a.reads <= budget(3)
    assert hist_b.reads <= budget(3)


# --------------------------------------------------------------------------
# A whole request, step by step, the way the scheduler drives the manager
# --------------------------------------------------------------------------


def run_request(prefix_len: int, steps: int, *, counting: bool):
    """Each step: bitmask for 4 draft tokens, then 2 accepted tokens arrive,
    then the two should_advance calls. Reasoning ends in the last step.
    Returns the per-step observations and the total number of history reads.
    """
    data = make_data(prefix_len)
    history = CountingHistory(data) if counting else data
    reasoner = make_engine_reasoner()
    grammar = FakeGrammar({A, B, C})
    request = StubRequest("r0", history, grammar, reasoner)
    manager = make_manager()
    manager.reasoner_cls = type(reasoner)
    sreq = request.structured_output_request
    log = []
    per_step_reads = []

    for step in range(steps):
        before = reads_of(history)
        last = step == steps - 1
        drafts = [FILLER, FILLER, FILLER, -1] if step % 3 else [FILLER] * 4
        bitmask = manager.grammar_bitmask(
            requests={"r0": request},
            structured_output_request_ids=["r0"],
            scheduled_spec_decode_tokens={"r0": drafts},
        )
        rows = rows_of(bitmask)

        new = [THINK_END, A] if last else [FILLER, 198]
        data.extend(new)
        request.num_computed_tokens = len(data)
        request.num_output_placeholders = 0
        first = manager.should_advance(request, new_token_ids=list(new))
        trimmed = manager.trim_reasoning_for_advance(request, list(new))
        if first and trimmed:
            assert grammar.accept_tokens("r0", trimmed)
        # the draft-validation caller of the same step
        request.num_output_placeholders = 2
        second = manager.should_advance(request)
        log.append((rows, bool(first), trimmed, bool(second), sreq.reasoning_ended))
        per_step_reads.append(reads_of(history) - before)

    # one more step after reasoning ended: rows are constrained
    bitmask = manager.grammar_bitmask(
        requests={"r0": request},
        structured_output_request_ids=["r0"],
        scheduled_spec_decode_tokens={"r0": [B, C, -1, -1]},
    )
    final_rows = rows_of(bitmask)
    return log, final_rows, sreq.reasoning_end_token_index, per_step_reads, grammar


def check_run(log, final_rows, end_index, grammar, prefix_len, steps):
    for rows, first, trimmed, second, ended in log[:-1]:
        assert rows == [FULL] * 5
        assert first is False and second is False
        assert trimmed == [FILLER, 198]
        assert ended is False
    rows, first, trimmed, second, ended = log[-1]
    assert rows == [FULL] * 5
    assert first is True and second is True
    assert trimmed == [A]
    assert ended is True
    assert end_index == prefix_len + 2 * (steps - 1)
    assert final_rows == [S1, S2, state_mask(3), FULL, state_mask(3)]
    assert grammar.accepted == [A]


def test_whole_request_result():
    steps = 12
    log, final_rows, end_index, _, grammar = run_request(SMALL, steps, counting=False)
    check_run(log, final_rows, end_index, grammar, SMALL, steps)


def test_whole_request_cost():
    steps = 60
    prefix = 50_000
    log, final_rows, end_index, per_step, grammar = run_request(
        prefix, steps, counting=True
    )
    check_run(log, final_rows, end_index, grammar, prefix, steps)
    # one step = one bitmask call (4 drafts) + two should_advance calls (2 tokens)
    per_step_budget = budget(4) + 2 * budget(2)
    worst = max(per_step)
    assert worst <= per_step_budget, (
        f"history of about {prefix} tokens: a single step read {worst} of its "
        f"elements (allowed: {per_step_budget})"
    )


def test_cost_same_for_short_and_long_history():
    """The number of elements read does not depend on the history length."""
    new = [FILLER, THINK_END, A]
    drafts = [FILLER, THINK_END, A, B]
    counts = []
    for n in (SMALL, 5_000, LARGE):
        r1 = advance_with_new_tokens(n, new, counting=True)[-1]
        r2 = advance_without_new_tokens(n, new, 3, counting=True)[-1]
        r3 = bitmask_for_drafts(n, drafts, counting=True)[-1]
        counts.append((r1, r2, r3))
    assert counts[0] == counts[1] == counts[2], counts


# --------------------------------------------------------------------------
# Parsers that are not engine-based keep their behaviour
# --------------------------------------------------------------------------


class _LegacyBase(ReasoningParser):
    """Smallest complete parser of the older (not engine-based) kind."""

    def __init__(self, tokenizer=None, *args, **kwargs):
        super().__init__(tokenizer or make_stub_tokenizer(), *args, **kwargs)
        self.streaming_calls: list[tuple[int, list[int]]] = []

    def is_reasoning_end(self, input_ids):
        return THINK_END in list(input_ids)

    def extract_content_ids(self, input_ids):
        return list(input_ids)

    def extract_reasoning(self, model_output, request):
        return None, model_output

    def extract_reasoning_streaming(self, *args, **kwargs):
        return None


class SingleTokenLegacy(_LegacyBase):
    """Fires when the marker is among the delta tokens."""

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        delta = list(delta_ids)
        self.streaming_calls.append((len(input_ids), delta))
        return THINK_END in delta


REOPEN = 204


class NewestMarkerLegacy(_LegacyBase):
    """Answers by the newest marker in the delta: a later 'reopen' token
    hides an earlier end marker when several tokens are given at once."""

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        for token in reversed(list(delta_ids)):
            if token == THINK_END:
                return True
            if token == REOPEN:
                return False
        return False


class WholeDeltaOnlyLegacy(_LegacyBase):
    """Recognises a two-token marker (A then B) only when it sees both
    tokens in one delta; never fires for a single token."""

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        delta = list(delta_ids)
        return any(delta[i : i + 2] == [A, B] for i in range(len(delta)))


class FullSequenceLegacy(_LegacyBase):
    """Ignores the delta and looks at the whole sequence it is given."""

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        return THINK_END in list(input_ids)


@pytest.mark.parametrize("case", ["marker_in_middle", "marker_last", "no_marker"])
def test_legacy_advance_new_tokens(case):
    new, want, offset, want_trim = ADVANCE_CASES[case]
    manager, request, grammar, history, data = setup(
        SMALL, new, counting=False, reasoner=SingleTokenLegacy()
    )
    result = manager.should_advance(request, new_token_ids=list(new))
    sreq = request.structured_output_request
    assert bool(result) is want
    assert bool(sreq.reasoning_ended) is want
    assert sreq.reasoning_end_token_index == (
        None if offset is None else SMALL + offset
    )
    assert manager.trim_reasoning_for_advance(request, list(new)) == want_trim


def test_legacy_advance_gets_whole_sequence_and_delta():
    """An older parser is still asked about (whole sequence, new tokens)."""
    new = [FILLER, 198]
    reasoner = SingleTokenLegacy()
    manager, request, grammar, history, data = setup(
        SMALL, new, counting=False, reasoner=reasoner
    )
    assert not manager.should_advance(request, new_token_ids=list(new))
    assert reasoner.streaming_calls
    length, delta = reasoner.streaming_calls[0]
    assert length == SMALL + len(new)
    assert delta == new


def test_legacy_marker_seen_only_on_whole_delta_pins_last_index():
    new = [FILLER, A, B, C]
    manager, request, grammar, history, data = setup(
        SMALL, new, counting=False, reasoner=WholeDeltaOnlyLegacy()
    )
    assert manager.should_advance(request, new_token_ids=list(new))
    sreq = request.structured_output_request
    assert sreq.reasoning_ended is True
    # no single token triggers the parser: the whole step counts as reasoning
    assert sreq.reasoning_end_token_index == SMALL + len(new) - 1
    assert manager.trim_reasoning_for_advance(request, list(new)) == []


def test_legacy_full_sequence_parser_with_empty_window():
    """The placeholder window may start past the end of the history."""
    reasoner = FullSequenceLegacy()
    manager, request, grammar, history, data = setup(
        SMALL, [THINK_END, A], counting=False, reasoner=reasoner
    )
    request.num_computed_tokens = len(data) + 4
    request.num_output_placeholders = 1
    assert manager.should_advance(request)
    sreq = request.structured_output_request
    assert sreq.reasoning_ended is True
    assert sreq.reasoning_end_token_index == len(data) - 1


@pytest.mark.parametrize(
    "case",
    ["no_marker", "marker_then_valid", "marker_then_valid_then_padding", "marker_last"],
)
def test_legacy_bitmask_drafts(case):
    drafts, _ = BITMASK_CASES[case]
    rows, accepted, ended, index, _ = bitmask_for_drafts(
        SMALL, drafts, counting=False, reasoner=SingleTokenLegacy()
    )
    check_bitmask_outcome(case, rows, accepted, ended, index)


def test_legacy_bitmask_order_sensitive_parser_is_asked_token_by_token():
    """The draft window closes reasoning and then 'reopens' it. Asked about
    the whole window at once this parser says 'not ended'; asked one draft at
    a time it finds the end marker, and everything after it is constrained."""
    drafts = [FILLER, THINK_END, A, REOPEN]
    assert not NewestMarkerLegacy().is_reasoning_end_streaming([], drafts)
    rows, accepted, ended, index, _ = bitmask_for_drafts(
        SMALL, drafts, counting=False, reasoner=NewestMarkerLegacy()
    )
    assert rows == [FULL, FULL, S0, S1, S1]
    assert accepted == []
    assert ended is False


def test_legacy_bitmask_whole_window_only_parser_does_not_end_reasoning():
    """Draft tokens are judged one at a time for older parsers, so a marker
    that needs two tokens is not found among drafts."""
    drafts = [FILLER, A, B, C]
    rows, accepted, ended, index, _ = bitmask_for_drafts(
        SMALL, drafts, counting=False, reasoner=WholeDeltaOnlyLegacy()
    )
    assert rows == [FULL] * 5
    assert accepted == []


# --------------------------------------------------------------------------
# Other existing behaviour
# --------------------------------------------------------------------------


def test_reasoning_already_ended_needs_no_parser():
    manager, request, grammar, history, data = setup(LARGE, counting=True)
    sreq = request.structured_output_request
    sreq.reasoning_ended = True
    sreq.reasoner = None
    assert manager.should_advance(request, new_token_ids=[A]) is True
    assert manager.should_advance(request) is True
    assert manager.should_fill_bitmask(request) is True
    assert sreq.reasoner is None
    assert history.reads == 0


def test_enable_in_reasoning_constrains_everything():
    manager, request, grammar, history, data = setup(SMALL, counting=False)
    manager.enable_in_reasoning = True
    bitmask = manager.grammar_bitmask(
        requests={"r0": request},
        structured_output_request_ids=["r0"],
        scheduled_spec_decode_tokens={"r0": [A, B, -1]},
    )
    assert rows_of(bitmask) == [S0, S1, S2, S2]
    assert grammar.accepted == []


def test_no_reasoning_parser_configured():
    manager, request, grammar, history, data = setup(SMALL, counting=False)
    manager.reasoner_cls = None
    request.structured_output_request.reasoner = None
    assert manager.should_advance(request, new_token_ids=[A]) is True
    bitmask = manager.grammar_bitmask(
        requests={"r0": request},
        structured_output_request_ids=["r0"],
        scheduled_spec_decode_tokens={"r0": [A, B]},
    )
    assert rows_of(bitmask) == [S0, S1, S2]


def test_parser_is_built_lazily_from_the_configured_class():
    manager, request, grammar, history, data = setup(
        SMALL, [FILLER, THINK_END, A], counting=False
    )
    manager.reasoner_cls = engine_reasoner_cls()
    manager.tokenizer = make_stub_tokenizer()
    sreq = request.structured_output_request
    sreq.reasoner = None
    assert manager.should_advance(request, new_token_ids=[FILLER, THINK_END, A])
    assert isinstance(sreq.reasoner, engine_reasoner_cls())
    assert sreq.reasoning_end_token_index == SMALL + 1


def test_engine_parser_reasoning_query_still_works():
    """The parser's own whole-sequence query keeps its meaning."""
    reasoner = make_engine_reasoner()
    assert reasoner.is_reasoning_end([1, THINK_START, FILLER, THINK_END, A])
    assert not reasoner.is_reasoning_end([1, THINK_START, FILLER, FILLER])
    assert not reasoner.is_reasoning_end(
        [1, THINK_START, FILLER, THINK_END, A, THINK_START, FILLER]
    )
