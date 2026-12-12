# SPDX-License-Identifier: Apache-2.0
"""Hidden check: streaming the input of a custom tool call in the Responses API.

Part 1 (output): the events of the simple streaming processor must be equal,
message by message, to those of the starting code (an unchanged copy of it is
loaded from this folder), for well-formed tool-call arguments in any layout
and any split into pieces, and for plain text.

Part 2 (work): the Python work done per streamed piece must not grow with the
amount of input already streamed. Nothing is timed: Python function calls and
bytecode instructions are counted with `sys.monitoring`.
"""

import json
import random

import pytest

import stream_helpers as H
from vllm.entrypoints.generate.base.protocol import DeltaMessage

BASE = H.baseline()
CAND = H.candidate()


# --------------------------------------------------------------------------
# Input generators
# --------------------------------------------------------------------------

# Characters for payload text: plain, quotes and backslashes (escaped by
# json.dumps), control characters, whitespace of several kinds (also outside
# ASCII), a character outside the Basic Multilingual Plane, JSON punctuation.
ALPHABET = [
    "a", "b", " ", "  ", '"', "\\", "/", "\n", "\t", "\r", "\x01", "\x1f",
    "\x7f", "\x85", "\xa0", "é", "　", " ", "\U0001f600",
    "u", "d83d", "{", "}", ":", ",", "[", "]",
]  # fmt: skip

# Already-escaped pieces of a JSON string body. All are valid JSON, including
# upper-case hex digits, "\/", and surrogate halves written as \uXXXX (alone
# or as a pair).
UNITS = [
    "\\ud83d", "\\ude00", "\\uD83D", "\\uDE00", "\\ud83d\\ude00", "a", "b c",
    "\\u00e9", "\\u00E9", "\\n", " ", "  ", "\\ud800", "\\udfff", "\\/",
    "\\b", "\\f", "\\r", "\\t", "\\\\", '\\"', "　", "\x85", "\xa0",
    " ", "\U0001f600", "u", "d83d", "{", "}", ",", ":", "\x7f",
    "\\u0000", "\\u0020", "\\u000a", "é",
]  # fmt: skip


def _text(rng, n=40):
    return "".join(rng.choices(ALPHABET, k=rng.randint(0, n)))


def _units(rng, n=14):
    return "".join(rng.choices(UNITS, k=rng.randint(0, n)))


def _split(rng, s):
    """Cuts `s` into pieces at random places (sometimes few, sometimes at
    almost every character)."""
    if len(s) < 2:
        return [s] if s else []
    k = rng.randint(0, max(1, int(len(s) * rng.choice([0.1, 0.3, 0.5, 0.95]))))
    cuts = sorted(rng.sample(range(1, len(s)), k=min(k, len(s) - 1)))
    return [s[i:j] for i, j in zip([0, *cuts], [*cuts, None])]


def _truncate(rng, s):
    return s[: rng.randint(0, len(s))]


HEADS = ['{ "input": "', '{"input" : "', '{"input":  "', '{\n  "input": "',
         ' {"input": "', '{"input":"', '\n{"input":\t"']  # fmt: skip
TAILS = ['" }', '"}\n', '"\n}', '", "k": "v"}', '","k":[1,{"input":"q"}]}', '"}  ']
OTHER = [1, None, ["a"], {"input": "x"}, True, 2.5]

# name -> function(rng) -> argument text of one custom tool call
ARGUMENT_KINDS = {
    # the layout the server's own encoder writes
    "encoded": lambda r: json.dumps({"input": _text(r)}, ensure_ascii=False),
    "encoded_ascii": lambda r: json.dumps({"input": _text(r)}, ensure_ascii=True),
    "encoded_units": lambda r: '{"input": "' + _units(r) + '"}',
    # the same, cut off anywhere (a stream that stops early)
    "cut_off": lambda r: _truncate(
        r, json.dumps({"input": _text(r)}, ensure_ascii=r.random() < 0.5)
    ),
    "cut_off_units": lambda r: '{"input": "' + _units(r),
    # other layouts of the same object
    "compact": lambda r: json.dumps({"input": _text(r)}, separators=(",", ":")),
    "indented": lambda r: json.dumps({"input": _text(r)}, indent=r.choice([1, 2])),
    "other_head": lambda r: r.choice(HEADS) + _units(r) + '"}',
    "other_tail": lambda r: '{"input": "' + _units(r) + r.choice(TAILS),
    # more keys than the one expected
    "key_before": lambda r: json.dumps({"a": _text(r, 5), "input": _text(r)}),
    "key_after": lambda r: json.dumps({"input": _text(r), "z": r.choice(OTHER)}),
    "key_twice": lambda r: '{"input": "%s", "input": "%s"}'
    % (_units(r, 5), _units(r, 5)),
    # a complete object followed by something else
    "trailing_text": lambda r: json.dumps({"input": _text(r)})
    + r.choice([" ", "\n\n", " x", "}", '"', ' {"input": "b"}']),
    # not the expected object at all
    "plain_text": lambda r: _text(r),
    "input_not_a_string": lambda r: json.dumps({"input": r.choice(OTHER)}),
    "other_json": lambda r: json.dumps(r.choice(["input", 7, ["input", "x"], {}])),
}


def _run_both(messages, status="completed"):
    """Runs the same stream through the starting code and the code under
    test. An exception counts as an outcome (compared by type)."""
    out = []
    for module in (BASE, CAND):
        try:
            out.append(H.run_stream(module, messages, status=status))
        except Exception as e:  # noqa: BLE001
            out.append(("raised", type(e).__name__))
    return out


def _assert_same(messages, expected, got, what):
    if expected == got:
        return
    if expected[0] == "raised" or got[0] == "raised":
        pytest.fail(f"{what}: starting code -> {expected[:2]!r}, now -> {got[:2]!r}")
    for i, (a, b) in enumerate(zip(expected[0], got[0])):
        if a != b:
            fed = messages[i] if i < len(messages) else "<close>"
            pytest.fail(
                f"{what}: events differ after message {i} ({fed!r}).\n"
                f"starting code: {a!r}\nnow:           {b!r}"
            )
    assert expected[1] == got[1], f"{what}: collected output items differ"


# --------------------------------------------------------------------------
# Part 1: output
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(ARGUMENT_KINDS))
def test_events_equal_starting_code(kind):
    rng = random.Random(f"equal-{kind}")
    make = ARGUMENT_KINDS[kind]
    raised = 0
    for n in range(250):
        arguments = make(rng)
        chunks = _split(rng, arguments)
        messages = H.custom_call(chunks)
        expected, got = _run_both(messages)
        raised += expected[0] == "raised"
        _assert_same(messages, expected, got, f"{kind} #{n} {arguments!r} {chunks!r}")
    # the comparison is about events, not about both sides failing
    assert raised <= 25, raised


def test_one_character_at_a_time():
    rng = random.Random("one-char")
    for kind in ("encoded", "encoded_ascii", "encoded_units", "other_head"):
        for n in range(40):
            arguments = ARGUMENT_KINDS[kind](rng)
            messages = H.custom_call(list(arguments))
            expected, got = _run_both(messages)
            _assert_same(messages, expected, got, f"{kind} #{n} {arguments!r}")


def _random_stream(rng):
    """A stream with several output items: reasoning, text, custom tool
    calls, a function tool call; tool calls follow each other directly or
    with text in between."""
    messages = []
    index = 0
    for _ in range(rng.randint(2, 5)):
        what = rng.choice(["custom", "custom", "custom", "function", "text", "think"])
        if what == "text":
            messages += [DeltaMessage(content=c) for c in _split(rng, _text(rng) + "x")]
        elif what == "think":
            messages += [DeltaMessage(reasoning=c) for c in _split(rng, "hm " * 3)]
        elif what == "function":
            arguments = json.dumps({"city": _text(rng, 8)})
            messages += H.custom_call(_split(rng, arguments), index, "get_weather")
            index += 1
        else:
            kind = rng.choice(["encoded", "encoded", "encoded_ascii", "encoded_units",
                               "cut_off", "compact", "plain_text", "key_before"])  # fmt: skip
            arguments = ARGUMENT_KINDS[kind](rng)
            name = rng.choice(["emit_command", "write_file"])
            call = H.custom_call(_split(rng, arguments), index, name)
            if rng.random() < 0.3 and len(call) > 1:
                # name and first piece of the arguments in one message
                first = call[1].tool_calls[0].function.arguments
                call = [H.tool_delta(index, name=name, arguments=first)] + call[2:]
            messages += call
            index += 1
    return messages


def test_streams_with_several_items_equal_starting_code():
    rng = random.Random("several-items")
    customs = 0
    for n in range(300):
        messages = _random_stream(rng)
        status = rng.choice(["completed", "completed", "incomplete"])
        expected, got = _run_both(messages, status)
        _assert_same(messages, expected, got, f"stream #{n}")
        if expected[0] != "raised":
            customs += len(H.streamed_inputs(expected[0]))
    assert customs > 300  # the generator did produce custom tool calls


def test_two_long_custom_calls_in_a_row_equal_starting_code():
    first = json.dumps({"input": 'echo "a > b"\n' * 30})
    second = json.dumps({"input": "café \U0001f600\t" * 40}, ensure_ascii=True)
    messages = H.custom_call(H.chunked(first, 5), 0, "emit_command")
    messages += H.custom_call(H.chunked(second, 3), 1, "write_file")
    expected, got = _run_both(messages)
    _assert_same(messages, expected, got, "two calls")
    (a_streamed, a_final), (b_streamed, b_final) = H.streamed_inputs(got[0])
    assert a_streamed == a_final == 'echo "a > b"\n' * 30
    assert b_streamed == b_final == "café \U0001f600\t" * 40


@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_streamed_input_is_the_payload(ensure_ascii):
    """Without looking at the starting code: for a complete call, the input
    deltas add up to the payload, the done event carries the payload, and the
    deltas arrive while the call is streamed, not at its end."""
    rng = random.Random(f"payload-{ensure_ascii}")
    alphabet = ["a", "b", " ", '"', "\\", "/", "\n", "\t", "\x01", "é",
                "　", "\U0001f600", "{", "}"]  # fmt: skip
    for _ in range(150):
        payload = "".join(rng.choices(alphabet, k=rng.randint(0, 60)))
        arguments = json.dumps({"input": payload}, ensure_ascii=ensure_ascii)
        steps, items = H.run_stream(CAND, H.custom_call(_split(rng, arguments)))
        ((streamed, final),) = H.streamed_inputs(steps)
        assert streamed == final == payload
        assert items[-1]["type"] == "custom_tool_call"
        assert items[-1]["input"] == payload

    payload = "abcdefgh" * 50
    arguments = json.dumps({"input": payload})
    steps, _ = H.run_stream(CAND, H.custom_call(H.chunked(arguments, 4)))
    so_far = ""
    seen = []
    for events in steps[:-1]:
        for e in events:
            if e["type"] == "response.custom_tool_call_input.delta":
                so_far += e["delta"]
        seen.append(len(so_far))
    assert payload.startswith(so_far)
    # after half of the pieces, about half of the payload has been sent
    assert abs(seen[len(seen) // 2] - len(payload) // 2) <= 16
    assert seen[-1] == len(payload)


def test_function_tool_arguments_pass_through_unchanged():
    arguments = '{"city": "S\\u00e3o Paulo", "input": "x"}'
    chunks = H.chunked(arguments, 3)
    steps, items = H.run_stream(CAND, H.custom_call(chunks, 0, "get_weather"))
    deltas = [e["delta"] for events in steps for e in events
              if e["type"] == "response.function_call_arguments.delta"]  # fmt: skip
    assert deltas == chunks
    assert items[-1]["arguments"] == arguments


# --------------------------------------------------------------------------
# Part 2: counted work
# --------------------------------------------------------------------------

LINE = 'echo "a > b" | tee logs/café \U0001f600\n'  # 31 characters


def _arguments(lines, ensure_ascii=False):
    return json.dumps({"input": LINE * lines}, ensure_ascii=ensure_ascii)


_warm = set()


def _work(module, lines, size, ensure_ascii=False, calls=1):
    """(function calls, bytecode instructions) per streamed piece, for
    `calls` custom tool calls in a row, each with `lines` lines of input cut
    into pieces of `size` characters."""
    if module not in _warm:  # first use imports and caches things
        H.run_stream(module, H.custom_call(H.chunked(_arguments(3), 2)))
        _warm.add(module)
    messages = []
    for index in range(calls):
        chunks = H.chunked(_arguments(lines, ensure_ascii), size)
        messages += H.custom_call(chunks, index)
    counter = H.WorkCounter()
    steps, _ = H.run_stream(module, messages, counter=counter)
    for streamed, final in H.streamed_inputs(steps):
        assert streamed == final == LINE * lines
    pieces = len(messages) - calls
    return counter.calls / pieces, counter.instructions / pieces


def _assert_flat(small, large, what):
    """Work per piece on the larger input is at most 1.25 x that on the
    smaller one, plus a small fixed allowance."""
    assert large[0] <= 1.25 * small[0] + 2, f"function calls per piece, {what}"
    assert large[1] <= 1.25 * small[1] + 50, f"instructions per piece, {what}"


def test_work_counter_sees_the_cost_of_the_starting_code():
    small = _work(BASE, 10, 4)
    large = _work(BASE, 80, 4)
    assert large[0] > 1.5 * small[0]
    assert large[1] > 4 * small[1]


@pytest.mark.parametrize(
    "size,ensure_ascii",
    [(4, False), (4, True), (1, False), (7, True), (37, False), (64, True)],
)
def test_work_per_piece_does_not_grow_with_the_input(size, ensure_ascii):
    # Checked in steps, so that code that does not meet the requirement
    # fails on the small sizes and the big one is never run.
    sizes = (20, 80, 320, 1280)
    first = previous = _work(CAND, sizes[0], size, ensure_ascii)
    for lines in sizes[1:]:
        current = _work(CAND, lines, size, ensure_ascii)
        _assert_flat(previous, current, f"{lines} lines vs fewer")
        _assert_flat(first, current, f"{lines} lines vs {sizes[0]}")
        previous = current


def test_work_per_piece_in_later_calls_is_like_in_the_first():
    one = _work(CAND, 80, 4)
    three = _work(CAND, 80, 4, calls=3)
    _assert_flat(one, three, "three calls in a row vs one")


@pytest.mark.parametrize("size", [4, 37])
def test_long_input_costs_a_fraction_of_the_starting_code(size):
    base = _work(BASE, 120, size)
    now = _work(CAND, 120, size)
    assert now[0] <= base[0] / 3, (now, base)
    assert now[1] <= base[1] / 8, (now, base)


@pytest.mark.parametrize("size", [1, 4, 16])
def test_short_input_is_not_dearer_than_in_the_starting_code(size):
    for lines in (0, 1):
        base = _work(BASE, lines, size)
        now = _work(CAND, lines, size)
        assert now[0] <= 1.5 * base[0] + 5, (lines, now, base)
        assert now[1] <= 1.5 * base[1] + 100, (lines, now, base)
