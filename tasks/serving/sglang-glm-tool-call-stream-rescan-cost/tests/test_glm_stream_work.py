"""Work measurement for long tool-call arguments.

A tool call whose argument is N characters long arrives in pieces of a fixed
size. While the pieces are fed to the parser we add up how many characters are
handed to the regular-expression engine (see regex_accounting.py). The number
is an exact count, not a time.

Required, for every format, scenario and piece size:

* the reassembled tool calls are correct (so the count cannot be lowered by
  not parsing);
* growth:  count(4N) <= 6 * count(N)       (proportional growth gives 4,
                                            the starting code gives about 16);
* budget:  count(4N) <= 64 * pieces + 8 * len(stream).
"""

import json

import pytest

import glm_cases as G
import regex_accounting

TOOLS = G.make_tools()

N_SMALL = 3000
N_LARGE = 4 * N_SMALL
PIECE_SIZES = (1, 4, 16)
GROWTH_LIMIT = 6
BUDGET_PER_PIECE = 64
BUDGET_PER_CHAR = 8

CASES = [
    (fmt, scenario, size)
    for fmt in G.FORMATS
    for scenario in G.LONG_SCENARIOS
    for size in PIECE_SIZES
]


def _measure(fmt, scenario, n, size):
    text, expected = G.long_document(fmt, scenario, n)
    chunks = G.fixed_chunks(text, size)
    detector = G.detector_class(fmt)()
    calls = []
    with regex_accounting.Window() as window:
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, TOOLS)
            for item in result.calls:
                while len(calls) <= item.tool_index:
                    calls.append({"name": None, "parameters": ""})
                if item.name:
                    calls[item.tool_index]["name"] = item.name
                calls[item.tool_index]["parameters"] += item.parameters or ""
    got = [
        {"name": c["name"], "arguments": json.loads(c["parameters"])} for c in calls
    ]
    assert got == expected, f"{fmt}/{scenario}: wrong tool calls for N={n}, piece={size}"
    return window.chars, len(chunks), len(text)


@pytest.mark.parametrize(
    "fmt,scenario,size", CASES, ids=[f"{f}-{s}-piece{p}" for f, s, p in CASES]
)
def test_regex_input_grows_in_proportion_to_argument_length(fmt, scenario, size):
    small, _, _ = _measure(fmt, scenario, N_SMALL, size)
    large, pieces, length = _measure(fmt, scenario, N_LARGE, size)
    print(
        f"\n[work] {fmt}/{scenario} piece={size}: count(N={N_SMALL})={small} "
        f"count(N={N_LARGE})={large} pieces={pieces} stream_len={length}"
    )
    budget = BUDGET_PER_PIECE * pieces + BUDGET_PER_CHAR * length
    assert large <= budget, (
        f"{large} characters were handed to regular-expression calls while "
        f"streaming a {length}-character tool call in {pieces} pieces; "
        f"the budget is {budget}"
    )
    assert large <= GROWTH_LIMIT * max(small, 1) or large <= budget // 8, (
        f"regular-expression input grew {large / max(small, 1):.1f}x when the "
        f"argument grew 4x ({small} -> {large}); it must grow in proportion"
    )


def test_accounting_counts_what_it_says():
    """The counter itself: exact, and silent outside a window."""
    import re

    with regex_accounting.Window() as w:
        re.search("b", "aaab")
        re.sub("a", "", "aaaa")
    assert (w.chars, w.calls) == (8, 2)
    re.search("b", "aaab")
    assert (w.chars, w.calls) == (8, 2)


def test_detectors_use_counted_patterns_or_none():
    """Any compiled pattern reachable from the two parser modules or from a
    parser object must be one the counter sees (guards the measurement, not
    the solution: it holds for the starting code too)."""
    import re
    import sys

    seen = []
    for fmt in ("glm4_newline", "glm47"):
        cls = G.detector_class(fmt)
        holders = [vars(sys.modules[cls.__module__]), vars(cls()), *map(vars, cls.__mro__)]
        for holder in holders:
            for key, value in list(holder.items()):
                items = value if isinstance(value, (list, tuple)) else [value]
                if isinstance(value, dict):
                    items = list(value.values())
                for item in items:
                    if isinstance(item, re.Pattern):
                        seen.append(f"{cls.__name__}: {key}")
    assert not seen, f"patterns that bypass the counter: {seen}"
