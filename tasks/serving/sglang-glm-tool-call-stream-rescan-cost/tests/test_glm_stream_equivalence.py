"""The streaming parsers must return exactly what the starting code returns.

expected_streams.json was recorded from the unchanged starting code (see
gen_expected.py). Every test here passes on the starting code; the tests
guard against a faster parser that changes what a client receives.
"""

import json
import os

import pytest

import glm_cases as G

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "expected_streams.json"), encoding="utf-8") as f:
    EXPECTED = json.load(f)

TOOLS = G.make_tools()

DOC_CASES = [(fmt, name) for fmt in G.FORMATS for name in G.documents(fmt)]


@pytest.mark.parametrize("fmt,name", DOC_CASES, ids=[f"{f}-{n}" for f, n in DOC_CASES])
def test_every_piece_matches_recorded_output(fmt, name):
    text = G.documents(fmt)[name]
    cuts = G.chunkings(text, G.stable_seed(fmt, name))
    assert len(cuts) == 14
    for cname, chunks in cuts.items():
        want = EXPECTED["streams"][f"{fmt}/{name}/{cname}"]
        results, state = G.run_stream(fmt, chunks, TOOLS)
        got = G.compact(results)
        if got != want["results"]:
            keys = sorted(set(got) | set(want["results"]), key=int)
            first = next(k for k in keys if got.get(k) != want["results"].get(k))
            pytest.fail(
                f"{fmt}/{name}, cut '{cname}': piece {first} "
                f"({chunks[int(first)]!r}) returned {got.get(first)!r}, "
                f"the starting code returns {want['results'].get(first)!r}"
            )
        assert state == want["state"], (
            f"{fmt}/{name}, cut '{cname}': detector state after the stream differs"
        )


LONG_CASES = sorted(EXPECTED["long_digests"])


@pytest.mark.parametrize("key", LONG_CASES)
def test_long_argument_stream_matches_recorded_output(key):
    fmt, scenario, length, size = key.split("/")
    text, _ = G.long_document(fmt, scenario, int(length))
    results, state = G.run_stream(fmt, G.fixed_chunks(text, int(size)), TOOLS)
    assert G.digest(results, state) == EXPECTED["long_digests"][key], (
        f"{key}: the sequence of per-piece results differs from the starting code"
    )


def test_expected_record_is_complete():
    assert len(EXPECTED["streams"]) == len(DOC_CASES) * 14
    assert len(EXPECTED["long_digests"]) == len(G.FORMATS) * len(G.LONG_SCENARIOS) * 4
