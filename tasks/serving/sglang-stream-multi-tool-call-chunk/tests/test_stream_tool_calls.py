"""Hidden check: streamed tool calls must not depend on how the model output
is cut into pieces.

Everything here drives the two public streaming paths (Chat Completions and
Responses) with a fake engine and looks only at what is sent to the client.
"""
import json
import logging

import pytest

from stream_harness import run_chat, run_responses  # must be imported first
from tool_call_samples import EXPECTED_CALLS, SAMPLES, TOOLS

logging.disable(logging.CRITICAL)

CHAT_TOOLS = [t.model_dump() for t in TOOLS]
RESPONSES_TOOLS = [
    {
        "type": "function",
        "name": t.function.name,
        "description": t.function.description,
        "parameters": t.function.parameters,
    }
    for t in TOOLS
]
MODES = ("one_call_per_chunk", "both_calls_in_one_chunk", "one_token_per_chunk")
PATHS = ("chat", "responses")

# Defects of single parsers that exist in the starting code and are outside
# this task (a correct solution is not required to repair or to keep them).
NOT_CHECKED = {
    ("hermes", "both_calls_in_one_chunk"),  # closing tag leaks into content
    ("interns1", "one_token_per_chunk"),  # split start marker of call 2 is dropped
    ("mistral", "one_call_per_chunk"),  # calls after the first go to content
    ("mistral", "both_calls_in_one_chunk"),
    ("mistral", "one_token_per_chunk"),
    ("step3", "one_call_per_chunk"),  # section end discards buffered calls
    ("step3", "both_calls_in_one_chunk"),
}


# ---------------------------------------------------------------- helpers


def run(path, parser, deltas, tool_choice="auto"):
    """Runs one stream. Returns (events, marks).

    events: ("text", str) | ("call", key, name) | ("args", key, str) |
            ("finish", reason), in the order sent. `key` identifies one call.
    marks[i]: number of events sent before the server asked the engine for
            piece i (the last entry is the end of the engine stream).
    """
    if path == "chat":
        frames, frame_marks = run_chat(parser, deltas, CHAT_TOOLS, tool_choice)
    else:
        frames, frame_marks = run_responses(
            parser, deltas, RESPONSES_TOOLS, tool_choice
        )
    events, upto = [], []
    for frame in frames:
        if path == "chat":
            for choice in frame.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    events.append(("text", delta["content"]))
                for call in delta.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    if fn.get("name"):
                        events.append(("call", call["index"], fn["name"]))
                    if fn.get("arguments"):
                        events.append(("args", call["index"], fn["arguments"]))
                if choice.get("finish_reason"):
                    events.append(("finish", choice["finish_reason"]))
        else:
            kind = frame["type"]
            if kind == "response.output_text.delta":
                events.append(("text", frame["delta"]))
            elif (
                kind == "response.output_item.added"
                and frame["item"]["type"] == "function_call"
            ):
                events.append(("call", frame["output_index"], frame["item"]["name"]))
            elif kind == "response.function_call_arguments.delta":
                if frame["delta"]:
                    events.append(("args", frame["output_index"], frame["delta"]))
            elif kind in (
                "response.completed",
                "response.incomplete",
                "response.failed",
            ):
                events.append(("finish", kind))
                events.append(("final", frame["response"]["output"]))
        upto.append(len(events))
    marks = [upto[m - 1] if m else 0 for m in frame_marks]
    return events, marks


def calls_of(events):
    """[(names announced, arguments text)] per call, in order of first sight."""
    order, names, args = [], {}, {}
    for ev in events:
        if ev[0] in ("call", "args"):
            if ev[1] not in order:
                order.append(ev[1])
                names[ev[1]], args[ev[1]] = [], ""
            if ev[0] == "call":
                names[ev[1]].append(ev[2])
            else:
                args[ev[1]] += ev[2]
    return [(names[k], args[k]) for k in order]


def text_of(events):
    return "".join(ev[1] for ev in events if ev[0] == "text")


def outline(events):
    """The stream reduced to runs: ("text", joined text) and ("call", name, args)."""
    out, keys = [], []
    for ev in events:
        if ev[0] == "text":
            if out and out[-1][0] == "text":
                out[-1] = ("text", out[-1][1] + ev[1])
            else:
                out.append(ev)
        elif ev[0] == "call":
            out.append(("call", ev[2], ""))
            keys.append(ev[1])
        elif ev[0] == "args":
            assert out and out[-1][0] == "call" and keys[-1] == ev[1], (
                "arguments sent for a call that is not the one last opened: "
                f"{events}"
            )
            out[-1] = ("call", out[-1][1], out[-1][2] + ev[2])
    # Leading and trailing blanks of a text run are not compared: the Responses
    # path trims them at the start of a message item.
    return [
        (e[0], e[1], json.loads(e[2] or "{}")) if e[0] == "call" else (e[0], e[1].strip())
        for e in out
    ]


def loaded(calls):
    out = []
    for names, args in calls:
        try:
            out.append((names, json.loads(args or "{}")))
        except json.JSONDecodeError:
            out.append((names, "NOT JSON: " + args))
    return out


EXPECTED = [([name], args) for name, args in EXPECTED_CALLS]


def assert_both_calls(path, events):
    assert text_of(events).strip() == "", "tool-call text leaked into content"
    assert loaded(calls_of(events)) == EXPECTED
    if path == "chat":
        assert [e[1] for e in events if e[0] == "finish"] == ["tool_calls"]
    else:
        assert [e[1] for e in events if e[0] == "finish"] == ["response.completed"]
        final = [e[1] for e in events if e[0] == "final"][-1]
        assert [
            (i["name"], json.loads(i["arguments"] or "{}"))
            for i in final
            if i["type"] == "function_call"
        ] == [(name, args) for name, args in EXPECTED_CALLS]


# ------------------------------------------- 1. every parser, three chunkings

MATRIX = [
    (path, parser, mode)
    for path in PATHS
    for parser in SAMPLES
    for mode in MODES
    if (parser, mode) not in NOT_CHECKED
]


@pytest.mark.parametrize("path,parser,mode", MATRIX, ids=lambda v: str(v))
def test_two_calls_arrive_however_the_output_is_cut(path, parser, mode):
    """Both calls reach the client: each name once, complete arguments, no
    tool-call markup in the content."""
    events, _ = run(path, parser, getattr(SAMPLES[parser], mode)())
    assert_both_calls(path, events)


# --------------------- 2. what is complete in a piece is sent with that piece

PROMPT = [
    (path, parser)
    for path in PATHS
    for parser in SAMPLES
    if (parser, "both_calls_in_one_chunk") not in NOT_CHECKED
]


@pytest.mark.parametrize("path,parser", PROMPT, ids=lambda v: str(v))
def test_whole_calls_are_sent_before_the_next_piece_is_read(path, parser):
    """One piece holds both calls; the engine then sends a last, empty piece.
    Both names and all arguments must be out before the server asks for it."""
    events, marks = run(path, parser, [SAMPLES[parser].text(), ""])
    assert_both_calls(path, events)
    early = events[: marks[1]]
    assert loaded(calls_of(early)) == EXPECTED, (
        "calls that were complete in the first piece were held back until a "
        "later piece or the end of the stream"
    )


# ------------------- 3. "tool_choice": "required" without a native call format

ARRAY = json.dumps([{"name": n, "parameters": a} for n, a in EXPECTED_CALLS])
# Chat: parsers whose own format is not used for tool_choice="required"; the
# model is then constrained to a JSON array of calls. Responses: the same
# array, used when no parser is configured.
REQUIRED = [
    ("chat", "glm"),
    ("chat", "pythonic"),
    ("chat", "gemma4"),
    ("chat", "minimax-m2"),
    ("responses", None),
]
ARRAY_CUTS = {
    "whole": [ARRAY, ""],
    "middle": [ARRAY[:5], ARRAY[5:], ""],
    "two_halves": [ARRAY[:70], ARRAY[70:], ""],
    "per_character": list(ARRAY) + [""],
    "only_piece": [ARRAY],
}


@pytest.mark.parametrize("path,parser", REQUIRED, ids=lambda v: str(v))
@pytest.mark.parametrize("cut", list(ARRAY_CUTS))
def test_required_json_array_calls(path, parser, cut):
    deltas = ARRAY_CUTS[cut]
    events, marks = run(path, parser, deltas, tool_choice="required")
    assert_both_calls(path, events)
    if len(deltas) > 1:
        # everything is complete once the last non-empty piece was handled
        assert loaded(calls_of(events[: marks[-2]])) == EXPECTED, (
            "calls complete in a piece were held back until the end of the stream"
        )


# -------------------------------- 4. order of text and calls inside one piece


def _glm47(city):
    return (
        "<tool_call>get_weather<arg_key>city</arg_key>"
        f"<arg_value>{city}</arg_value></tool_call>"
    )


INTERLEAVED = "Sure." + _glm47("Paris") + " Mid " + _glm47("Rome") + " End"
INTERLEAVED_OUTLINE = [
    ("text", "Sure."),
    ("call", "get_weather", {"city": "Paris"}),
    ("text", "Mid"),
    ("call", "get_weather", {"city": "Rome"}),
]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("parser", ["glm47", "flint"])
@pytest.mark.parametrize(
    "deltas,tail",
    [
        ([INTERLEAVED], "End"),
        ([INTERLEAVED, " more"], "End more"),
        (["Sure." + _glm47("Paris") + " Mid ", _glm47("Rome") + " End"], "End"),
        (["Sure." + _glm47("Paris"), " Mid " + _glm47("Rome") + " End", ""], "End"),
        (list(INTERLEAVED), "End"),
    ],
    ids=[
        "one_piece",
        "then_more_text",
        "cut_before_call_2",
        "cut_after_call_1",
        "per_character",
    ],
)
def test_text_and_calls_keep_generation_order(path, parser, deltas, tail):
    """Text before, between and after two calls is sent in the place where the
    model wrote it, and none of it is lost."""
    events, _ = run(path, parser, deltas)
    assert outline(events) == INTERLEAVED_OUTLINE + [("text", tail)]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("parser", ["glm47", "flint"])
def test_single_call_then_text_in_one_piece(path, parser):
    events, _ = run(path, parser, ["Hi." + _glm47("Oslo") + " Bye.", ""])
    assert outline(events) == [
        ("text", "Hi."),
        ("call", "get_weather", {"city": "Oslo"}),
        ("text", "Bye."),
    ]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("parser", ["glm", "ling3"])
def test_text_after_the_last_call_is_not_lost(path, parser):
    sample = SAMPLES[parser]
    piece = sample.calls[0] + sample.separator + sample.calls[1] + " End"
    events, _ = run(path, parser, [piece, " more"])
    assert loaded(calls_of(events)) == EXPECTED
    assert text_of(events).strip() == "End more"
    kinds = [e[0] for e in events if e[0] in ("text", "call", "args")]
    last_call = max(i for i, k in enumerate(kinds) if k != "text")
    assert "text" not in kinds[:last_call], "the trailing text was sent before a call"


# ------------------------------------ 5. things that work today and must stay

NO_FRAME = [p for p, s in SAMPLES.items() if not s.prefix and not s.suffix]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("parser", list(SAMPLES))
def test_plain_text_is_sent_once_and_unchanged(path, parser):
    pieces = ["Hello there, ", "no tools needed.", " Bye.", ""]
    events, _ = run(path, parser, pieces)
    assert calls_of(events) == []
    assert text_of(events) == "".join(pieces)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("parser", NO_FRAME)
@pytest.mark.parametrize("shape", ["cut_off_call", "junk_inside_call"])
def test_malformed_call_is_not_sent_twice(path, parser, shape):
    """A call that is cut off, or has stray text inside it, must not make the
    server send the same text or the same call name more than once."""
    call = SAMPLES[parser].calls[0]
    if shape == "cut_off_call":
        pieces = ["X9Z " + call[: len(call) * 2 // 3], ""]
    else:
        half = len(call) // 2
        pieces = [call[:half] + " Q7Q " + call[half:], ""]
    events, _ = run(path, parser, pieces)
    text = text_of(events)
    assert text.count("X9Z") <= 1 and text.count("Q7Q") <= 1, text
    for names, _args in calls_of(events):
        assert len(names) == 1, names
    assert len(calls_of(events)) <= 1
    assert len(events) < 200, "the server keeps sending for one piece"
