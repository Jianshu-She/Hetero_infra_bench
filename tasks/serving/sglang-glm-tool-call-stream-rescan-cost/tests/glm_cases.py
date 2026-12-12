"""Inputs shared by the hidden tests and by the script that recorded the
expected outputs (gen_expected.py). No test logic here."""

import hashlib
import json
import random

FORMATS = ("glm4_newline", "glm4_escaped", "glm47")


def detector_class(fmt):
    if fmt.startswith("glm4_"):
        from sglang.srt.function_call.glm4_moe_detector import Glm4MoeDetector

        return Glm4MoeDetector
    from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector

    return Glm47MoeDetector


def make_tools():
    from sglang.srt.entrypoints.openai.protocol import Function, Tool

    def tool(name, properties, **extra):
        params = {"type": "object", "properties": properties}
        params.update(extra)
        return Tool(
            type="function",
            function=Function(name=name, description=name, parameters=params),
        )

    return [
        tool(
            "get_weather",
            {"city": {"type": "string"}, "date": {"type": "string"}},
            required=["city"],
        ),
        tool(
            "search",
            {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "score": {"type": "number"},
                "filters": {"type": "object"},
                "tags": {"type": "array"},
                "exact": {"type": "boolean"},
            },
        ),
        tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}}),
        tool("ping", {}),
        # the type of "value" depends on the sibling "kind"
        Tool(
            type="function",
            function=Function(
                name="set_option",
                description="set_option",
                parameters={
                    "type": "object",
                    "anyOf": [
                        {
                            "properties": {
                                "kind": {"const": "text"},
                                "value": {"type": "string"},
                            }
                        },
                        {
                            "properties": {
                                "kind": {"const": "count"},
                                "value": {"type": "integer"},
                            }
                        },
                    ],
                },
            ),
        ),
    ]


def render_call(fmt, name, args):
    """One tool call in the model's output format. args: list of (key, raw value)."""
    if fmt == "glm47":
        body = "".join(
            f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args
        )
        return f"<tool_call>{name}{body}</tool_call>"
    sep = "\n" if fmt == "glm4_newline" else "\\n"
    body = "".join(
        f"<arg_key>{k}</arg_key>{sep}<arg_value>{v}</arg_value>{sep}" for k, v in args
    )
    return f"<tool_call>{name}{sep}{body}</tool_call>"


def documents(fmt):
    """Named model outputs covering the shapes a stream can take."""
    c = lambda name, *args: render_call(fmt, name, list(args))  # noqa: E731
    weather = c("get_weather", ("city", "Beijing"), ("date", "2024-06-27"))
    weather2 = c("get_weather", ("city", "Shanghai"), ("date", "2024-06-28"))
    docs = {
        "plain_text": "The weather is fine today, no tool is needed.",
        "text_with_angle_brackets": "if a < b and b > c then <tool is not a call",
        "one_call": weather,
        "one_call_one_arg": c("get_weather", ("city", "Paris")),
        "text_then_call": "Let me check that for you." + weather,
        "text_with_bracket_then_call": "a < b, so: " + weather,
        "two_calls": weather + weather2,
        "two_calls_newline_between": weather + "\n" + weather2,
        "three_calls": weather + weather2 + c("ping"),
        "no_arg_call": c("ping"),
        "no_arg_then_call": c("ping") + weather,
        "call_then_text": weather + " Done.",
        "unknown_function": c("no_such_tool", ("x", "1")),
        "typed_values": c(
            "search",
            ("query", "llm serving"),
            ("limit", "25"),
            ("score", "0.75"),
            ("filters", '{"lang": "en", "tags": ["a", "b"], "nested": {"k": 1}}'),
            ("tags", '["x", "y", "z"]'),
            ("exact", "true"),
        ),
        "object_value_ending_in_brace": c("search", ("filters", '{"a": {"b": {}}}')),
        "empty_string_value": c("get_weather", ("city", ""), ("date", "x")),
        "unicode_values": c("get_weather", ("city", "北京市"), ("date", "二〇二四")),
        "value_with_quotes_and_backslashes": c(
            "write_file", ("path", "C:\\tmp\\a.txt"), ("content", 'say "hi"\tnow')
        ),
        "value_with_newlines": c(
            "write_file", ("path", "a.py"), ("content", "line 1\nline 2\n\nline 4\n")
        ),
        "value_with_markup": c(
            "write_file",
            ("path", "a.html"),
            ("content", "<p>1 < 2</p><arg>x</arg><br/></tool><//tool_call >"),
        ),
        "value_with_near_end_markers": c(
            "write_file",
            ("path", "notes"),
            ("content", "</tool_cal l> </tool_call </arg_valu e> <tool_cal"),
        ),
        "value_with_trailing_spaces": c(
            "write_file", ("path", " p "), ("content", "  padded  ")
        ),
        "long_value": c(
            "write_file",
            ("path", "long.txt"),
            ("content", "".join(f"word{i} " for i in range(120))),
        ),
        "long_value_then_call": c(
            "write_file", ("path", "l"), ("content", "abc<def " * 60)
        )
        + weather,
        "context_dependent_text": c("set_option", ("kind", "text"), ("value", "12")),
        "context_dependent_count": c("set_option", ("kind", "count"), ("value", "12")),
        "context_dependent_then_call": c(
            "set_option", ("value", "7"), ("kind", "count")
        )
        + weather,
        "unfinished_call": weather[: len(weather) - 20],
        "unfinished_name": "<tool_call>get_wea",
        "call_split_text_between": weather + "and then" + weather2,
    }
    return docs


def chunkings(text, seed):
    """Named ways of cutting `text` into the pieces a stream delivers."""
    out = {"whole": [text]}
    for size in (1, 2, 3, 5, 8, 13, 29):
        out[f"size_{size}"] = [text[i : i + size] for i in range(0, len(text), size)]
    rng = random.Random(seed)
    for k in range(6):
        pieces, i = [], 0
        hi = (3, 6, 12, 20, 40, 9)[k]
        while i < len(text):
            n = rng.randint(1, hi)
            pieces.append(text[i : i + n])
            i += n
        out[f"random_{k}"] = pieces
    return out


def stable_seed(*parts):
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


def run_stream(fmt, chunks, tools):
    """Feed the pieces to a new detector. Returns (per-piece results, final state).

    A per-piece result is [normal_text, [[tool_index, name, parameters], ...]].
    """
    detector = detector_class(fmt)()
    results = []
    for chunk in chunks:
        r = detector.parse_streaming_increment(chunk, tools)
        results.append(
            [r.normal_text, [[c.tool_index, c.name, c.parameters] for c in r.calls]]
        )
    state = {
        "current_tool_id": detector.current_tool_id,
        "prev_tool_call_arr": detector.prev_tool_call_arr,
        "streamed_args_for_tool": detector.streamed_args_for_tool,
    }
    return results, json.loads(json.dumps(state))


def compact(results):
    """Keep only the pieces that produced something: {piece index: result}."""
    return {str(i): r for i, r in enumerate(results) if r[0] or r[1]}


def digest(results, state):
    blob = json.dumps([results, state], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---- long-argument streams used by the work measurement ----

LONG_SCENARIOS = (
    "long_string_only",
    "long_string_second_arg",
    "long_string_in_second_call",
    "long_object",
    "text_then_long_string",
)


def long_value(n, salt):
    """Deterministic text of exactly n characters, with characters that need
    JSON escaping and fragments that look like the start of a marker."""
    rng = random.Random(salt)
    words = [
        "alpha",
        "beta ",
        "x<y ",
        "</tool",
        '"q" ',
        "line\n",
        "</arg_val",
        "tab\t",
        "<tool_cal",
        "数据 ",
        "\\path ",
    ]
    out, size = [], 0
    while size < n:
        w = rng.choice(words)
        out.append(w)
        size += len(w)
    return "".join(out)[:n]


def long_document(fmt, scenario, n):
    """Returns (text, expected list of {"name", "arguments"})."""
    c = lambda name, *args: render_call(fmt, name, list(args))  # noqa: E731
    value = long_value(n, f"{scenario}|{n}")
    if scenario == "long_string_only":
        return (
            c("write_file", ("content", value)),
            [{"name": "write_file", "arguments": {"content": value}}],
        )
    if scenario == "long_string_second_arg":
        return (
            c("write_file", ("path", "out.txt"), ("content", value)),
            [{"name": "write_file", "arguments": {"path": "out.txt", "content": value}}],
        )
    if scenario == "long_string_in_second_call":
        return (
            c("get_weather", ("city", "Beijing"))
            + c("write_file", ("path", "b"), ("content", value)),
            [
                {"name": "get_weather", "arguments": {"city": "Beijing"}},
                {"name": "write_file", "arguments": {"path": "b", "content": value}},
            ],
        )
    if scenario == "long_object":
        obj = {"items": [f"item-{i}" for i in range(max(1, n // 12))], "ok": True}
        raw = json.dumps(obj)
        return (
            c("search", ("query", "q"), ("filters", raw)),
            [{"name": "search", "arguments": {"query": "q", "filters": obj}}],
        )
    if scenario == "text_then_long_string":
        return (
            "Writing the file now."
            + c("write_file", ("path", "c"), ("content", value)),
            [{"name": "write_file", "arguments": {"path": "c", "content": value}}],
        )
    raise ValueError(scenario)


def fixed_chunks(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]
