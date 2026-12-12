# SPDX-License-Identifier: Apache-2.0
"""Helpers of the hidden check.

- `candidate()` / `baseline()` give the module that holds the simple
  Responses streaming processor: the one of the repository under test, and an
  unchanged copy of the starting code (files `baseline_streaming_events.py`
  and `baseline_utils.py` next to this file, loaded under other module names).
- `run_stream()` drives a processor the way the server's streaming loop does
  (`vllm/entrypoints/openai/responses/serving.py`) and returns the events.
- `WorkCounter` counts Python function calls and bytecode instructions.
"""

import importlib.util
import os
import sys
import types

from openai.types.responses import CustomTool, FunctionTool

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)

HERE = os.path.dirname(os.path.abspath(__file__))
_UTILS_IMPORT = "from vllm.entrypoints.openai.responses.utils import"
_cache: dict[str, types.ModuleType] = {}


def candidate():
    import vllm.entrypoints.openai.responses.streaming_events as m

    return m


def baseline():
    """The starting code's streaming_events module, using the starting code's
    utils module. Everything else is imported from the repository under test."""
    if "se" in _cache:
        return _cache["se"]
    spec = importlib.util.spec_from_file_location(
        "baseline_responses_utils", os.path.join(HERE, "baseline_utils.py")
    )
    utils = importlib.util.module_from_spec(spec)
    sys.modules["baseline_responses_utils"] = utils
    spec.loader.exec_module(utils)

    path = os.path.join(HERE, "baseline_streaming_events.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    assert source.count(_UTILS_IMPORT) == 1
    source = source.replace(_UTILS_IMPORT, "from baseline_responses_utils import")
    module = types.ModuleType("baseline_responses_streaming_events")
    module.__file__ = path
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    _cache["se"] = module
    return module


TOOLS = [
    CustomTool(type="custom", name="emit_command"),
    CustomTool(type="custom", name="write_file"),
    FunctionTool(
        type="function",
        name="get_weather",
        parameters={"type": "object", "properties": {}},
        strict=False,
    ),
]


def tool_delta(index, name=None, arguments=None):
    return DeltaMessage(
        tool_calls=[
            DeltaToolCall(
                index=index,
                function=DeltaFunctionCall(name=name, arguments=arguments),
            )
        ]
    )


def custom_call(chunks, index=0, name="emit_command"):
    """Delta messages of one tool call: the name first, then the argument
    text piece by piece."""
    return [tool_delta(index, name=name)] + [
        tool_delta(index, arguments=c) for c in chunks
    ]


def feed(module, processor, message):
    """One iteration of the server's streaming loop for one delta message."""
    events = []
    for part in module.split_delta(message):
        target, tool_call = processor.resolve_target_state(part)
        if target.name == "NONE":
            continue
        if processor.needs_transition(target, tool_call):
            events += processor.close_current()
            events += processor.open(target, tool_call)
        events += processor.emit_delta(part, None, None)
    return events


def _normalise(value, ids):
    """Events as plain data, with the random item / call ids replaced by
    their order of first appearance."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in ("id", "item_id", "call_id") and isinstance(v, str):
                prefix = v.split("_", 1)[0] if "_" in v else ""
                out[k] = f"{prefix}#{ids.setdefault(v, len(ids))}"
            else:
                out[k] = _normalise(v, ids)
        return out
    if isinstance(value, list):
        return [_normalise(v, ids) for v in value]
    return value


def run_stream(module, messages, tools=TOOLS, status="completed", counter=None):
    """Feeds the messages, then closes the stream. Returns one list of
    normalised events per message plus one for the close, and the normalised
    output items the processor collected. If `counter` is given, only the
    processor's work is counted (not the normalisation)."""
    processor = module.SimpleStreamingEventProcessor(tools=tools)
    ids: dict[str, int] = {}
    steps = []
    for message in messages:
        if counter is not None:
            with counter:
                events = feed(module, processor, message)
        else:
            events = feed(module, processor, message)
        steps.append([_normalise(e.model_dump(), ids) for e in events])
    events = processor.close_current(status)
    steps.append([_normalise(e.model_dump(), ids) for e in events])
    items = [_normalise(i.model_dump(), ids) for i in processor.output_items]
    return steps, items


def streamed_inputs(steps):
    """For every custom tool call in the stream, in order: the text that the
    input deltas add up to, and the final input of the done event."""
    out = []
    current = None
    for events in steps:
        for e in events:
            if e["type"] == "response.output_item.added":
                current = [] if e["item"]["type"] == "custom_tool_call" else None
            elif e["type"] == "response.custom_tool_call_input.delta":
                current.append(e["delta"])
            elif e["type"] == "response.custom_tool_call_input.done":
                out.append(("".join(current), e["input"]))
    return out


class WorkCounter:
    """Counts Python function calls (generator resumptions included) and
    Python bytecode instructions executed while it is active. Can be entered
    many times; the counts add up."""

    def __init__(self, instructions=True):
        self.calls = 0
        self.instructions = 0
        self._with_instructions = instructions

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
        wanted = ev.PY_START | ev.PY_RESUME
        if self._with_instructions:
            mon.register_callback(self.tool, ev.INSTRUCTION, on_instruction)
            wanted |= ev.INSTRUCTION
        mon.set_events(self.tool, wanted)
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        mon.set_events(self.tool, 0)
        for e in (mon.events.PY_START, mon.events.PY_RESUME, mon.events.INSTRUCTION):
            mon.register_callback(self.tool, e, None)
        mon.free_tool_id(self.tool)


def chunked(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]
