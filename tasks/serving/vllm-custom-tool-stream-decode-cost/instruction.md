# Streaming a long custom tool call gets slower with every piece

## Where this happens

The repository is vLLM, checked out in `vllm/`. The code is the streaming
side of the Responses API (`/v1/responses` with `stream=true`), on the path
used by models that do not use the Harmony format:
`SimpleStreamingEventProcessor` and the `emit_simple_*` functions in
`vllm/entrypoints/openai/responses/streaming_events.py`, with helpers in
`vllm/entrypoints/openai/responses/utils.py`.

Some words used below:

- **Custom tool**: a tool of type `"custom"` in a Responses request. Unlike a
  function tool, its input is free text (for example a shell script or a
  patch), not a JSON object.
- **Arguments** and **payload**: the model does not write the free text
  directly. It writes a small JSON object with one key, `{"input": "<text>"}`.
  This JSON text is the *arguments*; the decoded value of `"input"` is the
  *payload*. The server writes this object with `encode_custom_tool_input`
  and reads it with `decode_custom_tool_input` (complete arguments) and
  `decode_custom_tool_input_prefix` (arguments that are still being
  streamed); all three are in `responses/utils.py`.
- **Piece**: the model's output reaches the server a few characters at a
  time. Each piece of the arguments is handed to the processor as a
  `DeltaMessage` with one tool call. For a custom tool, the processor answers
  with `response.custom_tool_call_input.delta` events that carry the newly
  decoded part of the payload, and at the end of the call with
  `response.custom_tool_call_input.done` and `response.output_item.done`.

## The problem

For every piece of a custom tool call, the processor decodes the whole
arguments text received so far, from its first character, to find out what
the new piece adds to the payload. So the cost of one piece grows in
proportion to what was streamed before it, and the cost of streaming a
payload of N characters grows with N x N. Custom tool inputs are often long
(whole files, long scripts), and this work runs in the server's event loop,
where it delays every other request.

Numbers from the starting code. The payload is the 31-character line
`echo "a > b" | tee logs/café 😀` + newline, repeated; the arguments are cut
into pieces of 4 characters; counted is the Python work per piece:

| lines in the payload | function calls per piece | bytecode instructions per piece |
|---|---|---|
| 20 | about 70 | about 7 400 |
| 80 | about 130 | about 26 200 |
| 320 | about 370 | about 101 000 |

## What is required

Make the work per piece independent of how much of the call has already been
streamed, **without changing a single event**.

1. **Same events.** For every stream, the processor must emit exactly the
   events the starting code emits, after every piece: the same event types in
   the same order, the same `delta` text in every
   `response.custom_tool_call_input.delta`, the same final `input`, the same
   output items. Nothing may be sent earlier, later, or in different portions
   than today. The starting code has precise behaviour in a number of
   situations, and all of it must be kept. Examples: the text received so far
   ends in whitespace; it ends in the middle of an escape sequence (`\`,
   `\u00`); it ends between the two halves of a character that JSON writes
   as two escapes (`😀`); the arguments are laid out differently
   from what `encode_custom_tool_input` writes (no space after the colon,
   line breaks, more keys, the `"input"` key not first, a value that is not a
   string); the arguments are not JSON at all; text follows the closing
   brace; the stream stops in the middle of the call; several tool calls
   follow each other. `decode_custom_tool_input_prefix` defines what has to
   be streamed after each piece.
2. **Constant work per piece** when the arguments are laid out the way
   `encode_custom_tool_input` writes them: `{"input": "` followed by the
   JSON-escaped payload. Characters outside ASCII may come as they are or as
   `\uXXXX` escapes (both occur in practice). This must hold for any piece
   size, including one character per piece.
3. For arguments in any other layout, and from the point where the payload's
   closing quote has arrived, the cost may stay as it is today. The events
   must still be the same.

## How this is checked

The check runs on a CPU in one process. No model, no tokenizer and no GPU are
used. **Nothing is timed.**

It drives the processor the way the server does (see
`_process_simple_streaming_events` in
`vllm/entrypoints/openai/responses/serving.py`):

```python
processor = SimpleStreamingEventProcessor(tools=request_tools)
for message in delta_messages:                 # DeltaMessage objects
    for part in split_delta(message):
        target, tool_call = processor.resolve_target_state(part)
        if target.name == "NONE":
            continue
        if processor.needs_transition(target, tool_call):
            events += processor.close_current()
            events += processor.open(target, tool_call)
        events += processor.emit_delta(part, None, None)
events += processor.close_current(status)      # "completed" or "incomplete"
items = processor.output_items
```

Only these names are used, with these signatures. The events are compared as
`event.model_dump()`; the random item and call ids are compared by position,
not by value.

- **Events.** The same stream is run through an unchanged copy of the
  starting code and through your code, and the events are compared after
  every message. The streams are several thousand seeded random ones: one
  custom tool call whose arguments are well-formed JSON in the layouts listed
  above (complete, or cut off at any character), or plain text; cut into
  pieces at random places, down to one character per piece; and streams
  with reasoning, text, function tool calls and several custom tool calls.
  The payloads contain quotes, backslashes, control characters, several
  kinds of whitespace (also non-ASCII), characters outside the Basic
  Multilingual Plane, and `\uXXXX` escapes in lower and upper case, also for
  single surrogate halves. Arguments with an escape sequence that JSON does
  not allow (such as `\q` or `\u12"`) are not part of the comparison.
- **Work.** Python's `sys.monitoring` counts the Python function calls
  (generator resumptions count as calls) and the Python bytecode
  instructions executed inside the processor calls shown above. "Work per
  piece" is the count for one whole custom tool call divided by the number
  of pieces. With the payload line from the table:
  - for payloads of 20, 80, 320 and 1280 lines, the work per piece of each
    size must be at most 1.25 times that of the next smaller size and of the
    smallest size (plus a fixed allowance of 2 calls and 50 instructions),
    for pieces of 1, 4, 7, 37 and 64 characters, some with the non-ASCII
    characters as they are and some with them as `\uXXXX` escapes;
  - for 120 lines, at most one third of the starting code's function calls
    and one eighth of its instructions;
  - for payloads of 0 and 1 line, at most 1.5 times the starting code
    (allowance: 5 calls, 100 instructions);
  - the work per piece of three calls in a row must be like that of one.

## Constraints

- Do not change what is streamed or when: no batching of pieces, no delay
  until the end of the call, no dropped or merged events.
- Do not move the repeated work to a native library call, a thread or
  another process to hide it from the counters. The requirement is that the
  part of the arguments that was already decoded is not read again for each
  new piece.
- `encode_custom_tool_input`, `decode_custom_tool_input` and
  `decode_custom_tool_input_prefix` are used elsewhere; keep them working as
  they do now. You may add helpers and state of your own.
- The repository's tests for this code are in
  `tests/entrypoints/openai/responses/test_streaming_events.py` (class
  `TestCustomToolStreaming` shows how to build the delta messages). They run
  without a model: `python -m pytest tests/entrypoints/openai/responses/test_streaming_events.py -q`.
