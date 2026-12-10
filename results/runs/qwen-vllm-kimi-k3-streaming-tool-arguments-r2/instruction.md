# Stream Kimi K3 tool-call arguments as they are generated

You are working in the vLLM repository (an inference server with an
OpenAI-compatible HTTP API). The repository is checked out in the current
directory.

## Background

When a client asks for a streamed chat completion and the model decides to call
a tool, the server sends the tool call as a series of small "delta" messages.
The OpenAI streaming convention is: the first delta for a call carries the
call's `index`, a generated `id`, `type="function"` and the function `name`;
later deltas for the same call carry the same `index` and only a further piece
of the `arguments` string. The client concatenates the pieces; the result is a
JSON object in text form.

The Kimi K3 model writes its tool calls in its own markup. The parser for that
markup is `vllm/tool_parsers/kimi_k3_tool_parser.py` (class `KimiK3ToolParser`);
the docstring at the top of that file describes the markup. A tool call looks
like this (line breaks added for reading; the model does not emit them):

```
<|open|>tools<|sep|>
  <|open|>call tool="python" index="1"<|sep|>
    <|open|>argument key="code" type="string"<|sep|>print(1)<|close|>argument<|sep|>
    <|open|>argument key="opts" type="object"<|sep|>{"a":1}<|close|>argument<|sep|>
  <|close|>call<|sep|>
<|close|>tools<|sep|>
```

## The problem

`KimiK3ToolParser.extract_tool_calls_streaming` currently sends nothing for a
tool call until the whole call, up to `<|close|>call<|sep|>`, has been
generated, and then sends the name and the complete arguments in one delta.
With a long argument (for example a file's contents or a block of code) the
client sees no output for a long time and then everything at once. If
generation stops before the call is closed, the client never receives the call
at all.

## What to build

Change the streaming path of `KimiK3ToolParser` so that tool calls are sent
incrementally. The non-streaming method `extract_tool_calls` and the handling
of ordinary reply text (`content`) must keep their current behaviour. The
signature of `extract_tool_calls_streaming` must not change; as today it is
called once per generated chunk with the previous text, the full text so far
and the new piece, it returns a `DeltaMessage` or `None`, and chunks may split
the text anywhere, including in the middle of a marker.

Required behaviour, for a call inside the `tools` channel:

1. **Call start.** As soon as the call's opening marker is complete
   (`<|open|>call ...<|sep|>`) and it has a non-empty `tool` attribute, emit a
   tool-call delta with the next free `index` (0, 1, 2, ... in order of
   appearance), a non-empty `id`, `type="function"`, the function `name`, and
   `arguments` equal to `{`. A call without a tool name is dropped: nothing is
   emitted for it and it does not use up an index (this matches the
   non-streaming method).

2. **Later deltas** for that call use the same `index`, leave the function
   `name` unset, and carry only new `arguments` text.

3. **String arguments** (`type="string"`, also the default when `type` is
   missing) are streamed while they are generated:
   - when the argument's opening marker is complete, emit the JSON-encoded key,
     a colon and space, and the opening quote of the value, e.g. `"code": "`;
   - as value text arrives, emit it escaped as the inside of a JSON string
     (so `"` becomes `\"`, a newline becomes `\n`, and so on; non-ASCII
     characters are kept as they are, not turned into `\u` escapes);
   - when the argument's closing marker is complete, emit the closing quote.

   Text that could still turn out to be the beginning of a closing marker must
   be held back until it is clear what it is. Marker text must never appear in
   the emitted arguments.

4. **Arguments of any other type** (`number`, `boolean`, `null`, `object`,
   `array`, ...) are not streamed piece by piece. Nothing is emitted for such
   an argument until its closing marker is complete. Then emit the key and the
   value in one piece. The value is decoded as JSON and written out again in
   Python's default `json.dumps` layout (so `{"a":1}` is sent as `{"a": 1}`);
   if it is not valid JSON, the raw text is sent as a JSON string. This is the
   same normalisation the non-streaming method applies.

5. **Separators.** The second and later emitted arguments of a call are
   preceded by a comma and a space. Together with rules 3 and 4 this means:
   for any complete, well-formed call, the concatenation of all `arguments`
   pieces is exactly the `arguments` string that `extract_tool_calls` returns
   for the same output, whatever the chunk boundaries were.

6. **Call end.** When `<|close|>call<|sep|>` is complete, emit `}`.

7. **Calls that end early.**
   - If a call's closing marker arrives while an argument is still open, the
     call ends there. An open string argument is closed (emit `"` then `}`),
     so that what the client received is valid JSON. An open argument of
     another type has not been sent yet and is dropped (emit only `}`).
     Parsing continues normally with the next call.
   - If the `tools` channel's closing marker (`<|close|>tools<|sep|>`) arrives
     while a call is still open, close that call in the same way. Nothing that
     comes after the end of the `tools` channel is treated as a tool call.
   - If generation simply stops in the middle of a call, the client has
     received everything up to that point (for a string argument: all of the
     value text generated so far).

8. **Grouping within one step.** One invocation of
   `extract_tool_calls_streaming` returns at most one tool-call entry per
   call; all `arguments` text that becomes available for a call during that
   invocation is concatenated into that entry (the `{` of rule 1 belongs to
   the entry that carries the name). If an invocation produces neither content
   nor tool-call text, it returns `None` as before. Do not delay text to a
   later invocation when it could already be sent under the rules above.

   Example. With the output delivered in these five chunks

   ```
   <|close|>response<|sep|>
   <|open|>tools<|sep|><|open|>call tool="calc" index="1"<|sep|>
   <|open|>argument key="code" type="string"<|sep|>print(
   "hi")
   <|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>
   ```

   the `arguments` pieces sent for the call are, in order: `{`, then
   `"code": "print(`, then `\"hi\")`, then `"}`.

9. **Tolerance.** The streaming path must accept the same variations of the
   markup that the non-streaming method accepts (for example optional
   whitespace inside a marker such as `<|close|>   argument<|sep|>`, and
   several calls one after another), and must give the same names and
   arguments as the non-streaming method for malformed input such as a broken
   call opener.

10. The work done per chunk must not grow by re-parsing calls that were already
    completed.

## Notes

- The change belongs in `vllm/tool_parsers/kimi_k3_tool_parser.py`. Other
  parts of the server (for example the chat stream processor in
  `vllm/entrypoints/openai/chat_completion/`) already forward whatever deltas
  the parser returns and should not need changes.
- The existing tests in `tests/tool_use/test_kimi_k3_tool_parser.py` show how
  the parser is constructed and driven without a real model or tokenizer. A few
  of them describe the old "whole call in one delta" behaviour and will need to
  be updated to the behaviour described here.
- No GPU or model download is needed. Run the tests with the provided Python
  environment, with the repository root on `PYTHONPATH`.
- Your work is checked by a separate, hidden test suite that drives the parser
  with many different chunk sizes and inputs.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
