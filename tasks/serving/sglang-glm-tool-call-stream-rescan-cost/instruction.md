# Streaming a long tool-call argument costs far more than it should

## Repository

SGLang (Python source under `python/sglang`). The work is in the two parsers
that turn the text produced by GLM models into tool calls while it is being
streamed to the client:

- `python/sglang/srt/function_call/glm4_moe_detector.py`, class `Glm4MoeDetector`
  (GLM-4.5 / GLM-4.6 output format)
- `python/sglang/srt/function_call/glm47_moe_detector.py`, class `Glm47MoeDetector`
  (GLM-4.7 output format)

## Background

A model writes a tool call as text, for example (GLM-4.7 format):

```
<tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>content</arg_key><arg_value>...</arg_value></tool_call>
```

The server receives this text a few characters at a time. For every new piece
it calls `parse_streaming_increment(new_text, tools)` on the parser object,
and sends whatever that call returns (a piece of ordinary text and/or pieces
of tool calls: the name first, then the arguments as growing JSON text) on to
the client.

## The problem

The parsers produce the right output, but they are slow when one argument is
long, for example a tool call that writes a whole source file. While a tool
call is still open (its `</tool_call>` has not arrived), the time spent on
each new piece grows with the amount of text of that call received so far. So
the total time for one call grows with the **square** of its length. With an
argument of 40,000 characters arriving 4 characters at a time, the parser
alone spends several seconds of CPU time, on the thread that serves all
requests.

Most of that time goes into regular-expression matching over text that the
parser has already looked at in earlier calls.

## What is required

Make the cost of streaming one tool call grow in proportion to its length,
for both parsers, without changing anything a client can observe.

1. **Identical output.** For any text and any way of cutting it into pieces,
   every single call of `parse_streaming_increment` must return exactly what
   it returns today: the same `normal_text` and the same list of calls (same
   `tool_index`, `name`, `parameters`, in the same order), piece by piece, not
   only when added up. After the stream, `current_tool_id`,
   `prev_tool_call_arr` and `streamed_args_for_tool` on the parser object must
   also hold what they hold today. This includes the cases that are easy to
   get wrong: the end marker `</tool_call>` arriving split over two or more
   pieces, text that only looks like the start of a marker, several tool calls
   one after another, ordinary text before or after a call, calls without
   arguments, and inputs where today's behaviour is odd. Do not "fix" odd
   behaviour; keep it.
2. **Proportional work.** See "How the work is measured".
3. Non-streaming parsing (`detect_and_parse`) and every other parser must
   behave as before.

## How the work is measured

The hidden check does not use a clock. It counts characters given to the
regular-expression engine:

- Before `sglang` is imported, the check replaces `re.compile` and the
  module-level functions `re.search`, `re.match`, `re.fullmatch`, `re.findall`,
  `re.finditer`, `re.split`, `re.sub`, `re.subn`. Pattern objects that code
  inside the `sglang` package gets from `re.compile` are wrappers that behave
  like normal pattern objects (but are not instances of `re.Pattern`).
- Each regular-expression call adds the number of characters it may look at:
  for `pattern.search(string, pos, endpos)` and the similar methods that is
  the length of the part of `string` from `pos` to `endpos` (the whole string
  if they are not given); for the module-level functions and for `sub`,
  `subn` and `split` it is the length of the whole string.
- The check streams one tool call whose argument is N characters long, in
  pieces of a fixed size (1, 4 and 16 characters), and adds up the count over
  the whole stream. It does this for N = 3,000 and N = 12,000, for both
  parsers (the GLM-4.5 parser with real line breaks and with the two-character
  sequence `\n` as separator), and for several shapes of stream: the long
  argument alone, after a short argument, in the second of two calls, as a
  long JSON object value, and after ordinary text.

Limits, for every such stream:

- the count for N = 12,000 is at most 6 times the count for N = 3,000
  (today it is about 15 times), and
- the count for N = 12,000 is at most `64 x (number of pieces) + 8 x (number
  of characters in the stream)` (today it is 30 to 85 times more than that).

The streamed tool calls must also be correct in these runs.

Moving the same repeated scanning out of regular expressions into some other
whole-buffer operation per piece is not the intent; the cost per piece should
not depend on how much of the call has already arrived.

## Constraints

- Keep the public interface of both classes: they are created with no
  arguments, and `parse_streaming_increment(new_text, tools)` returns a
  `StreamingParseResult`.
- No new dependencies. Do not change the regular-expression module or work
  around the counting; the count is meant to reflect real work.
- Hidden tests import `Glm4MoeDetector` from
  `sglang.srt.function_call.glm4_moe_detector`, `Glm47MoeDetector` from
  `sglang.srt.function_call.glm47_moe_detector`, and `Tool` / `Function` from
  `sglang.srt.entrypoints.openai.protocol`. They run on CPU without a model
  and take about a minute.
- The project's own tests for these parsers are in
  `test/registered/unit/function_call/test_function_call_parser.py`
  (classes `TestGlm4MoeDetector` and `TestGlm47MoeDetector`); they pass on the
  starting code and should keep passing.
