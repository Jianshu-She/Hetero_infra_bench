# Streamed tool calls are lost, late or out of order when one piece of output holds more than one

## Repository

SGLang (Python source under `python/sglang`). The work is in the
OpenAI-compatible server and the tool-call parsing it uses:
`python/sglang/srt/entrypoints/openai/` (Chat Completions in
`serving_chat.py`, Responses in `serving_responses.py`) and
`python/sglang/srt/function_call/`.

## Background

When a client streams a request that declares tools, the server reads the
model's output from the engine piece by piece, runs each new piece of text
through the tool-call parser selected with `--tool-call-parser`, and sends the
client what the parser found: ordinary text as content, and tool calls as a
name followed by argument fragments.

A piece is not always one token. With `--stream-interval` above 1, batched
detokenization or speculative decoding, one piece can hold a whole tool call,
several tool calls, or tool calls with ordinary text before, between and after
them.

## The problem

The streamed result today depends on how the output happens to be cut into
pieces. Symptoms that can be reproduced on the starting code (two calls,
`get_weather` then `get_time`, written in the format the selected parser
expects):

- Both calls in one piece: with many parsers (for example `qwen`, `llama3`,
  `deepseekv3`, `deepseekv31`, `trinity`) the client gets the first name with
  empty arguments and nothing else; with others (for example `glm`, `glm47`,
  `flint`, `ling3`, `mimo`, `interns1`) it gets the first call and never the
  second.
- One whole call per piece: with `hermes`, `qwen`, `llama3`, `deepseekv3`,
  `deepseekv31`, `trinity` the second call never arrives.
- Ordinary text that follows the last call in the same piece is never sent
  (for example `glm47`: `Sure.<call> Mid <call> End` loses ` End`, and any
  text of later pieces with it).
- With `tool_choice: "required"` and a parser whose own format is not used for
  that mode (the model then writes a JSON array of calls), Chat Completions
  sends calls that arrived whole in one piece only one step per later piece,
  or all at the very end of the stream.
- The same output sent one token per piece works. Non-streaming requests work.

Both streaming APIs are affected: `/v1/chat/completions` and `/v1/responses`.

## Required behaviour

For both streaming APIs, and for every registered tool-call parser:

1. **Nothing is lost.** However the model output is cut into pieces, the
   client receives every tool call that the output contains: each name exactly
   once, and argument fragments that join to the complete JSON arguments. No
   tool-call markup appears in the content. The stream ends as it does today
   for a tool-call answer (Chat: `finish_reason` `tool_calls`; Responses:
   `response.completed` whose `output` lists the same calls).
2. **Nothing is held back.** Everything that is complete within a piece is
   sent while that piece is handled, that is, before the server asks the
   engine for the next piece. In particular, when one piece holds two whole
   calls, both names and all of their arguments are sent before the next piece
   is read; they must not wait for a later piece or for the end of the stream.
   This also holds for the JSON-array form used with `tool_choice: "required"`.
3. **Generation order is kept.** When one piece holds text and calls mixed,
   the client receives them in the order the model wrote them: text before a
   call first, then that call (name, then its arguments), then the text that
   follows it, then the next call, and so on. Text after the last call is sent
   too. Example for `glm47` and `flint`, one piece
   `Sure.<call Paris> Mid <call Rome> End` must be streamed as
   text `Sure.`, call 1, text ` Mid `, call 2, text ` End`. (How much of the
   surrounding text a given format keeps is that parser's business and does
   not change; for example `glm` drops text before and between calls today.)
4. **What works today keeps working.** Output without tool calls is passed
   through once and unchanged. A tool call that is cut off or malformed must
   not cause the same text or the same call name to be sent more than once,
   and handling one piece must always finish. One token per piece keeps
   working. The existing public behaviour of the non-streaming paths does not
   change.

## Interface the hidden check uses

The check does not start a server or load a model. It builds the two serving
objects with a fake engine and reads the frames they produce, through these
existing entry points, whose signatures must keep working:

- `OpenAIServingChat._generate_chat_stream(adapted_request, request, raw_request)`:
  the engine is `tokenizer_manager.generate_request(...)`, an async generator
  of dictionaries `{"text": <all text so far>, "meta_info": {...}, "index": 0}`;
  the check parses the `data: {...}` lines (`choices[0].delta.content`,
  `choices[0].delta.tool_calls[*].index / function.name / function.arguments`,
  `choices[0].finish_reason`).
- `OpenAIServingResponses.responses_stream_generator_non_harmony(request,
  sampling_params=..., result_generator=..., model_name=..., tokenizer=...,
  request_metadata=..., require_reasoning=...)`: the check parses the events
  `response.output_text.delta`, `response.output_item.added` (items of type
  `function_call`), `response.function_call_arguments.delta` and the final
  `response.completed`.

The parser is chosen by setting the serving object's `tool_call_parser`
attribute, as the project's own unit tests do
(`test/registered/unit/entrypoints/openai/`). The check does not call any
method of the parser classes directly, so you are free to change or add to
their interfaces.

## Not required

A few defects of single parsers exist in the starting code and are outside
this task; they are not checked either way: `hermes` with both calls in one
piece (a closing tag leaks into the content), `interns1` with one token per
piece, `mistral` with more than one call, and `step3` when a whole call
arrives in one piece.

## Constraints

- Do not solve this by turning tool-call parsing or streaming off, or by
  holding the whole answer back until the stream ends.
- CPU only; no model weights and no network are needed to work on this. The
  project's unit tests under `test/registered/unit/function_call/` and
  `test/registered/unit/entrypoints/openai/` run on CPU with `pytest`.
