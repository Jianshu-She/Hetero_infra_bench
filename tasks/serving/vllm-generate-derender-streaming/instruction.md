# Streaming for the "derender" output mode of the token-level generate endpoint

## Where this is

The repository is vLLM, checked out in `vllm/`. The endpoint
`/inference/v1/generate` takes token ids and returns generated tokens. Its
handler is `ServingTokens.serve_tokens` in
`vllm/entrypoints/scale_out/token_in_token_out/serving.py`; the request and
response models are in `protocol.py` in the same folder.

A request chooses an `output_mode`:

- `"tokens"`: token ids only.
- `"text"`: token ids plus the decoded text.
- `"derender"`: token ids plus the output parsed back into a chat assistant
  message (reasoning, content, tool calls). The request's `parse_context`
  carries what the parser needs (tools, `tool_choice`, `include_reasoning`,
  the number of tool calls already in the conversation, ...). The server's
  parser class is `self.online_derenderer.parser` (`None` when the server was
  started without a tool or reasoning parser).

## The gap

`"tokens"` and `"text"` work with `stream: true`. `"derender"` does not: the
handler answers 400 `output_mode='derender' does not support stream=true.`
A client that wants parsed chat deltas while tokens arrive has to call a
second endpoint once per chunk.

## What to build

Make `output_mode: "derender"` work with `stream: true`. `serve_tokens` must
then return the same kind of event stream as the other modes (an async
generator of `data: {json}\n\n` strings, an optional usage chunk, then
`data: [DONE]\n\n`). The other modes and non-streaming `"derender"` must keep
working exactly as now.

### Chunk shape

- Each data chunk has `"output_mode": "derender"` and one choice. The choice
  has the same fields as a `"text"` choice, except that `text` is replaced by
  `delta`, a chat delta message (`role`, `content`, `reasoning`,
  `tool_calls`; the existing `DeltaMessage` model).
- In the JSON, fields of `delta` that are null are left out, so a delta with
  nothing in it is `{}`.
- `role` is `"assistant"` on the first chunk that is sent for a choice and is
  absent on that choice's later chunks.
- The usage chunk (when requested) has `"output_mode": "derender"` and
  `"choices": []`; continuous usage and `return_token_ids` behave as in the
  other modes.
- The type `GenerateStreamResponse` in `protocol.py` must accept such chunks:
  validating one gives an object with `output_mode == "derender"` whose
  choices have a `delta` attribute that is a `DeltaMessage`.

### Parsing

- The deltas, the handling of `tool_choice` / `parallel_tool_calls`, and
  `finish_reason` must be what `/v1/chat/completions` streaming produces for
  the same engine outputs and the same parser (for example: `tool_calls` as
  finish reason when tool calls were streamed, but not for a named tool and
  not on a `length` cut; tool calls dropped when `tool_choice` is `"none"`).
- With `n > 1` each choice is parsed on its own; what one choice's parser has
  buffered must not affect another choice.
- A parser object is created with the same arguments the repository already
  uses when it creates one for streaming chat parsing, and it is used only
  through the `Parser` interface (`vllm/parser/abstract_parser.py`). Before
  parsing starts it must be told the number of earlier tool calls
  (`parse_context.history_tool_call_cnt`) through
  `set_history_tool_call_count`, so that sequential tool call ids continue
  correctly.
- `parse_delta` is called once per engine output of that choice, in order,
  with that output's text and token ids, and with `finished=True` on the
  output that carries the finish reason. An engine output that has text but
  no new token ids still goes to the parser (text mode already emits such
  outputs). A parser may return nothing for an output and release the text
  later; text released on the last output must reach the client even if that
  output has no token ids.
- On a server without a parser the text of each output is the `content` of
  its delta, and `parse_context` is not required.
- A choice that ends without ever producing a token (for example an abort)
  gets one chunk with an otherwise empty delta and the finish reason.

### Which chunks are sent, and what they may show

- When the server has a parser and `parse_context.include_reasoning` is
  false, `token_ids`, `logprobs` and `sampling_mask` are null on every chunk,
  as in non-streaming `"derender"` (they would reveal the hidden reasoning).
- After parsing an engine output, a chunk is sent if at least one of these
  exists: a parsed delta, token ids that may be shown, logprob entries, a
  finish reason. If none exists, no chunk is sent for that output. If a chunk
  is sent and the parser returned nothing, `delta` is empty.
- `logprobs` have the same shape and keep the same number of `top_logprobs`
  candidates as non-streaming `"derender"` returns for the same request.

### Errors

- A request that cannot be parsed is refused with a 400 error response
  before the engine is asked to generate anything: no `parse_context` on a
  server that has a parser; a named `tool_choice` that matches none of the
  tools; a parser whose constructor rejects the request with `ValueError` or
  `VLLMValidationError`.
- If parsing fails in the middle of a stream, the client gets the usual
  error event followed by `data: [DONE]\n\n`, and the stream ends. In
  addition the engine must stop working on that request: either close the
  async generator that `generate()` returned or abort the request on the
  engine. Stopping may take long or may fail. It must not delay the error
  event, `[DONE]` or the end of the stream, and a failure while stopping must
  be caught (logging it is enough), not left as an unhandled error of a
  background task.

## Notes

- No GPU, no model download and no running server are needed. The existing
  unit tests in `tests/entrypoints/scale_out/token_in_token_out/` show how to
  drive `serve_tokens` with a mocked engine.
- The check calls `ServingTokens.serve_tokens` directly with a mocked engine
  and a real `OnlineDerenderer` whose `parser` attribute is set to a small
  test subclass of `Parser` (or to `None`). It reads the JSON of the events
  and validates chunks with `GenerateStreamResponse`. It does not look at any
  other name you add.
- Updating the documentation under `docs/serving/online_serving/` is welcome
  but is not checked.
