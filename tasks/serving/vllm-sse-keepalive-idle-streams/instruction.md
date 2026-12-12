# Streaming responses are cut off by proxies while the server is silent

## Where this happens

The repository is vLLM, checked out in `vllm/`. Its OpenAI-compatible server
answers `POST /v1/chat/completions` and `POST /v1/completions` with
`"stream": true` as a stream of server-sent events (content type
`text/event-stream`; every event is some text followed by one blank line, for
example `data: {...}\n\n`).

## What users report

Many deployments put a reverse proxy, a load balancer or a tunnel in front of
the server. These close a connection when no bytes have passed for some time
(often 60 or 100 seconds). A streaming response can be silent for that long
without anything being wrong:

- the request is waiting in the queue behind other requests,
- a long prompt is being processed before the first token,
- the model is slow and there are long gaps between two tokens.

The proxy then closes the connection and the client sees a broken stream,
although the server was still working on the request. The server has no way
today to keep such a connection alive.

## What is wanted

A server option that makes the server send a harmless filler line whenever a
streaming response has been silent for a given time.

1. **Option.** `vllm serve` accepts `--sse-keep-alive-interval N`, where N is
   a whole number of seconds.
   - The parsed value is available as `args.sse_keep_alive_interval` (an
     `int`). The default is `0`.
   - `0` means the feature is off.
   - A negative value must be refused at start-up: either the parser refuses
     it, or `validate_parsed_serve_args(args)` raises `ValueError`.
   - Values that are not whole numbers (`0.5`, `nan`, `inf`, `abc`) must be
     refused as well.

2. **Feature on (N > 0).** For streaming responses of
   `/v1/chat/completions` and `/v1/completions`:
   - Whenever the response has sent nothing for N seconds, the server sends
     exactly the text `: keep-alive\n\n`. (A line that starts with a colon is
     a comment in the server-sent-events format; clients ignore it, but for a
     proxy it counts as traffic.)
   - This repeats: as long as the response stays silent, one such line is sent
     about every N seconds. It applies before the first event as well as
     between two events.
   - The N seconds count silence, not time since the response began. A
     response that keeps producing events more often than every N seconds
     gets no keep-alive line at all.
   - The events of the response itself must arrive complete, unchanged and in
     their original order, with nothing lost and nothing sent twice, whatever
     the timing between an event and a keep-alive line.
   - Producing the response must not be disturbed by a keep-alive line: the
     stream that the serving layer returned keeps running, it is not
     cancelled, restarted or closed because the timer fired.
   - When the stream ends, the response ends at once (it does not wait for
     the interval to pass).
   - If the stream raises an exception, that exception surfaces in the same
     way as it does with the feature off.
   - If the client disconnects, the stream that the serving layer returned
     must be closed promptly, even if it is waiting at that moment and even if
     the next keep-alive line is far in the future. Closing it is what makes
     the engine stop working on the request, so it must not be skipped or
     delayed until the next event or timer. After the request has ended,
     nothing that was started for it (tasks, timers) may still be running.

3. **Feature off (N = 0, the default).** Streaming responses are exactly as
   they are today: no extra bytes, however long the response is silent.

4. Non-streaming answers (JSON bodies, including error answers) are never
   changed.

## How the check uses the code

The hidden check needs no model and no GPU. It works like this, so these
names and call paths must keep working:

- It builds the `vllm serve` parser with
  `vllm.entrypoints.openai.cli_args.make_arg_parser`, parses a command line,
  and calls `validate_parsed_serve_args(args)`.
- It creates the application with
  `vllm.entrypoints.launchers.app.build_app(args, supported_tasks=("generate",))`.
  It does **not** call `init_app_state`. The only place the application can
  learn the interval from is therefore the `args` object given to `build_app`
  (which `build_app` already stores as `app.state.args`).
- It sets `app.state.openai_serving_chat` and
  `app.state.openai_serving_completion` to stand-in objects whose
  `create_chat_completion(request, raw_request)` /
  `create_completion(request, raw_request)` return either an `ErrorResponse`
  or an asynchronous generator of strings (the events), exactly what the real
  serving classes return for streaming requests.
- It sends requests to the application in the same process through the ASGI
  interface (as Uvicorn would, ASGI HTTP spec version 2.3: a client
  disconnect is reported to the application as an `http.disconnect` message)
  and looks at the bytes of the response, at how the stand-in generator
  ended, and at the asyncio tasks that are still alive afterwards.

## Constraints

- Other endpoints need not change.
- Do not change the default behaviour of the server.
- The repository's own tests for the command line are in
  `tests/entrypoints/openai/test_cli_args.py`; you may add tests of your own.
