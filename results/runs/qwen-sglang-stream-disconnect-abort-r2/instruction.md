# A streaming chat request keeps running after its client has gone

## Repository

SGLang (Python source under `python/sglang`). The server front end lives in
`python/sglang/srt/entrypoints/` (the OpenAI-compatible chat endpoint is
`entrypoints/openai/serving_chat.py`) and talks to the engine through
`python/sglang/srt/managers/tokenizer_manager.py`.

## The problem

A client calls `/v1/chat/completions` with `"stream": true`, reads a few
chunks and then goes away (closes the connection, times out, is killed).

Expected: the server notices and tells the engine to stop that request, so the
GPU is free for other requests.

Observed: in common cases the engine is never told. The request keeps
generating until it reaches its token limit, and its bookkeeping entry in the
front end stays until then. With long outputs and many impatient clients the
server spends most of its time generating text nobody reads. Sometimes the
request is stopped much later, at a moment that has nothing to do with the
client leaving; that is luck (memory clean-up), not a working mechanism.

Non-streaming requests do not have this problem.

Find out why and fix it.

## How the front end and the engine talk (background)

- `TokenizerManager.generate_request(obj, raw_request)` is the asynchronous
  generator through which every request passes. `TokenizerManager.rid_to_state`
  holds one entry per request that is still alive, keyed by request id (`rid`).
- The front end stops a request by sending an `AbortReq` message
  (`sglang.srt.managers.io_struct.AbortReq`) to the engine. All messages to the
  engine go through `TokenizerManager._dispatch_to_scheduler`.
- The engine matches an abort against request ids **by prefix**: an abort for
  `"job"` also stops `"job-1"`.
- A request id may be used again as soon as its request has finished.

## Required behaviour

1. **A failed write stops the request.** A web server reports a lost client to
   the application by raising `OSError` from the ASGI `send` call for a body
   message. When that happens to a streaming chat response whose request is
   still running, the engine must receive an `AbortReq` for that request's id.
   This must have happened by the time the response call has ended (returned
   or raised) and the event loop has run its pending work; it must not depend
   on garbage collection. It must hold for whatever ASGI spec version the web
   server announces in the connection scope (`scope["asgi"]["spec_version"]`,
   for example `"2.3"`, `"2.4"`, `"2.5"`), and whether the first write fails
   or a later one.
2. **A reported disconnect stops the stream.** The server can also ask the
   request object: `await raw_request.is_disconnected()`. Today only
   non-streaming requests ever ask. For a streaming chat request, once this
   returns true, the request must be aborted at the engine and the stream must
   end no later than the next engine output: output that arrives after that
   must not be sent to the client.
3. **Only the request of the client that left is stopped.** Exactly one request
   id may appear in the aborts, the one of that client.
4. **A finished request is never aborted**, however its response ends. Because
   of prefix matching, a late abort for a finished `"job"` would stop a running
   `"job-1"`. And if a new request has taken over the id of a finished one,
   the old response going away must not touch the new request.
5. **Nothing else changes.** A stream whose client stays is delivered
   completely, ends with `data: [DONE]`, sends no abort and leaves no entry in
   `rid_to_state`. A client that is reported through an `http.disconnect`
   message (older ASGI spec versions) still gets its request aborted.
   Non-streaming requests keep their current disconnect behaviour.

## Constraints

- Fix it in SGLang's own code. Do not change, pin or patch the web framework
  (Starlette / FastAPI / Uvicorn), and add no dependencies.
- Do not remove or disable existing abort or clean-up paths.

## How it will be checked

Hidden tests run on CPU without a model, an engine or a network. They

- build a `TokenizerManager` without calling `__init__`, replace
  `_dispatch_to_scheduler` with a recorder and feed engine output in through
  `TokenizerManager._handle_batch_output` (and an abort confirmation through
  `_handle_abort_req`);
- call the existing method
  `OpenAIServingChat._handle_streaming_request(adapted_request, request, raw_request)`
  and then run the object it returns as an ASGI application,
  `await response(scope, receive, send)`, with their own `receive` and `send`
  functions and with different `spec_version` values in the scope;
- simulate the client leaving in three ways: `send` raises `OSError` on a body
  message; `raw_request.is_disconnected()` starts returning true; `receive`
  returns `{"type": "http.disconnect"}`;
- then look at which `AbortReq` messages were sent, what is left in
  `rid_to_state`, and which bytes were sent to the client.

So keep those names and call signatures working. The tests replace
`asyncio.sleep` with a version that does not wait, so a fixed delay in the code
neither helps nor hurts.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
