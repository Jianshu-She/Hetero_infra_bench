# Streaming-input sessions never end after the engine aborts them or hits an error

## Where this happens

The repository is vLLM, checked out in `vllm/`. A request normally carries its
whole input at once. A *streaming-input session* is different: the caller
passes an async generator to `AsyncLLM.generate()`, and each item it yields
(a `StreamingInput`, called a *chunk* below) is sent to the engine as it
arrives. Realtime (audio) sessions work this way. The pieces involved:

- `vllm/v1/engine/async_llm.py`: `AsyncLLM` is the frontend. For a session it
  starts a background task that reads the caller's generator and sends every
  chunk to the engine as a request marked `resumable=True`, all with the same
  request id. When the generator is exhausted it sends one last request with
  `resumable=False`, which tells the engine that the input is complete. A
  second background loop (the output handler) reads what the engine reports
  and hands it to the output processor.
- `vllm/v1/engine/output_processor.py`: `OutputProcessor` keeps one state
  object per unfinished request and turns engine reports into the
  `RequestOutput` objects that `generate()` yields.
- `vllm/v1/engine/core_client.py`: the client that talks to the engine
  process(es). `DPLBAsyncMPClient` is used when several engine replicas run
  side by side; it picks a replica for each new request and remembers the
  choice so that later messages for the same request id go to the same
  replica.

For a session, the engine reports a finish reason at the end of every chunk
(`stop` or `length`). That only means "this chunk is done, send more", so the
frontend reports such an output with `finished=False` and keeps the session
open. That part works and must stay as it is.

## What users report

1. **The session hangs.** The engine ends a session on its own, either because
   it aborted it or because it hit an error, and reports finish reason `abort`
   or `error`. The caller's `generate()` loop receives that output with
   `finished=False` and keeps waiting for ever. The background task keeps
   reading the caller's input and keeps sending chunks, and at the end the
   final request, for a session the engine no longer has.

2. **Leftover sessions ("zombies").** The engine treats a chunk for a request
   id it does not know as the start of a new session. So every chunk that
   reaches the engine after it ended the session brings the session back to
   life there, with nobody left to consume or clean it up. The same happens on
   the frontend side: request state for the dead session stays in the output
   processor, so the count of unfinished requests never goes back down. Note
   that a chunk can already be on its way to the engine at the moment the
   engine ends the session, before the frontend has read the engine's report;
   this cannot be prevented, and it must still not leave a session behind.

3. **With several replicas, a leftover session cannot be aborted.** When a
   replica reports that a request has finished, `DPLBAsyncMPClient` forgets
   which replica the request was on. If a chunk of that session was on its way
   at that moment, the replica has started the session again, but an abort for
   that request id sent afterwards is delivered to no replica at all. (A chunk
   sent after the client has forgotten the replica is routed like a new
   request and may land on any replica.)

## What should happen

- For a streaming-input session, finish reason `abort` or `error` from the
  engine ends the session: the output delivered to the caller has
  `finished=True` and carries that finish reason, `generate()` returns, and
  the output processor no longer tracks the request
  (`OutputProcessor.has_request(id)` is false and
  `get_num_unfinished_requests()` drops). This holds whether or not further
  chunks were already queued in the output processor. A later engine report
  for that request id is ignored.
- `stop` and `length` on a session whose input is still open keep their
  current meaning (`finished=False`, session stays open). Ordinary requests
  behave as before.
- Once the frontend has learned that the engine ended a session, and all
  tasks have had the chance to run, **nothing is left behind**:
  - the output processor tracks no request for it;
  - no session with that request id is alive in the engine. This must hold
    for every timing, in particular when the caller's generator has a chunk
    ready at the very moment the session ends, when it produces several
    chunks in a row without waiting, when it is exhausted right after that
    chunk, and when it never produces anything again. It must hold whether
    sending to the engine suspends the sending task or completes at once.
- Other sessions and requests are not disturbed.
- With several replicas: after `DPLBAsyncMPClient.abort_requests_async(ids)`
  no replica may still hold a streaming-input session named in `ids`,
  including in the two situations of report 3. Aborts for ordinary requests
  keep going only to the one replica the request was routed to, and an abort
  for an ordinary request that has finished or was never seen is still sent
  to nobody. Requests not named in `ids` are not touched.

## How the check drives the code

The check uses no engine process, no model and no GPU. It works on real
frontend objects and replaces what is below them.

- `OutputProcessor(None, log_stats=False)` is used directly through
  `add_request`, `process_outputs`, `has_request` and
  `get_num_unfinished_requests`, with a `RequestOutputCollector` as queue.
- `AsyncLLM` is created with `AsyncLLM.__new__(AsyncLLM)`, without running its
  constructor, the same way the repository's tests in
  `tests/v1/streaming_input/` do. Only these attributes are set by hand:
  `vllm_config` (with `cache_config.kv_sharing_fast_prefill = False`),
  `model_config`, `scheduler_config` (both queue limits `None`),
  `observability_config`, `log_requests = False`, `log_stats = False`,
  `logger_manager = None`, `admission_stats = None`, `renderer` (with
  `mm_processor_cache = None`), `input_processor`, `output_processor` (a real
  `OutputProcessor`), `engine_core` and `output_handler = None`. Your change
  must not need any other attribute on `AsyncLLM`. The real `generate()` and
  the real output-handler loop are used.
- `engine_core` is a stand-in with `add_request_async(request)`,
  `abort_requests_async(request_ids)`, `get_output_async()`,
  `get_supported_tasks_async()` and `resources.engine_dead`. These are the
  only ways the frontend can talk to the engine in the check. The stand-in
  behaves like the engine: a request for an unknown id starts a session; a
  `resumable=False` request for a running session ends it; an abort removes
  it; and when it ends a session on its own it forgets it and reports one
  `EngineCoreOutput` with finish reason `abort` or `error`.
- `DPLBAsyncMPClient` is created by calling its constructor while the
  constructor of its parent class `DPAsyncMPClient` is replaced by one that
  only sets the attributes the parent would set (`core_engines`,
  `lb_engines`, `client_index`, `resources`, ...). So any new state you need
  in this client must be created in `DPLBAsyncMPClient.__init__` itself.
  Everything the client sends goes through
  `self._send_input(request_type, request, engine)`, which the check replaces
  to record what each replica receives; keep that name and those arguments.
  The check calls `add_request_async`, `abort_requests_async` and
  `process_engine_outputs`.

## Constraints

- Fix the cause in the frontend and the client. Do not disable or reject
  streaming input, do not turn `stop`/`length` into session ends, and do not
  send every abort to every replica.
- Do not rely on sleeps or timers.
- Keep the public signatures of `AsyncLLM.generate`,
  `OutputProcessor.process_outputs` and
  `DPLBAsyncMPClient.abort_requests_async`.
- No GPU and no model download are needed. `tests/v1/engine/` and
  `tests/v1/streaming_input/` in the repository show how these classes can be
  driven with stand-ins (some of those test modules need a GPU or a tokenizer
  download and will not run here; write small tests of your own instead).


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
