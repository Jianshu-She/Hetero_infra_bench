# Two-stage scoring leaves cached queries and engine requests behind when a request fails or the client disconnects

## Where this happens

The repository is vLLM, checked out in `vllm/`. The score and rerank endpoints
of the HTTP server are handled by `ServingScores` in
`vllm/entrypoints/pooling/scoring/serving.py` (its base class is in
`vllm/entrypoints/pooling/base/serving.py`).

For "late-interaction" models (models that compare a query and a document
token by token) the handler `ServingScores.flash_late_interaction` works in
two stages:

1. **Query stage.** Every query is sent to the engine as its own engine
   request. The engine keeps the result (the query's token embeddings) in a
   cache inside its worker processes, under a "query key".
2. **Document stage.** Every document is sent as its own engine request that
   names the query key it must be scored against. The engine returns one score
   per document.

Each engine request is started with `self.engine_client.encode(...)`, which
returns an async generator (below: a "result stream") that yields the
request's output. If anything goes wrong, the handler has to clean up: stop
the engine requests it started with `self.engine_client.abort(ids)`, and
remove the cached queries with
`self.engine_client.collective_rpc("release_late_interaction_query_cache", args=(query_keys,))`.

## What users report

1. **Client disconnects.** When the HTTP client goes away, the server cancels
   the handler (an `asyncio` cancellation). Afterwards cached queries are
   sometimes still in the workers' memory and document requests are still
   running in the engine. Under load this adds up until the server is
   restarted.
2. **A second cancellation interrupts the cleanup.** The handler can be
   cancelled again while it is already cleaning up (the server does this on
   shutdown and on some timeouts). Then the cleanup stops half way: either
   the abort or the cache release never takes effect.
3. **One failed request, the others keep going.** When one query or one
   document of a stage fails, the handler returns the error, but the result
   streams of the other requests of that stage are still open and working
   when `abort` is called. A request that is still being submitted at that
   moment can reach the engine after the abort and then runs to the end
   against a query that has already been removed.
4. **Cleanup can wait for ever.** If the engine does not answer the abort or
   the release call (for example a worker is stuck), the handler never
   returns.

## What should happen

When either stage fails or the handler is cancelled:

- **Stop first, then abort, then release.** Before `abort` is called, every
  result stream of the stage that was running must have stopped: it has
  either delivered its final output, or it has been closed or cancelled and
  has finished unwinding (its `finally` blocks have run). Then `abort` is
  called with the query keys and the document keys created so far, then the
  cached queries are released. As today, the release is attempted even if
  `abort` raises, and nothing is aborted or released if no query key was
  created yet.
- **The handler waits for the cleanup.** It does not return (or raise) while
  the cleanup is still in progress, except for the time limit below.
- **Cancellation does not interrupt the cleanup.** If the handler is
  cancelled while it is cleaning up, once or many times, the cleanup still
  runs to its end: both the abort and the release take effect. Only then does
  the handler end, and it ends as cancelled (`asyncio.CancelledError`), also
  when the cleanup was started by an ordinary error. A cancellation must
  never be swallowed.
- **The wait has one time limit.** Add a module-level constant
  `_LATE_INTERACTION_CLEANUP_TIMEOUT_SECONDS = 10.0` to
  `vllm/entrypoints/pooling/scoring/serving.py` and read it each time it is
  needed (the check changes its value at run time). The handler waits at most
  about this long for cleanup after the streams have stopped. Repeated
  cancellations neither shorten this wait nor start it again. When the limit
  is reached the handler stops waiting and ends with the original outcome
  (the request's own error, or `asyncio.CancelledError` if it was cancelled).
  If it was the abort that did not answer in time, the release must still be
  attempted (it may happen shortly after the handler has returned).
- **Errors.** The caller always sees the request's own error (for a failed
  engine request, the exception from `output.error.to_exception()`, as
  today), never an error raised by the cleanup. Cleanup errors and the
  timeout are only logged.
- **Normal operation is unchanged.** Scores come back in the order of the
  documents, whatever order the engine finishes them in. Other pooling
  endpoints that share code in `base/serving.py` keep working.

## Constraints

- Fix the cause in the serving code. Do not change the engine, and do not
  rely on fixed sleeps.
- The check drives `ServingScores.flash_late_interaction()` itself, with a
  small in-memory stand-in for the engine. No model and no GPU are involved.
  It builds the object without running its constructor
  (`object.__new__(ServingScores)`), the same way the repository's own test
  `tests/entrypoints/pooling/scoring/test_late_interaction_serving.py` does,
  and sets by hand only:
  - `engine_client`: the stand-in. It offers exactly three calls:
    `encode(...)` with the keyword arguments used today (returns an async
    generator), `await abort(request_ids)`, and
    `await collective_rpc("release_late_interaction_query_cache", args=(query_keys,))`
    (a `timeout=` argument is accepted too);
  - `io_processor`, `model_config`, `request_logger = None`;
  - `_init_ctx`, `_preprocessing` and `_postprocessing_async`, replaced by
    simple stand-ins. Keep calling these three as today. The context has no
    `raw_request`.
- The check does not replace any other method, so the stages run your real
  code down to `engine_client.encode`.
- Keep the request ids as they are today: the id given to `encode` for a
  query is its query key, and for a document its document key; the keys are
  stored in `ctx.late_interaction_query_keys` and
  `ctx.late_interaction_doc_keys`. On success `ctx.final_res_batch` holds the
  document outputs in document order and `ctx.query_final_res_batch` the
  query outputs in query order.
- In the stand-in, as in the real engine, a request that has been submitted
  stays in the engine until it finishes by itself or `abort` names it.
  Closing or cancelling its result stream alone does not remove it.
- You may add or change private helpers freely; the check does not look at
  them, at log text, or at how many times `abort` is called.


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
