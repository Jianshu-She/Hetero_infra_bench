# Let the server refuse new requests when too much work is already waiting

## Where this happens

The repository is vLLM, checked out in `vllm/`. Its OpenAI-compatible server
has two processes: the API process, which receives HTTP requests, and the
engine process, which runs the model. In the API process the class `AsyncLLM`
(`vllm/v1/engine/async_llm.py`) hands each request to the engine process and
keeps a record of every request that has not finished yet (in its
`OutputProcessor`, `vllm/v1/engine/output_processor.py`). The endpoint classes
under `vllm/entrypoints/` (chat completions, completions, responses, token-in /
token-out, speech-to-text, generative scoring) call the engine through the
interface `EngineClient` (`vllm/engine/protocol.py`), which `AsyncLLM`
implements.

## The problem

The server accepts every request. Under overload all of them wait in one
queue and response times grow without bound. Operators who run several
servers behind a load balancer want an overloaded server to say "busy" at
once, so that the request can be retried on another server.

## What to build

Two optional limits, both off by default. With both off the server must behave
exactly as it does now.

### 1. Configuration

- `SchedulerConfig` (`vllm/config/scheduler.py`) gets two fields,
  `max_num_queued_reqs` and `max_num_queued_tokens`. Each is an integer `>= 0`
  or `None`; `None` (the default) means no limit; a negative value is a
  validation error.
- Command-line options `--max-num-queued-reqs` and `--max-num-queued-tokens`
  set them (through `EngineArgs` fields of the same names, default `None`).
  `--max-num-queued-tokens` accepts the same short notation as the existing
  `--max-num-batched-tokens` (`32k` = 32000, `1K` = 1024, ...).

### 2. The rule

"Unfinished request" means a request that the API process has registered and
that has neither finished nor been aborted. It does not matter whether it is
still waiting or already producing output. A request that asks for `n`
results (`n` in the sampling parameters) is `n` unfinished requests.

"Waiting prompt tokens" means the sum of the prompt lengths (in tokens) of
all unfinished requests for which the engine has not yet reported any output.
As soon as the first output of a request has arrived, its prompt no longer
counts.

A new request that would occupy `n` places (`n` = 1 unless it asks for more
results) is refused when

- `max_num_queued_reqs` is set and
  `unfinished requests + n > max_num_queued_reqs`, or
- `max_num_queued_tokens` is set and
  `waiting prompt tokens >= max_num_queued_tokens`. The new request's own
  prompt is not part of this sum, so one long prompt is still admitted by an
  idle server.

A limit of `0` therefore refuses everything. When both limits would refuse,
the request limit is the one reported.

### 3. Errors

Add to `vllm/exceptions.py`:

- `GracefulHTTPError(message, http_status)`, a subclass of `VLLMError`, for
  errors that are expected in normal operation and must reach the client with
  exactly the HTTP status they carry. Attributes `message` and `http_status`;
  `str(error)` is the message.
- `QueueOverflowError()` (no arguments): the request limit refused the
  request. Subclass of `GracefulHTTPError`, status 503 (Service Unavailable).
- `MaxQueuedTokensError()` (no arguments): the token limit refused the
  request. Subclass of `GracefulHTTPError`, status 503.

Both messages should tell the client to try again later or on another server.

`create_error_response` (`vllm/entrypoints/serve/exception_handling/error_response.py`)
must turn any `GracefulHTTPError` into an error body whose `code` is the
error's `http_status`, whose `type` is the standard phrase of that status
(for 503: `Service Unavailable`), and whose `param` is `None`. Other
exceptions keep their present mapping.

### 4. The engine client

- `EngineClient` gets a method
  `check_admission(self, n: int = 1, request_id: str | None = None) -> None`.
  It is not abstract. Its default does nothing, so engine clients that know
  nothing about the limits accept everything.
- `AsyncLLM.check_admission` applies the rule of section 2 to the current
  state: it returns `None` if a request occupying `n` places would be
  admitted now, raises `QueueOverflowError` or `MaxQueuedTokensError`
  otherwise. It changes nothing (it does not reserve a place). `request_id`
  is only for log messages.
- `AsyncLLM.add_request` (and so `AsyncLLM.generate`) must enforce the rule
  itself, for callers that did not ask first:
  - A refused request is refused as a whole: nothing of it is registered,
    nothing is sent to the engine process, and nothing needs to be aborted.
    This includes requests with `n > 1`.
  - Requests that arrive at the same time must not be able to take the same
    free place: with 5 free places and 20 simultaneous single-result
    requests, exactly 5 are admitted. This must also hold when the prompts
    still have to be tokenized inside `add_request`, during which other
    requests get to run.
  - A request that carries pooling parameters instead of sampling parameters
    occupies one place.
  - `generate()` must let the refusal reach its caller as it is (the same
    exception object type), not wrapped in another error.
- A place becomes free again when a request finishes or is aborted.

### 5. The endpoints: refuse before the response starts

For a streaming request the server sends status 200 as soon as it starts the
response, and only afterwards does the engine see the request. A refusal at
that point could only be sent as an error message inside a "successful"
stream, which load balancers and client libraries do not retry.

So every endpoint class listed above must ask
`self.engine_client.check_admission(...)` before it starts a response, at the
point where it already checks today whether the engine is dead, and must let
a refusal propagate as an exception (the server's existing exception handlers
then produce the HTTP error through `create_error_response`). The result: a
refused request gets HTTP 503 with a JSON error body, for `stream=true` just
as for `stream=false`, and `engine_client.generate` is never called for it.

Chat completions and completions pass the request's `n` (1 if not given), so
a request for 3 results is refused when fewer than 3 places are free.
Generative scoring passes the number of items to score. The other endpoints
ask for one place.

## How your work is checked

Hidden tests, CPU only, no model and no network. They

- build `SchedulerConfig` directly and parse command lines with the
  parser that `EngineArgs.add_cli_args` fills. The tests run with
  the environment variable `VLLM_TARGET_DEVICE=cpu`; set it too when you try
  the command line here, because without a GPU vLLM otherwise fails with
  "Failed to infer device type";
- create an `AsyncLLM` without running its constructor
  (`AsyncLLM.__new__(AsyncLLM)`, as the repository's own unit tests do for
  other classes) and set these attributes by hand: `vllm_config` (with
  `scheduler_config` and `cache_config`), `scheduler_config` (the same
  `SchedulerConfig` object, in case you prefer to read it from there),
  `model_config`, `log_requests`, `log_stats`, `logger_manager`,
  `output_processor` (a real `OutputProcessor`), `output_handler`,
  `input_processor` (a stand-in with `assign_request_id`, `process_inputs`
  and `process_inputs_async`) and `engine_core` (a stand-in for the engine
  process with `add_request_async`, `abort_requests_async` and
  `get_supported_tasks_async`). Your change must work with just these. The
  tests then call `add_request`, `generate`, `abort` and `check_admission`,
  and feed engine outputs to `output_processor.process_outputs` to let
  requests make progress;
- call `create_error_response` with the new exceptions;
- serve the real chat-completions and completions routes with the real
  endpoint classes and the server's exception handlers, using an engine
  client stand-in that has `check_admission(n=1, request_id=None)`, and look
  at the HTTP status and body.

## Constraints

- Do not change behaviour when no limit is set.
- Keep existing public signatures. The repository's existing unit tests that
  use hand-made engine stand-ins may need a `check_admission` added; you may
  update them.
- The counting happens in the API process, from what `AsyncLLM` already
  knows. Do not add a round trip to the engine process for it.


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
