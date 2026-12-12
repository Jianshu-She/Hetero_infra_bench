# A cancelled request keeps running when the cancel arrives before the request

## Repository

SGLang (Python source under `python/sglang`). The code involved is in
`python/sglang/srt/managers/`, mainly `tokenizer_manager.py` and
`multi_tokenizer_mixin.py`.

## Background

A request to the server passes through these parts:

- A **tokenizer worker** (`TokenizerManager`) lives in the HTTP server
  process. It accepts a request, records it under its request identifier
  (the `rid`, kept in `rid_to_state`), turns the prompt into tokens and sends
  the tokenized request to the scheduler.
- The **scheduler** runs the model. It receives tokenized requests and abort
  messages (`AbortReq`) on one input channel and handles them in the order
  they arrive.
- When the server is started with several tokenizer workers
  (`--tokenizer-worker-num` greater than 1) there are several HTTP processes,
  each with its own `TokenizerManager`. They do not talk to the scheduler
  directly. All of them send to one **router** (`MultiTokenizerRouter`), which
  forwards every message to the scheduler and routes the outputs back to the
  worker that owns the request.

A client cancels a request with `TokenizerManager.abort_request(rid)` (for
example through the `/abort_request` HTTP endpoint, or when the client
disconnects).

## The fault

The scheduler ignores an abort for an identifier it has not received yet.
Nothing sends the abort a second time. So if the abort overtakes the request
it names, the request later runs to completion: the model keeps generating for
a client that has gone away, and whoever waits for the "aborted" answer waits
for the whole generation.

This happens in two ways.

1. **Several tokenizer workers.** The abort and the request are separate HTTP
   calls and may land on different workers. A worker that does not hold the
   identifier sends the abort to the router straight away (this is how an
   abort reaches a request owned by another worker). The request itself may
   still be waiting in its own worker's backlog or be busy with tokenization,
   so it reaches the router after the abort. Under load the gap between the
   two has been measured at up to 26 seconds. The same can happen inside one
   worker, when the abort is handled before the request has been recorded.
2. **One tokenizer worker.** `abort_request` for an identifier the worker
   does not hold yet does nothing at all. When the request is recorded a
   moment later it runs normally.

(The case "the worker already holds the request but has not sent it yet" is
handled today: the worker marks the request and finishes it as aborted without
sending it. That must keep working.)

## Required behaviour

### Several tokenizer workers: at the router

"Early abort" below means: an abort for one identifier (not an abort-all),
sent by a worker that does not hold that identifier at the time.

- An early abort is still forwarded to the scheduler at once, as today. The
  request may already be running there.
- If a tokenized request with that identifier passes through the router
  afterwards, the router sends the scheduler an abort for that identifier
  **right after the request, on the same channel**, so that the scheduler
  sees the request first and the abort second. Nothing else may be sent
  between the two.
- This holds for generation requests and embedding requests, sent alone or as
  members of a batch (`BatchTokenizedGenerateReqInput`,
  `BatchTokenizedEmbeddingReqInput`). For a batch, the batch is forwarded
  unchanged and is followed by one abort for each member that had an early
  abort; other members are left alone.
- An early abort is used once. After it has been applied to a request, a later
  request that reuses the same identifier runs normally. Several early aborts
  for the same identifier count as one.
- If any output for that identifier comes back from the scheduler side
  through the router (a single message or a member of an output batch), the
  scheduler evidently held the request and the abort has taken effect. The
  early abort is then forgotten: a later request reusing the identifier runs
  normally.
- An abort sent by the worker that **does** hold the identifier must not be
  treated as an early abort. That worker already takes care of its own
  request, and a later request reusing the identifier must run normally. The
  router cannot tell the two kinds apart from today's message, so the worker
  has to tell it.
- An abort-all is never remembered.
- Requests without an early abort are forwarded exactly as today, in order,
  with nothing added.
- An early abort whose request never arrives must not be kept forever. Keep
  it long enough to cover the gap mentioned above (tens of seconds), then
  drop it. Memory used for remembered aborts must stay bounded by the number
  of aborts received in that period.

### One tokenizer worker: in the tokenizer manager

- `abort_request(rid)` for an identifier the worker does not hold yet is
  remembered. When a request with that identifier is then accepted by
  `generate_request`, it finishes as aborted (the same result a request gets
  today when it is aborted before being sent: `finish_reason` type `abort`),
  it is not sent to the scheduler, and its entry in `rid_to_state` is removed.
- Used once, as above: a later request reusing the identifier is sent
  normally. Other identifiers are not affected. An abort-all and an abort
  with an empty identifier are not remembered.
- The same time limit applies.

## How the hidden tests exercise this

- They construct a real `MultiTokenizerRouter(server_args, port_args)` through
  its constructor, with `ipc://` endpoints, connect ZeroMQ sockets to it in
  place of the workers, the scheduler and the detokenizer, and compare the
  sequence of messages the scheduler socket receives. Messages are written
  and read with the existing `sock_send` / `sock_recv` helpers in
  `io_struct.py`, so anything you add to a message must survive that
  encoding. Aborts are produced by calling `abort_request` on
  `TokenizerManager` objects and requests are sent with their
  `_dispatch_to_scheduler`.
- They create `TokenizerManager` objects without running `__init__` (the same
  way the repository's unit tests do, see
  `test/registered/unit/managers/test_tokenizer_manager_rid_cleanup.py`) and
  then call `init_running_status()`. **Any new per-object state you add to
  `TokenizerManager` must be created in `init_running_status()`.** New state
  on the router must be created by its constructor.
- All of it runs on CPU in well under a minute. No model is loaded.

## Constraints

- Do not change what the scheduler does with an abort for an unknown
  identifier.
- Do not delay, reorder or drop ordinary traffic through the router.
- No new dependencies.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
