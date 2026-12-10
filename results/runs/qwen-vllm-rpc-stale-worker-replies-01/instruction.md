# Worker replies get mixed up between calls after one call fails or times out

## Where this happens

The repository is vLLM, checked out in `vllm/`. When the engine runs with more
than one worker process (for example a model split over two GPUs), the engine
process talks to the workers like this:

- The engine sends each remote call to all workers over one shared broadcast
  queue.
- Each worker runs the call and puts its answer on its own response queue.
- The engine reads one answer per worker and returns them in worker order.

The engine side is `MultiprocExecutor.collective_rpc` and the worker side is
`WorkerProc`, both in `vllm/v1/executor/multiproc_executor.py`. The queue is
`MessageQueue` in `vllm/distributed/device_communicators/shm_broadcast.py`.

## What users report

All reports are with two workers and fault tolerance switched off (the
default), unless stated otherwise.

1. **After a failed call, later calls return the wrong worker's data.**
   A call (in the report: an in-place weight update) fails on worker 0. The
   engine raises `RuntimeError` at once, which is expected. The user fixes the
   input and repeats the call. It now succeeds on both workers, but the result
   list contains worker 0's new answer and worker 1's answer *to the earlier,
   failed call*. From then on, every call returns an answer from worker 1 that
   belongs to the call before it. Nothing is logged; the results are simply
   wrong until the server is restarted.

2. **The same after a timeout.** A call with `timeout=` raises `TimeoutError`
   because one worker is slow. The slow worker finishes later and answers. The
   next call then receives that late answer as if it were its own. This
   happens whether the late answer arrives before or after the next call is
   sent.

3. **Non-blocking calls.** With `non_block=True` the caller gets a future and
   checks it with `poll()`. After a failed or timed-out call as above,
   `poll()` on the next call reports "done" and the future holds an old
   answer.

## What should happen

- An answer that belongs to a call the engine has already given up on (it
  raised an error or timed out) must never be returned as the answer to a
  later call. This must hold no matter when that old answer arrives.
- A call that follows a failed or timed-out call returns exactly one answer
  per worker, each produced for that call, in worker order. After it returns,
  no answers are left on the response queues.
- Several non-blocking calls may be outstanding at the same time. Each must
  still get its own answers.
- `poll()` never blocks. In particular:
  - If a worker's response queue holds only old answers, `poll()` returns
    `False` (unless the rule in the next bullet applies). Answers that other
    workers have already given to the current call must not be lost.
  - With fault tolerance off, a call fails as soon as one worker reports a
    failure for that call, without waiting for the other workers. This is the
    existing behaviour of blocking calls and must stay; `poll()` must behave
    the same way and return `True` in that situation, and `result()` must
    then raise that worker's error.
  - With fault tolerance on (`parallel_config.enable_fault_tolerance`), the
    engine waits for every worker's answer to the current call before it
    reports "One or more workers failed"; `poll()` returns `False` until
    then.
  - An answer that is too large for one shared-memory chunk travels in two
    parts: a marker in shared memory, then the body over a socket. If
    `poll()` runs when only the first part has arrived, it returns `False`
    without blocking, and the complete answer is delivered by a later
    `poll()`. The queue must stay usable for the messages that follow.
- Error messages stay as they are (for example `RPC call to <method> timed
  out.`, `Worker failed with error '...'`, `One or more workers failed`).

## Constraints

- Fix the cause. Do not make the engine wait for all workers before reporting
  a failure, do not shut the executor down after a failed call, and do not
  rely on fixed sleeps or on emptying the queues at some chosen moment.
- You may change what the engine and the workers send to each other. The
  check never looks inside those messages.
- The check builds the objects without running their constructors
  (`MultiprocExecutor.__new__(MultiprocExecutor)`,
  `WorkerProc.__new__(WorkerProc)`), the same way the repository's own unit
  tests in `tests/v1/executor/` do. Your change must work when only these
  attributes have been set by hand:
  - executor: `vllm_config.parallel_config.enable_fault_tolerance`,
    `is_failed`, `futures_queue` (a `collections.deque`), `rpc_broadcast_mq`
    (an object with `enqueue(obj)`), `response_mqs` (one per worker);
  - worker: `rank`, `use_async_scheduling` (False in the check),
    `worker_response_mq` (an object with `enqueue(obj)`), `worker` (an object
    whose methods are the remote calls).
- The check passes whatever the executor gives to `rpc_broadcast_mq.enqueue`
  unchanged to `WorkerProc._execute_worker_rpc(request)` of each worker; keep
  that method name and its single argument.
- On a response queue the engine may use only `readable()`,
  `dequeue(timeout=...)` (raises `TimeoutError` when nothing arrives in time;
  `timeout=None` waits for ever) and the existing waiting helpers. Some
  response queues in the check are real `MessageQueue` objects and some are
  simple in-memory stand-ins with just `readable`, `enqueue` and `dequeue`.
- Keep the public signature of `collective_rpc`.
- No GPU and no model download are needed to work on this. The repository's
  existing unit tests in `tests/v1/executor/test_multiproc_executor.py` show
  how to drive this code on a CPU; you may update them if your change alters
  the message layout.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
