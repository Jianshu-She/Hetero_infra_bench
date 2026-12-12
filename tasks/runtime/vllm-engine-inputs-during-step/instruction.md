# The engine core ignores new requests and aborts while it waits for a step's model output

## Where this happens

The repository is vLLM, checked out in `vllm/`. The engine core
(`EngineCoreProc` in `vllm/v1/engine/core.py`) runs one loop,
`run_busy_loop()`:

1. `_process_input_queue()` takes the inputs that clients have sent from
   `self.input_queue` and handles each with `_handle_client_request()`. An
   input is a pair `(EngineCoreRequestType, payload)`: add a request, abort
   requests, call a utility method, and a few internal ones.
2. `_process_engine_step()` runs one step: the scheduler picks the work, the
   executor (`self.model_executor`) sends it to the worker processes, and the
   engine **waits for the model output** of a step (`EngineCore.step()`, or
   `EngineCore.step_with_batch_queue()` when the batch queue is in use, as it
   is with asynchronous scheduling). Then the scheduler is updated with the
   output.

With more than one worker process, or with one worker in its own process, the
executor is `MultiprocExecutor` (`vllm/v1/executor/multiproc_executor.py`). It
sends each call to the workers over a broadcast queue, and the answers come
back on per-worker response queues, which are `MessageQueue` objects
(`vllm/distributed/device_communicators/shm_broadcast.py`).

## The problem

While the engine waits for the model output it does nothing else. A request
that arrives one millisecond after a step began is added to the scheduler
only after that step has ended; an abort is applied only after the output has
arrived. The time the model spends computing is lost for this work, and with
the batch queue the new request also misses the next scheduling round. Users
see it as extra time to first token under load.

## What is needed

While the engine waits for the model output of a step, it must go on handling
the inputs that are safe to handle at that moment, as they arrive.

1. **Add-request and abort inputs** (`EngineCoreRequestType.ADD`, `ABORT`)
   that arrive during the wait are handled during the wait, in arrival order,
   exactly as `_handle_client_request()` handles them today. This includes
   inputs that were already in `input_queue` when the wait began, and inputs
   that arrive later while the engine is still waiting. `WAKEUP` inputs may
   also be consumed.
2. **A failed executor** (`EXECUTOR_FAILED`) seen during the wait stops the
   wait at once with the same error as today (`RuntimeError`, "Executor
   failed."). The engine must not go on waiting for an output that will not
   come.
3. **Every other kind of input is not safe during a step** (utility calls can
   change engine state or talk to the workers themselves). Such an input must
   not be handled until the step's output has arrived and the scheduler has
   been updated with it, that is, at the point where the loop handles inputs
   today. **Order must be kept**: once such an input has been seen, no input
   that came after it may be handled before it, not even an add or an abort.
   After the step they are all handled in their original order, before any
   input that arrived still later, and none is lost or handled twice.
   (Aborts are, as today, also put on `self.aborts_queue` and applied from
   there right after the output arrives; that stays as it is.)
4. **The step in progress is not disturbed.** Its output is the one the
   worker produced for it, outputs stay in step order, and the request set of
   a step that was already sent to the workers does not change. A request
   added during the wait takes part from the next scheduling round on.
5. **Waiting must stay cheap.** Today the wait costs almost no CPU. It is
   acceptable to trade some CPU for low latency at the beginning of a wait,
   but the engine thread must not keep a CPU core busy for as long as a step
   lasts. Concretely:
   - an add or abort that arrives within the first half second of a wait must
     be handled promptly (well under a second), without the output having
     arrived;
   - over a wait of five seconds in which nothing arrives, the engine thread
     may use at most about two seconds of CPU time;
   - inputs that arrive later in a very long step may wait until the step
     completes, as they do today, but must not be lost.
6. Everything else stays as it is: inputs that arrive while the engine is
   idle or between steps, the outputs put on `self.output_queue`, shutdown,
   and the blocking and non-blocking use of `MultiprocExecutor.collective_rpc`
   by other callers. An executor whose futures offer nothing beyond
   `concurrent.futures.Future` (for example the single-process executor) must
   keep working; there the engine may simply wait as it does today.

This must work for both ways of stepping (`step()` and
`step_with_batch_queue()`). In the second one, several calls to the workers
are outstanding at once and their answers come back in the order in which the
calls were sent; an answer must never be given to the wrong call.

## How the check drives the code

The hidden tests run the real loop and look only at what it does: which
scheduler methods are called, in which order, relative to the moment the
worker's answer is released, and what ends up on `output_queue`. No model,
GPU, network or child process is used. So that your change works there:

- **Engine.** `EngineCoreProc(...)` is constructed normally, so
  `EngineCoreProc.__init__` runs, with these parts replaced: `EngineCore.__init__`
  (a stand-in sets the attributes that `EngineCore.__init__` sets and the loop
  uses: `vllm_config`, `log_stats`, `model_executor`, `scheduler`,
  `batch_queue`, `batch_queue_size`, `step_fn`, `aborts_queue`,
  `async_scheduling`, `_idle_state_callbacks` and the other simple flags),
  `_perform_handshakes`, `process_input_sockets`, `process_output_sockets`.
  Any new per-engine state must therefore be created in
  `EngineCoreProc.__init__` or on first use, not in `EngineCore.__init__`.
  Then `run_busy_loop()` runs in a thread.
- **Inputs.** The test acts as the input socket thread: it puts
  `(type, payload)` on `engine.input_queue` (a `queue.Queue`), and for aborts
  also puts the id list on `engine.aborts_queue`, as `process_input_sockets`
  does. An executor failure is reported by calling the callback that the
  engine passes to `EngineCore.__init__` as `executor_fail_callback`.
- **Scheduler.** A recording stand-in with the methods the loop uses
  (`has_requests`, `schedule`, `get_grammar_bitmask`, `update_from_output`,
  `add_request`, `finish_requests`, `reset_prefix_cache`, ...).
- **Executor.** A real `MultiprocExecutor`, created with
  `MultiprocExecutor.__new__(MultiprocExecutor)` as the repository's own unit
  tests do, with only these attributes set by hand: `vllm_config` (with
  `parallel_config.enable_fault_tolerance = False`), `is_failed`,
  `output_rank`, `world_size`, `futures_queue` (a `collections.deque`),
  `rpc_broadcast_mq` (an object with `enqueue(obj)`), `response_mqs` (a list
  with one real `MessageQueue` reader, local to the process),
  `kv_output_aggregator = None`, `ec_output_aggregator = None`. The engine
  calls `execute_model(..., non_block=True)` and `sample_tokens(...,
  non_block=True)` on it as today.
- **Worker.** Whatever the executor gives to `rpc_broadcast_mq.enqueue` is
  later passed unchanged to `WorkerProc._execute_worker_rpc(request)`, which
  answers through `WorkerProc.enqueue_output` into the writer end of that
  `MessageQueue`. Keep these two method names. You may add to `MessageQueue`,
  to the executor and to its futures whatever you need.

## Constraints

- Do not start an extra thread or process for this, and do not handle inputs
  from the input socket thread: scheduler and executor are used from the
  engine loop's thread only.
- Do not change what `_handle_client_request()` does for each input type.
- No GPU and no model download are needed to work on this. Existing unit
  tests that show how to drive these classes on a CPU:
  `tests/v1/executor/test_multiproc_executor.py`,
  `tests/distributed/test_shm_broadcast.py`, `tests/v1/engine/test_engine_core.py`
  (the last one needs a model for most of its tests).
