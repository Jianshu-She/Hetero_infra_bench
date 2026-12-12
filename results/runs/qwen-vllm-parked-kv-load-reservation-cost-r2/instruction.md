# Scheduling slows down when many requests wait for an external KV load

## Where this happens

The repository is vLLM, checked out in `vllm/`. The code is the engine's
scheduler, `Scheduler` in `vllm/v1/core/sched/scheduler.py`.

Some words used below:

- **KV cache**: the per-request attention state the model keeps so that it
  does not recompute earlier tokens. It is stored in fixed-size **blocks**
  taken from one shared pool.
- **KV connector**: a plug-in that can bring KV cache content for a request
  from outside the engine (another server, a store). When the connector
  answers a lookup with "load asynchronously", the scheduler gives the request
  its blocks and puts it in the state `WAITING_FOR_REMOTE_KVS`. We call such a
  request **parked**: it holds blocks, makes no progress, and stays in the
  waiting queue until the worker reports that the load finished or failed.
- **Reservation**: the number of blocks a request still needs to hold its
  whole sequence. Before the scheduler parks one more request, it adds up the
  reservations of the requests that are already in flight and admits the new
  one only if it still fits. This gate prevents the pool from being promised
  to more requests than it can hold. The reservation of one request is
  computed by the existing method `Scheduler._request_remaining_blocks`.

## The problem

There can be thousands of parked requests at the same time (for example when
a burst of requests all hit an external cache). Today, every time the
scheduler considers parking one more request, it recomputes the reservation of
every request that is already parked and adds them all up. So the cost of one
admission grows in proportion to the number of parked requests, and a burst of
N requests costs on the order of N x N reservation computations inside a
single call of `Scheduler.schedule()`. With a few thousand parked requests
this dominates the scheduling step and delays every request on the server.

Numbers from the starting code (one `schedule()` call, 8 new requests that all
become parked, counted Python function calls per admitted request):

| requests already parked | function calls per admission |
|---|---|
| 32 | about 370 |
| 256 | about 2160 |
| 512 | about 4210 |

## What is required

Make the cost of admitting one more asynchronous KV load independent of the
number of requests that are already parked, **without changing any scheduling
decision**.

1. **Same decisions.** For every sequence of events, the scheduler must
   decide exactly what the starting code decides: which requests are
   scheduled in each step and with how many tokens, the status and
   `num_computed_tokens` of every request after each `schedule()`,
   `update_from_output()` and `finish_requests()`, which requests are
   running, and how much of the block pool is in use. The events include:
   new requests arriving; a load finishing; a load failing (with
   `recompute_kv_load_failures` on, the request is then retried); the worker
   reporting invalid blocks; requests being aborted while parked, while
   waiting, or while running; connector lookups that answer "not ready yet"
   (`(None, False)`); speculative decoding switched on; a sliding-window KV
   cache layout.
   The gate must stay exactly as strict as it is now. Admitting more, or
   fewer, parked requests than the starting code is a failure.
2. **Constant work per admission.** The work done inside `schedule()` to
   admit one more asynchronous load must not grow with the number of parked
   requests.
3. Configurations that use HiSparse (`kv_cache_config.hisparse_host_num_blocks`
   is set) must keep working and keep their current decisions. For them the
   reservation of a parked request can change while it is parked.

## How this is checked

The check runs on a CPU, in one process, with a mock KV connector. No model
weights and no GPU are used. **Nothing is timed.** Work is counted with
Python's `sys.monitoring`: the number of Python function calls (generator
resumptions count as calls) and the number of Python bytecode instructions
executed inside `Scheduler.schedule()`. "Work per admission" is the count for
a `schedule()` call that parks 8 new requests, minus the count for the same
call with no new request, divided by 8.

- Work per admission with 512 requests parked must be at most 1.25 times the
  work per admission with 32 parked (plus a small fixed allowance: 5 calls,
  100 instructions).
- With only 4 requests parked, work per admission must not be more than 1.5
  times that of the starting code (allowance: 10 calls, 200 instructions).
- 300 requests that arrive together and are all parked in one `schedule()`
  call must cost at most one quarter of what the starting code spends on that
  call, in calls and in instructions.
- While new loads are being admitted, `_request_remaining_blocks` must not be
  called for requests that are already parked, and at most 4 times per newly
  admitted request. Keep this method, with the request as its first argument.
- Decisions are compared, step by step, with a copy of the starting code's
  scheduler on fixed scenarios and on several dozen seeded random event
  sequences of the kinds listed above, on a small block pool (16 to 64
  blocks) where the gate decides most admissions.

## Constraints

- Do not weaken, bypass or switch off the admission gate, and do not change
  when requests are parked, promoted, scheduled or finished.
- Do not move the per-parked-request work to a native loop or another
  process to hide it from the counters; the requirement is that it is not
  done at all for each admission.
- The check uses only things that exist in the starting code:
  `Scheduler(vllm_config=..., kv_cache_config=..., block_size=..., log_stats=..., structured_output_manager=...)`,
  `add_request`, `schedule`, `update_from_output`, `finish_requests`,
  `requests`, `running`, `connector`, `finished_recving_kv_req_ids`,
  `recompute_kv_load_failures`, `kv_cache_manager.usage`,
  `kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks`, and
  `_request_remaining_blocks`. Keep them working as they do now. You are free
  to add any private state or helper you need.
- The repository's existing scheduler tests show how to drive this code on a
  CPU: `tests/v1/core/test_scheduler.py` (search for "async_load") with the
  helpers in `tests/v1/core/utils.py` and
  `tests/v1/kv_connector/unit/utils.py`. They download a small model
  configuration (`facebook/opt-125m`, configuration file only) the first time
  they run. A typical setup:

  ```python
  from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
  scheduler = create_scheduler(
      max_num_seqs=128, use_kv_connector=mock_kv(matched_tokens=64, is_async=True)
  )
  for request in create_requests(num_requests=64, num_tokens=80):
      scheduler.add_request(request)
  output = scheduler.schedule()   # all 64 are now WAITING_FOR_REMOTE_KVS
  ```


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
