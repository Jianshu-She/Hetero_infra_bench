# Validation record: vllm-rpc-stale-worker-replies

Result: **validated = yes**. The hidden check fails on the starting code and
passes on the reference solution. Both were observed on this machine, twice
(once in the working area, once more in a fresh directory built only with
`environment/setup.sh`).

Date: 2026-12-09. Machine: Linux x86-64, Python 3.12.9, uv 0.12.23. No GPU was
used (`CUDA_VISIBLE_DEVICES=""`); Docker was not used (not available here).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/70454
  "[Bugfix][Core] Tag MultiprocExecutor RPCs with call_id to discard stale
  worker replies", merged 2026-12-05.
- `fix_commit` a7b9358da09ea2006237f08fe40ff229dc4d95ec (squash commit),
  `base_commit` 49906af33c3aad007a901b8c422883dd08631593 (its only parent).
- Non-test change: 2 files, +101 / -40 lines
  (`vllm/v1/executor/multiproc_executor.py`,
  `vllm/distributed/device_communicators/shm_broadcast.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (test files left
  out, nothing else edited).
- Author check: commit author `aoshen02 <aoshen@inferact.ai>`; the pull
  request page (fetched as plain HTML, no API) embeds
  `"author":{"isAgent":false,...,"authorAssociation":"CONTRIBUTOR","login":"aoshen02"}`;
  two human co-authors in the commit message; the description reports a manual
  two-GPU reproduction. The only bot activity on the page is emoji reactions
  from `github-actions[bot]` and a notice that automated review was disabled
  for this fork. Not checkable: whether the author used an AI assistant.

## What the environment is

Exactly what `environment/setup.sh` does:

1. `git clone --filter=blob:none https://github.com/vllm-project/vllm`, check
   out `base_commit`.
2. `uv venv --python 3.12 venv`.
3. `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`
   inside the repository. This is the project's own "Python-only development"
   route: the Python source is used from the checkout (editable install), and
   the compiled parts are taken from a pre-built wheel on the project's wheel
   server instead of being compiled. Installed: `vllm 0.35.0rc1.dev297+g49906af33.precompiled`,
   `torch 2.14.0+cu130`, `pyzmq 27.3.0`, `pytest 9.2.0`.

Setup took 1 min 50 s with a warm uv package cache (longer on a cold cache:
PyTorch and its GPU libraries are downloaded even though no GPU is used).

## The check

`tests/run_tests.sh` runs `tests/test_stale_rpc_replies.py` (11 tests) with
pytest, from the test directory, with GPUs hidden and a 30-second limit per
test. It first asserts that the imported `vllm` is the checkout. Exit code 0 =
all tests pass.

The tests use the real engine-side code (`MultiprocExecutor.collective_rpc`,
the future's `poll()`/`result()`) and the real worker-side code
(`WorkerProc._execute_worker_rpc`, which answers through
`WorkerProc.enqueue_output`). No model is loaded and no child process is
started: the objects are created with `__new__`, as the repository's own unit
tests do. Nine tests use small in-memory queues; two use the real
shared-memory `MessageQueue` (shared memory plus a ZeroMQ socket), with both
ends in the test process.

### Commands and observed results

```
export WORK_DIR=<empty dir>
bash environment/setup.sh

# 1. Starting code (base_commit, nothing applied = the "empty change")
bash tests/run_tests.sh ; echo "exit=$?"

# 2. Reference solution
git -C "$WORK_DIR/vllm" apply solution/reference.patch
bash tests/run_tests.sh ; echo "exit=$?"
```

Starting code (fresh directory):

```
FAILED test_stale_rpc_replies.py::test_reply_left_by_failed_call_is_not_returned_to_next_call
FAILED test_stale_rpc_replies.py::test_reply_left_by_timed_out_call_is_not_returned_to_next_call
FAILED test_stale_rpc_replies.py::test_late_reply_arriving_after_next_call_was_sent_is_discarded
FAILED test_stale_rpc_replies.py::test_several_abandoned_calls_in_a_row_then_recovery
FAILED test_stale_rpc_replies.py::test_poll_does_not_block_or_complete_on_a_leftover_reply
FAILED test_stale_rpc_replies.py::test_poll_with_fresh_failure_and_leftover_reply[False]
FAILED test_stale_rpc_replies.py::test_poll_with_fresh_failure_and_leftover_reply[True]
FAILED test_stale_rpc_replies.py::test_real_queue_late_reply_after_timeout_is_discarded
FAILED test_stale_rpc_replies.py::test_real_queue_poll_with_large_reply_still_in_transit
9 failed, 2 passed in 43.82s
exit=1          (wall time 48 s)
```

The two tests that pass on the starting code are the two "normal operation
still works" tests, as intended. Typical failure on the starting code:
`AssertionError: assert ['old'] == ['new']` (the late reply to the timed-out
call is returned to the next call). The last test stops on the 30-second limit
on the starting code because `poll()` blocks.

Reference solution (fresh directory):

```
11 passed in 7.83s
exit=0          (wall time 11.5 s)
```

Repeated three more times in the working area: `11 passed` each time
(7.6–8.5 s), so the two tests that use real time (0.2 s deadline, reply after
0.6 s) were stable here.

Time for one check: about 12 s when the solution is right, up to about 50 s
when it is wrong (one test may run into the 30-second limit).

### The pull request's own tests

For reference, the two test files as they are in `fix_commit`
(`tests/v1/executor/test_multiproc_executor.py`, `tests/v1/executor/test_executor.py`,
without the four `test_custom_executor*` tests, which load a real model):

- on `fix_commit` source: `50 passed, 5 deselected`
- on `base_commit` source: `36 failed, 14 passed, 5 deselected`

## How the hidden tests differ from the pull request's tests

The pull request's tests were **not** used unchanged, because most of them
fix the exact message layout the author chose (a number in first position of
the request and reply tuples) and two private names (`_next_rpc_id`,
`_pending_overflow`). A different but correct fix would fail them, and that is
also why 36 of them fail on the starting code. Changes made:

- Kept, with the same scenarios: the pull request's four new behaviour tests
  (stale reply after a failure and after a timeout; `poll()` with a stale
  reply; `poll()` with a large reply whose second part is delayed; early
  failure with fault tolerance off versus waiting with it on).
- In those, requests and replies are now always produced by the real code on
  the other side and passed along unopened, so no message layout is assumed.
  In the large-reply test the reply is produced by a real `WorkerProc`
  instead of a hand-built tuple, and the assertions on `_pending_overflow`
  and `_next_rpc_id` were removed (the observable behaviour is still checked:
  `poll()` returns `False` without blocking, the reply later arrives whole,
  the queue still works afterwards).
- Removed assertions on how many items sit in a queue in the middle of a
  scenario where a correct fix could differ; kept "queues are empty after a
  successful call".
- Added: two tests of normal operation (ordering, `unique_reply_rank`,
  several outstanding non-blocking calls); a test where the late reply arrives
  only after the next call was sent; a test with three failed calls in a row;
  a test of the timeout case over the real `MessageQueue` with a real clock.
- Dropped: the pull request's edits to older tests that only adapt them to
  the new tuple layout.

## Check against trivial solutions

- **Empty change**: the starting-code run above (9 failed, exit 1).
- **"Empty the response queues before sending each call"** (tried, 7 lines):
  `4 failed, 7 passed`. It fails when the late reply arrives after the next
  call was sent, on the real-queue timeout test, on the early-failure `poll()`
  test and on the large-reply test.
- **"Switch fail-fast off: always collect every worker's reply before
  raising"** (tried): `5 failed, 6 passed`. It cannot help after a timeout and
  breaks the required fail-fast behaviour of `poll()`.
- **Hard-coding**: the tests use different call arguments in each step and
  compare the returned values with what the workers computed for that call,
  so a fixed return value cannot pass. There is no flag or parameter whose
  value makes the tests pass.
- After each trial the source was restored with `git checkout -- vllm`
  (`git status` clean).

## Not verified / known limits

- Not run with real worker processes, a real model or a GPU. The pull request
  description reports such a reproduction on two GPUs; it was not repeated
  here. The four `test_custom_executor*` tests of the repository fail in this
  environment on the starting code too (they start a real model) and are not
  part of the check.
- Only `use_async_scheduling=False` on the worker side is exercised. The
  reference solution also changes the worker's asynchronous output thread;
  a fix that forgets that path would still pass.
- The tests create objects with `__new__` and set a fixed list of attributes.
  A correct fix that needs a new attribute set in `__init__` would fail, so
  the instruction lists the attributes that are available. This narrows the
  solution space a little and is a mild hint.
- The requirement "`poll()` never blocks while a large reply is in transit"
  comes from the pull request (it fixes this in `MessageQueue`). On the
  starting code that situation already blocks; the instruction states it as
  required behaviour.
- Setup depends on the project's wheel server still offering a pre-built
  wheel that matches this commit. If it stops, the compiled parts must be
  built from source or taken from the nearest release (0.35.0).
- Not checked in a container; Docker could not be used on this machine, so no
  Dockerfile was written.

## Candidates considered and rejected

Read: about 260 titles from `comm_storage__debug.tsv`; file statistics of 23
changes; full diffs of the chosen one.

| Change | Why not |
|---|---|
| vllm #61432 strided weights in sharded state saving | fix is 5 lines |
| vllm #72722 hold reload modules weakly | 9 lines |
| vllm #71542 draft-only reloads with shared weights | 18 lines, mostly relaxing a condition |
| vllm #63353 child engine IDs in MultiConnector | 3 lines |
| vllm #67329 handshake key collision | about 20 lines, renames a key |
| vllm #72741 recompute entries exceeding CPU tier | 15 added lines, guard clauses |
| vllm #68710 release CPU caches on shutdown | 23 lines, and the PR removes test lines instead of adding a test |
| vllm #69048 store chunk with partial-tail hit | 5 lines |
| vllm #65363 media cache eviction during reads | 1 line; media fetching is not this layer |
| vllm #69589 thread-pool deadlock in weight transfer | 11 lines |
| vllm #67957 stop reloading after failed load | 18 lines; scheduling logic for a cache, closer to Runtime |
| vllm #67174 MultiConnector handshake metadata routing | good size (53 lines) and CPU tests; second choice. It routes metadata inside one process, so less clearly "moving data" than the chosen one |
| vllm #63752 reject stacked weights with missing shards | weight loading and good size, but half the change is a model-specific file and the fix is input validation; kept as a possible Implement task |
| vllm #66719 store the chunks that fit | 12 files, policy for what to offload: Runtime (cache management) rather than this layer |
| vllm #65939 circuit breaker for store lookups | adds a new feature with options: Implement, not Debug |
| sglang #53041, #53039 validate download paths | security checks on paths, 12–17 lines |
| sglang #51431 hf3fs batch_get alignment | 1 line |
| sglang #54455 linker ACK order | 5 lines |
| sglang #52976, #53037 lock around status updates | small locking changes; a failing test for a race is hard to make reliable |
| sglang #48114 retry replay batches under backpressure | reasonable (84 lines, CPU test); not chosen because the chosen change had the clearer symptom |
| many titles with Mooncake / NIXL / MoRIIO / NCCL / RDMA / ROCm | need special transport libraries, several GPUs or vendor hardware to test |

## Effort

About one hour of agent time in total (estimated, not timed). Hardest part:
the pull request's tests could not serve as the hidden check as they were,
because they assert the author's message layout; they had to be rewritten so
that they test behaviour only, and then re-validated in both directions.
