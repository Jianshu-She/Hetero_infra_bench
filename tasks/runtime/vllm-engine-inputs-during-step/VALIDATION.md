# Validation record: vllm-engine-inputs-during-step

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64, 128 CPU cores, shared with other jobs
(load average 40 to 60 during the runs). No GPU was used. Containers: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/65466, merged 2026-11-04.
- `fix_commit` cbc77173edae0d9e48a5e9f17b8a3f08a3083964 (squash commit),
  `base_commit` 56dc7b70ce535c8410b97fa39db3fd5eec379b30 (its only parent).
- Non-test change: 3 files, +92 / -8 lines (`vllm/v1/engine/core.py`,
  `vllm/v1/executor/multiproc_executor.py`,
  `vllm/distributed/device_communicators/shm_broadcast.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (the four test files
  of the pull request left out, nothing else edited).
- AI assistance: declared. The commit message has the trailer
  `Co-authored-by: Claude Opus 5.5` (read in a local clone).
- Review: approvals by two contributors and a maintainer as author, as recorded
  in `docs/candidates/vllm_runtime.md`. Not re-checked here (no API calls made).

## What the change does (for the reader of this record, not shown to the agent)

The engine core loop used to block in `future.result()` while a step's model
output was computed. After the change it checks for the output without
blocking and, in between, takes inputs from its input queue: add, abort,
executor-failed and wake-up inputs are handled at once, the first input of any
other kind is put aside together with everything behind it until the step is
over, and after one second without output the loop goes back to a blocking
wait.

## Environment

`environment/image.env` and `environment/setup.sh`: clone at `base_commit`,
Python 3.12 virtual environment,
`VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`.
Installed: `vllm 0.33.0rc1.dev743+g56dc7b70c.precompiled`, `torch 2.14.0+cu130`.

Image: built with `harness/build_image.sh`, 9.62 GB (`.sqsh`).

Answer leak check: the image holds no installed copy of the vLLM Python source
(only the editable link to `/opt/task/repo`, whose history is one commit,
"starting state"). `grep -rE "_INPUT_SPIN_DURATION_S|_deferred_inputs|REMOTE_READABLE_WAIT_MS"`
over all `*.py` files under `/opt` in the image: no match. (`def readable(` and
`response_ready`, two more strings from the fix, do occur, but only in unrelated
third-party packages such as `rich`, `grpc` and `supervisor`, none in vLLM.)

`environment/setup.sh` itself was not run again from an empty directory; the
working copy used for development was made with the same three commands, and
the image build runs the same install.

## The check

`tests/run_tests.sh` runs `tests/test_inputs_during_step.py` (21 tests) with
pytest, 120-second limit per test, GPUs hidden, `VLLM_TARGET_DEVICE=cpu`. It
first asserts that the imported `vllm` is the checkout.

`tests/engine_harness.py` builds the rig. Real: `EngineCoreProc` (its own
`__init__`, and `run_busy_loop()` in a thread), `MultiprocExecutor`
(`execute_model`, `sample_tokens`, `collective_rpc` and the futures), one
shared-memory `MessageQueue` as the worker's response queue, and the worker's
reply path (`WorkerProc._execute_worker_rpc` -> `enqueue_output`). Stand-ins:
`EngineCore.__init__` (it would load a model), the handshake and the two socket
threads, the scheduler (records every call in one ordered log), and the
broadcast queue (keeps each call until the test releases it, so the test
decides when a step's output "arrives"). No model, no weights, no tokenizer
file, no network, no child process.

Each test is run in two modes: "plain" (`EngineCore.step`, one worker call per
step) and "queued" (`step_with_batch_queue` with a batch queue of size 2, two
worker calls per step, calls of the next step outstanding while the engine
waits).

| Test | What it checks | On starting code |
|---|---|---|
| steps_and_outputs_without_inputs_during_the_wait (2) | five steps, outputs in order, on the output queue | passes |
| inputs_between_steps_and_while_idle (2) | idle engine handles utility, adds, abort in arrival order | passes |
| executor_with_plain_futures_still_works (1) | an executor whose futures are plain `Future` objects still works | passes |
| waiting_for_a_long_step_does_not_keep_a_cpu_busy (2) | 5-second wait: engine thread uses less than 2.4 s of CPU; a late add and abort are not lost | passes |
| request_arriving_during_the_wait_is_added_before_the_output (2) | add put from the test thread 50 ms after the wait began reaches the scheduler before the answer is released | fails |
| abort_arriving_during_the_wait_is_applied_before_the_output (2) | same for an abort | fails |
| inputs_keep_being_handled_as_they_come (2) | add, then abort, then add, each delivered when the one before was handled; the running step is not disturbed; the next step sees the new state | fails |
| other_inputs_and_everything_behind_them_wait_for_the_step (4) | add, abort, X, add, abort, add with X = utility call or start-of-wave input: the first two during the wait, X and everything behind it only after the output was processed, in order, utility answered exactly once | fails |
| executor_failure_during_the_wait_stops_the_engine_at_once (2) | loop ends with `RuntimeError` "Executor failed" without any answer released | fails |
| outputs_stay_matched_to_their_steps (2) | inputs handled during four waits in a row; in "queued" mode the first of the two answers arrives 0.2 s before the second; every step gets its own output | fails |

### Results inside the image (`harness/score.sh`)

Records: `results/validation/val-base-vllm-engine-inputs-during-step/` and
`results/validation/val-ref-vllm-engine-inputs-during-step/` (one `score-HHMMSS`
folder per run).

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base, score-114908 | empty | 14 failed, 7 passed in 96.88 s | 0 |
| val-ref, score-114908 | reference | 21 passed in 28.97 s | 1 |
| val-ref, score-115001 | reference | 21 passed in 28.90 s | 1 |
| val-ref, score-115050 | reference | 21 passed in 28.43 s | 1 |

Typical failure on the starting code:
`input delivered 50 ms after the engine began to wait for step 1 was not handled before the output arrived (waited 5 s)`.
The 14 failures are all of this kind (the behaviour is missing); none is an
import error or a missing name.

In the working copy outside the image, before the last test was added: starting
code `14 failed, 6 passed` (twice), reference `20 passed` (six times); with the
final 21 tests the reference passed once more there.

## Timing sensitivity (the point raised in the candidate notes)

The pull request's own test for the one-second limit replaces the constant
`_INPUT_SPIN_DURATION_S` by 0 and counts calls of a mocked `sched_yield` and of a
fake future's `poll()`. That pins three private names, so it was not kept. What
replaces it, and why it does not depend on machine speed:

- "Inputs already waiting are handled even in a long step": the inputs are put
  on the queue from inside the engine thread (in the hook that sees the last
  worker call go out), so they are there before the wait begins. No clock.
- "The loop stops spinning": measured as CPU time of the engine thread
  (`pthread_getcpuclockid`), not wall time, over a 5-second wait. The reference
  used 1.00 s in both modes; the bound is 2.4 s. A busy machine gives the
  thread less CPU, never more, so load cannot make a correct solution fail.
- "An input that arrives during the wait is handled": this needs a real second
  thread, and the reference only looks at inputs during the first second of a
  wait. The test delivers the input 50 ms after the wait began, measures how
  late it really was, and counts an attempt only if that was under 0.3 s;
  otherwise it repeats on the next step (up to six steps). The instruction
  promises half a second.
- "X was not handled before the answer": the test waits 0.5 s to give a wrong
  engine time to do it, then compares positions in the event log. A correct
  engine cannot fail this by being slow.
- All "the engine did X" waits have a 5-second limit and return as soon as X is
  seen.

Stress run of the reference in the working copy: whole test process pinned to
one CPU core (`taskset -c 5`): 20 passed in 27.9 s; pinned to one core that two
busy-loop processes were also pinned to: 20 passed in 59.1 s.

## How the hidden tests differ from the pull request's tests

The pull request adds `tests/v1/engine/test_inputs_during_step.py` (6 cases),
`tests/v1/executor/test_future_wrapper_poll.py` (4 cases), two cases in
`tests/distributed/test_shm_broadcast.py` and one line in an older test. They
were **not** used, because they call private names of this one solution:
`EngineCoreProc._wait_for_output`, `_deferred_inputs`, `_INPUT_SPIN_DURATION_S`,
`sched_yield` inside `core.py`, a future method `poll()`, the constructor
argument `response_ready`, `MessageQueue.readable()`,
`REMOTE_READABLE_WAIT_MS`. Measured in the working copy: these 10 cases give
`10 failed` on the starting code, `10 passed` on the reference, and `10 failed`
on the second correct solution described below.

The hidden tests keep the scenarios (adds and aborts handled while waiting;
other inputs and those behind them wait and keep their order; executor failure
raises during the wait; a future without extra abilities is simply waited for;
after the spin period the loop blocks) but drive them through the real loop
and observe only scheduler calls and the output queue. Added: both stepping
modes, inputs arriving from another thread, aborts delivered on both queues as
the real input thread does, a utility call's answer counted, outputs matched
to steps, guard tests for unchanged behaviour. Dropped: the two tests of
`MessageQueue.readable()` (a helper of this solution; a remote-reader queue is
not exercised at all).

## Second correct solution and shortcut attempts

All run in the working copy with the final tests unless stated.

| Change | Result |
|---|---|
| Second solution, written independently of the reference design (75 added lines in 2 files): no new queue method and no readiness callback; the executor's response collection is made resumable and tried with a zero timeout; the engine loop waits 0.5 ms on the input queue between tries, with no spin and no time limit; put-aside inputs live in a list created on first use | 21 passed (and 20 of 20 twice before the last test was added); in the image: reward 1, 21 passed |
| Shortcut 1: before blocking, handle the adds/aborts that are already queued, then block as before (no executor change) | 4 failed, 17 passed (the four "arriving from another thread" cases) |
| Shortcut 2: reference, but every input type handled during the wait | 4 failed, 17 passed (the four "wait for the step" cases) |
| Shortcut 3: reference with an unlimited spin period | 2 failed, 19 passed (the two CPU cases) |
| Shortcut 4: reference, but only the unsafe input itself is put aside and later adds/aborts are still handled during the wait | 4 failed, 17 passed (the four "wait for the step" cases) |
| Empty change | 14 failed, 7 passed |

There is no option or parameter whose value makes the tests pass, and the
feature cannot be "switched off" into passing: the starting code is the
switched-off state.

## What the instruction reveals

Stated: the symptom; which input kinds must be handled during the wait and
which must wait; the ordering rule; the executor-failure rule; the CPU and
promptness numbers the check uses (half a second, two of five seconds); how
the check builds the engine, executor and worker (attribute lists, method names
that must stay). Not stated: the pull request, any name the reference
introduces, how to find out without blocking whether an answer has arrived,
where to keep put-aside inputs, the spin-then-block design or its one-second
value.

## Not verified / known limits

- No real worker process, model or GPU. Only one worker and a local-reader
  `MessageQueue`; the remote-reader path of the reference's
  `MessageQueue.readable()` is not exercised, and neither is a call that
  collects answers from several workers.
- A reply too large for one shared-memory chunk (the queue's overflow path) is
  not exercised. The second solution above would mishandle it during a
  non-blocking try; the tests would not notice.
- The requirement "no extra thread" in the instruction is not checked.
- `WAKEUP` inputs during the wait are not checked (nothing observable).
- "Promptly" is checked as "before the answer is released, within 5 s", not as
  a latency number.
- The data-parallel engine (`DPEngineCoreProc`) is not exercised.
- The engine is built with a stand-in for `EngineCore.__init__`. A correct
  change that keeps new state in `EngineCore.__init__`, or uses an
  `EngineCore` attribute the stand-in does not set, would fail; the
  instruction says where new state has to be created.
- The promptness tests can in principle fail a solution that looks at inputs
  for less than 0.3 s after a wait begins; the instruction asks for 0.5 s.
- Time for one check: about 30 s when the solution is right, about 100 s on
  the starting code.
