# Validation record: vllm-parked-kv-load-reservation-cost

Result: **validated = yes**. The hidden check fails on the starting code and
passes on the reference solution. Both were observed twice on this machine:
in a working directory built as `environment/setup.sh` does, and inside the
task image through `harness/score.sh` (reference: three runs).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used
(`CUDA_VISIBLE_DEVICES=""`). Containers: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/65285
  "[Perf][Core] Cache parked async KV loads' admission reservations", merged
  2026-11-05.
- `fix_commit` 14d3ec2b89385a80829b964dec8d387b0448d6f7 (squash commit),
  `base_commit` ef70c6a23fc4875bf014345c264d06e03e174719 (its only parent).
- Non-test change: 1 file, +31 / -6 lines (`vllm/v1/core/sched/scheduler.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (the two test
  files of the pull request left out, nothing else edited).
- AI assistance: declared. The commit message has
  `Co-authored-by: Claude Opus 5.5` and `Co-authored-by: vllm-agent` (read in
  a local clone). Review: the candidates list records an approval by a
  maintainer (njhill); this was not looked up again (no GitHub API calls were
  made for this task).

## What the task is

"Parked" = a request whose KV cache is being loaded from outside the engine
(status `WAITING_FOR_REMOTE_KVS`). Before the scheduler parks one more
request, it adds up how many blocks the in-flight requests still need (their
"reservations"). The starting code recomputes this for every parked request on
every admission, so one admission costs time proportional to the number
parked. The reference keeps a running total for parked requests and updates
it when a request is parked, promoted, scheduled or finished.

## What the environment is

Exactly what `environment/setup.sh` does: clone, check out `base_commit`,
`uv venv --python 3.12`, `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`.
Installed in the working directory: `vllm 0.33.0rc1.dev870+gef70c6a23.precompiled`,
`torch 2.14.0+cu130`, `pytest 9.2.0`, Python 3.12.9 (the image has Python
3.12.16).

## The check

`tests/run_tests.sh` runs `tests/test_parked_load_admission.py` (16 tests)
with pytest from the test directory, GPUs hidden, vLLM's CPU platform selected
(`VLLM_TARGET_DEVICE=cpu`), Hugging Face libraries in offline mode with an
empty cache. It first asserts that the imported `vllm` is the checkout.

Files in `tests/`:

- `test_parked_load_admission.py` the tests.
- `sched_helpers.py` builds a scheduler with a mock KV connector. Cut down
  from the repository's own test helpers. It writes a 20-line model
  configuration file (the public configuration of `facebook/opt-125m`, no
  weights, no tokenizer) into a temporary folder, so nothing is downloaded.
- `baseline_scheduler.py` an unchanged copy of
  `vllm/v1/core/sched/scheduler.py` at `base_commit`. The tests load it under
  another module name and use it as the reference for "decisions must not
  change".

Two groups of tests:

1. **Decisions equal to the starting code** (9 tests).
   - 3 x 12 seeded random event sequences (full attention; full attention
     with speculative decoding; sliding window), 60 steps each on a 64-block
     pool: random arrivals, finished loads, failed loads, invalid blocks,
     aborts, lookups that answer "not ready". After every `schedule()` and
     after every `update_from_output()` + aborts, the scheduled tokens, every
     request's status and `num_computed_tokens`, the running set and the pool
     usage must equal those of the baseline scheduler run with the same seed.
     The test also asserts that all five kinds of transition occurred.
   - Fixed scenarios: second load held back while the first needs the pool;
     a failed load still keeps new loads out; room given back by an aborted /
     finished / failed parked load is reused exactly as in the starting code.
     Two of these are run on the code under test and on the baseline copy.
2. **Counted work** (7 tests). Nothing is timed. A `sys.monitoring` tool
   counts Python function calls (`PY_START` + `PY_RESUME`) and bytecode
   instructions (`INSTRUCTION`) inside `Scheduler.schedule()`.
   "Work per admission" = (count for a call that parks 8 new requests − count
   for the same call with none) / 8.
   - work per admission at 512 parked ≤ 1.25 x that at 32 parked (+5 calls,
     +100 instructions);
   - at 4 parked, not more than 1.5 x the starting code;
   - 300 requests parked in one call cost ≤ 1/4 of the starting code;
   - `_request_remaining_blocks` (exists in the starting code, named in the
     instruction) is not called for already parked requests while 8 new ones
     are admitted, and at most 32 times in total (2 sizes);
   - a self-check that the counter does see the growth in the baseline copy.

Measured work per admission (function calls, bytecode instructions); the
numbers were identical in repeated runs:

| parked | starting code | reference |
|---|---|---|
| 4 | 148.4, 3118 | 96.4, 2147 |
| 32 | 372, 7397 | 96, 2141 |
| 256 | 2164, 41669 | 96, 2141 |
| 512 | 4212, 80837 | 96, 2141 |

Burst of 300 in one call: starting code 385 269 calls / 7 452 876
instructions, reference 28 856 / 643 469 (13.4 x and 11.6 x less; the test
asks for 4 x).

### Commands and observed results, working directory

```
export WORK_DIR=<empty dir>
bash environment/setup.sh
bash tests/run_tests.sh                                   # starting code
git -C "$WORK_DIR/vllm" apply solution/reference.patch
bash tests/run_tests.sh                                   # reference
```

Starting code:

```
FAILED test_parked_load_admission.py::test_work_per_admission_does_not_grow_with_parked_loads
FAILED test_parked_load_admission.py::test_remaining_blocks_helper_is_not_called_for_parked_loads[64]
FAILED test_parked_load_admission.py::test_remaining_blocks_helper_is_not_called_for_parked_loads[512]
FAILED test_parked_load_admission.py::test_total_work_of_a_burst_of_loads
4 failed, 12 passed
```

The 12 that pass on the starting code are the nine decision tests (they
guard against changed behaviour), the self-check of the counter, and "not
dearer with few parked". The four failures are the behaviour that is wrong
(cost grows with the number parked); there is no import error.

Reference: `16 passed`, three runs in a row (about 19 s each; about 12 s with
the CPU platform setting that was added later).

### In the task image (harness/score.sh)

Image built with `harness/build_image.sh` (9.62 GB `.sqsh`, Python 3.12.16),
scored with `harness/score.sh` in a fresh container each time. Logs are in
`results/validation/val-base-vllm-parked-kv-load-reservation-cost/` and
`results/validation/val-ref-vllm-parked-kv-load-reservation-cost/`.

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base, score-073702 | empty | 4 failed, 12 passed in 39.5 s (the same four tests as above) | 0 |
| val-ref, score-073759 | reference.patch | 16 passed in 38.2 s | 1 |
| val-ref, score-073858 | reference.patch | 16 passed in 38.6 s | 1 |
| val-ref, score-073958 | reference.patch | 16 passed in 37.0 s | 1 |

A first attempt in the image failed in all 16 tests, on both the starting
code and the reference, with "Failed to infer device type": the container
shows no GPU and the installed build is a CUDA build, so vLLM found no
platform. `run_tests.sh` now sets `VLLM_TARGET_DEVICE=cpu`, which selects
vLLM's CPU platform on any machine. The numbers in this file were measured
again with that setting and did not change.

### The pull request's own tests

The five tests the pull request added to `tests/v1/core/test_scheduler.py`
(run in the repository, with the test files of `fix_commit`; they download the
`facebook/opt-125m` configuration):

- on `fix_commit` source: `5 passed`
- on `base_commit` source: `4 failed, 1 passed`
  (`test_failed_load_reservation_keeps_new_async_loads_out` passes on both)

## How the hidden tests differ from the pull request's tests

The pull request's tests were not used unchanged: three of the five read
private names that only the reference has (`_parked_reservations`,
`_parked_reserved_blocks`, `_reserve_parked`, `_unreserve_parked`), which is
also why they fail on the starting code with `AttributeError`.

- `test_async_load_admission_reads_parked_reservations_from_cache`: the call
  count on `_request_remaining_blocks` is kept (that method exists in the
  starting code and the instruction names it), relaxed from "exactly once per
  new request, in order" to "never for a parked request, at most 4 per new
  request", at two sizes. The assertion on `_parked_reserved_blocks` is gone.
- `test_cached_reservations_admit_like_on_demand_sum`: upstream gets the
  "on-demand" behaviour by replacing two private methods of the reference.
  Here the on-demand behaviour is the starting code's scheduler itself, loaded
  from a copy, so no private name is needed. Same event generator and
  parametrisation; 12 seeds instead of 8; the per-step comparison also covers
  the running set and pool usage, and is made after `update_from_output` too.
  The internal consistency checks (`check_reservations`) are gone; the event
  "a promoted load is still held" is detected from request statuses.
- `test_failed_load_reservation_keeps_new_async_loads_out`: kept as it is
  (public behaviour only).
- Added: the work counter tests (function calls and bytecode instructions,
  independent of any method name); the burst test; the "not dearer with few
  parked" test; three scenarios where a parked load is aborted / finishes /
  fails on a full pool; the existing upstream wedge scenario
  (`test_async_load_reservation_prevents_wedge_e2e`) as a guard.
- Dropped: the one-line change to `assert_scheduler_empty` in the
  repository's helpers (reads `_parked_reservations`).
- The repository's helper modules are not imported; the needed parts are in
  `sched_helpers.py`, with a local model configuration instead of a download.

## Check against wrong and trivial solutions

Each variant below was made by editing the reference in the working
directory, then `tests/run_tests.sh` was run. The source was restored
afterwards.

| Variant | Result |
|---|---|
| Starting code (empty change) | 4 failed, 12 passed |
| Gate switched off (reservation always 0) | 8 failed |
| Reservation not refreshed when a load is promoted | 5 failed |
| Reservation dropped (instead of refreshed) when a load is promoted | 5 failed |
| Reservation not released when a request finishes or is aborted | 4 failed |
| Reservation not released when the request is scheduled | 3 failed |
| Promoted load not kept in the sum until the end of its step | 1 failed (random sequences with speculative decoding) |
| Total memoised and recomputed over all parked requests after each change | 4 failed (all counted-work tests) |
| Per-request values cached, but added up with `sum(dict.values())` on every admission | **16 passed** (see limits) |

## Not verified / known limits

- **A loop in native code is not seen.** The counters see Python function
  calls and bytecode instructions. A solution that caches each parked
  request's reservation but still adds all of them up on every admission with
  one built-in call (`sum(d.values())`) passes, although one admission is
  then still proportional to the number parked (with a constant several
  hundred times smaller than in the starting code). Catching it would need a
  wall-clock measurement, which this task avoids on purpose. The instruction
  forbids it in words only.
- **HiSparse is not exercised.** The reference keeps summing on demand when
  `kv_cache_config.hisparse_host_num_blocks` is set; the instruction states
  the requirement, no test covers it (it needs the HiSparse cache layout).
  A solution that caches for HiSparse too would pass.
- Only `schedule()` is measured. A solution that recomputes the total once
  per step outside `schedule()` (for example in `update_from_output`) passes;
  that is still a real improvement (once per step instead of once per
  admission) and its decisions are checked like any other.
- Counts are compared with margins, not exactly. Across processes the burst
  count differed by 13 calls out of 385 000 (set iteration order);
  `run_tests.sh` fixes `PYTHONHASHSEED=0`.
- `tests/baseline_scheduler.py` imports the rest of `vllm` from the patched
  repository. A patch that also changes other modules (for example the KV
  cache manager) changes the baseline's behaviour in the same way. The
  decision tests then still compare the two schedulers, and the fixed
  scenarios still assert absolute outcomes.
- The decision comparison is as good as its event generator: one KV cache
  group, FCFS policy, no prefix caching, no preemption forced, no streaming
  sessions, no encoder inputs.
- `sys.monitoring` needs Python 3.12 or newer (the image has 3.12).
- Not run with a real connector, a real model or a GPU.
- Setup depends on the project's wheel server still offering a pre-built
  wheel that matches this commit.
