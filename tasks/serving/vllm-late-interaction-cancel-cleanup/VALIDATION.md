# Validation record: vllm-late-interaction-cancel-cleanup

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used
(`CUDA_VISIBLE_DEVICES=""`). Containers: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/56617
  "[Bugfix][Pooling] Release cached queries when Flash scoring is cancelled",
  merged 2026-11-19 (commit date 2026-11-20 +0800).
- `fix_commit` d33bfeef40edb158ddae320038737ee7923ad66f (squash commit),
  `base_commit` d2da27eb2defb88377636fba83d9a41ad35bf44d (its only parent;
  checked with `git rev-parse fix^`).
- Non-test change: 2 files, +79 / -12 lines
  (`vllm/entrypoints/pooling/scoring/serving.py`,
  `vllm/entrypoints/pooling/base/serving.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (the test file is
  left out, nothing else edited).
- AI assistance: declared. The commit message has the trailer
  `Co-authored-by: Codex <noreply@openai.com>`; commit author is
  `shaohuaxi`. Review (changes requested, then approved, by taneem-ibrahim;
  merged by yewentao256) is taken from `docs/candidates/vllm_serving.md` and
  was not checked again on the pull request page.

## What the environment is

`environment/image.env` / `environment/setup.sh`: clone at `base_commit`,
Python 3.12 virtual environment, `VLLM_USE_PRECOMPILED=1 uv pip install -e .
pytest pytest-asyncio pytest-timeout tblib` (Python source from the checkout,
compiled parts from the project's pre-built wheel). Installed in the scratch
copy: `vllm 0.34.0rc1.dev948+gd2da27eb2.precompiled`, `torch 2.14.0`,
`pytest 9.2.0`, `pytest-asyncio 1.5.0`, `pytest-timeout 2.4.0`.

Image: built with `harness/build_image.sh`, 9.73 GB
(`images/vllm-late-interaction-cancel-cleanup.sqsh`, 9,728,815,104 bytes).

## The check

`tests/run_tests.sh` runs `tests/test_late_interaction_cleanup.py` (19 tests)
with pytest from the test directory, GPUs hidden. It first asserts that the
imported `vllm` is the checkout. Exit code 0 = all tests pass.

The tests call the real handler `ServingScores.flash_late_interaction()` and
replace only the engine by an in-memory stand-in with three calls (`encode`,
`abort`, `collective_rpc`), plus three unrelated steps of the handler
(`_init_ctx`, `_preprocessing`, `_postprocessing_async`). The stand-in keeps
track of: requests still running in the engine, result streams still working,
and the cached queries. It records what was still open each time `abort` or
the cache release is called, and can block or fail either call. No model
weights, no tokenizer, no network, no child process.

| Test (parameters) | Starting code | What it checks |
|---|---|---|
| scores_are_returned_in_document_order (1x3, 2x2, 1x1) | pass | normal operation; documents finish in reverse order |
| single_failed_request_is_cleaned_up (query, doc) | pass | abort and release happen, release after documents stopped |
| cleanup_error_does_not_replace_the_request_error (abort, release) | pass | caller sees the request's error; release attempted after a failed abort |
| failure_stops_the_other_streams_before_abort (query, doc) | fail | one request fails while two others are pending: no stream may still be working when abort is called |
| cancellation_stops_streams_then_aborts_and_releases (query, doc) | fail | same ordering when the handler is cancelled |
| repeated_cancellation_does_not_interrupt_cleanup (abort, release) | fail | cancelled again while cleanup is blocked: handler keeps waiting, cleanup completes, ends cancelled |
| cancellation_during_cleanup_after_a_request_error (abort, release) | fail | cleanup started by an error, then cancelled: cleanup completes, ends cancelled |
| stalled_cleanup_does_not_block_the_handler_for_ever (abort, release) | fail | engine never answers: handler returns the request's error after the time limit; release still attempted when abort stalled |
| stalled_cleanup_has_one_time_limit_under_repeated_cancellation (abort, release) | fail | cancelled every 10 ms: wait is neither cut short nor extended |

### Results inside the image (`harness/score.sh`)

```
val-base-vllm-late-interaction-cancel-cleanup  (empty patch)       exit 1  reward 0   12 failed, 7 passed in 37.28s
val-ref-vllm-late-interaction-cancel-cleanup   (reference.patch)   exit 0  reward 1   19 passed in 17.48s
val-ref-vllm-late-interaction-cancel-cleanup   (reference.patch)   exit 0  reward 1   19 passed in 18.70s
val-ref-vllm-late-interaction-cancel-cleanup   (reference.patch)   exit 0  reward 1   19 passed in 16.96s
```

Logs: `results/validation/val-base-vllm-late-interaction-cancel-cleanup/` and
`results/validation/val-ref-vllm-late-interaction-cancel-cleanup/`.

Typical failures on the starting code (all are assertion failures about
behaviour; there is no import error):

```
AssertionError: abort was called while result streams were still open: {'late-interaction-...-doc-0', 'late-interaction-...-doc-2'}
AssertionError: handler returned before cleanup finished
AssertionError: engine requests still running: {'late-interaction-...-doc-1'}
AssertionError: cached queries not released: {'late-interaction-...-query-0': 2}
AssertionError: handler still waiting for cleanup long after the time limit
AssertionError: cancellation ended the wait for cleanup after 0.000s
```

Outside the image (scratch clone + virtual environment), same test file:
starting code `12 failed, 7 passed` (28-32 s), reference `19 passed` three
times (9.8-10.1 s).

### Timing

Two tests set the cleanup time limit to 0.3 s / 0.5 s and use a real clock.
Upper limits are 10 s (a correct solution needs the time limit itself, 0.3 to
0.5 s); the one lower limit is 0.2 s for a wait that should last 0.5 s. No
test depends on how fast the machine is beyond that. On the starting code two
tests run into the 10 s limit, which is why that run takes longer.

### The pull request's own tests

`tests/entrypoints/pooling/scoring/test_late_interaction_serving.py` as in
`fix_commit` (10 tests): `10 passed` on the fix, `7 failed, 3 passed` on the
starting code.

## How the hidden tests differ from the pull request's tests

The pull request's 4 new tests (7 with parameters) were not used as they are,
because they depend on names only the reference has:

- two of them call the private helper `_await_late_interaction_cleanup`
  directly, and on the starting code they fail because that name does not
  exist;
- one replaces `_prepare_generators` with a version that returns a list of
  streams, which is the reference's new internal contract;
- one replaces the two stage methods and looks at private fields of the
  worker-side cache object; one asserts what is logged.

The hidden tests keep the same four scenarios (a failed request with others
pending; repeated cancellation while abort or release is blocked; a stalled
cleanup with and without repeated cancellation; cancellation during a cleanup
that an error started) but drive all of them through the public handler with
a stand-in engine, so both stages run the real code. Assertions are on
outcomes only: what the handler raises, whether engine requests and cached
queries are gone, what was still open when `abort` was called, how long the
handler waited. The only name from the reference that is used is the constant
`_LATE_INTERACTION_CLEANUP_TIMEOUT_SECONDS`, and the instruction states it.
The log assertion was dropped. Added: the three groups of tests that pass on
the starting code (normal operation and existing cleanup behaviour), the
"release still attempted when abort stalls" check, the cancellation ordering
test, and the query-stage variants.

## Check against other solutions

Run in the scratch clone, source restored with `git checkout` after each:

- **A different correct solution** (written for this check, one file only,
  different helper names, `asyncio.wait_for` + `asyncio.shield`, no change to
  `base/serving.py`, time limit split between abort and release):
  `19 passed`. So the tests do not require the reference's structure.
- **Only `asyncio.shield` around the cleanup**: `10 failed, 9 passed`.
- **Only `asyncio.wait_for(cleanup, limit)`**: `10 failed, 9 passed` (run
  before two assertions were tightened; not repeated afterwards).
- **Start the cleanup and do not wait for it**: `9 failed, 10 passed`.
- **Empty change**: `12 failed, 7 passed`.
- The tests call the handler directly, so there is no switch that turns the
  feature off, and the stand-in engine checks real state (running requests,
  cache content), so a stub that returns early cannot pass.

## Not verified / known limits

- No real engine, model or HTTP server. The race the pull request describes
  (a request reaching the engine after the abort) is represented by the rule
  "no stream may still be working when abort is called", not reproduced with
  a real engine.
- The instruction states the required behaviour in detail (order of stop /
  abort / release, cancellation deferred, one time limit, name and value of
  the constant). This is needed for a hidden check that any correct solution
  passes, but it tells the agent what to build; what remains is finding out
  why the existing code does not do it and writing correct asyncio code.
- "The handler waits about one time limit" is checked loosely (finished
  within 10 s with a 0.3-0.5 s limit), so a solution with two or three
  consecutive limits also passes.
- The tests build the object with `object.__new__` and set a fixed list of
  attributes (listed in the instruction). A correct fix that needs a new
  attribute created in `__init__` would fail.
- Other pooling endpoints that share `base/serving.py` are not exercised by
  the hidden tests (the reference changes the return value of
  `_prepare_generators` there). A solution that breaks them would still pass.
- Setup depends on the project's wheel server still offering a pre-built
  wheel for this commit.
- The scoring containers had network access; the tests do not use it
  (`HF_HUB_OFFLINE=1` is set, nothing is downloaded), but a run with the
  network switched off was not done.
