# Validation record: vllm-streaming-session-abort-zombies

Result: **validated = yes**. Inside the task image, the unchanged starting
code scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64. Container runtime: Enroot. No GPU was
used (`CUDA_VISIBLE_DEVICES=""`).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/58942, merged
  2026-10-15.
- `fix_commit` 146350155321de06d178f50a5d5fff7afaad0128 (squash commit),
  `base_commit` 766c837bd535160dd52f8c3cc61f8a1782c847d4 (its only parent;
  checked with `git rev-parse fix^`).
- Non-test change: 3 files, +42 / -11 lines (`vllm/v1/engine/async_llm.py`,
  `core_client.py`, `output_processor.py`). `solution/reference.patch` is
  `git diff base fix -- vllm` (test files left out, nothing else edited).
- AI assistance and review are taken from the candidates file
  (`docs/candidates/vllm_serving.md`): assistance declared in the pull request
  description; approved and merged by maintainer njhill. The pull request
  page itself was not fetched again for this record. The commit message lists
  two sign-offs and two co-authors and no model trailer (seen in `git log`).

## What the environment is

`environment/image.env` for the harness image, `environment/setup.sh` for the
same thing without a container:

1. clone https://github.com/vllm-project/vllm, check out `base_commit`;
2. Python 3.12 virtual environment made with `uv`;
3. `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`
   (Python source from the checkout, compiled parts from the project's
   pre-built wheel; nothing is compiled).

Installed in the working area: `vllm 0.32.0rc1.dev222+g766c837bd`,
`torch 2.14.0+cu130`, `pytest 9.2.0`, `pytest-asyncio 1.5.0`.

The image was built with `harness/build_image.sh` (9.66 GB `.sqsh`); the build
ended with `image ok: /opt/task/repo/vllm/__init__.py`. `setup.sh` itself is
the example task's script with the commit changed; its steps were run by hand
in the working area, the script as a file was not run start to finish.

## The check

`tests/run_tests.sh` runs two test files (52 tests) with pytest from the test
directory, GPUs hidden, `HF_HUB_OFFLINE=1`. It first asserts that the imported
`vllm` is the checkout. No network, no model or tokenizer file, no engine
process.

- `tests/test_streaming_session_end.py` (44 tests)
  - `OutputProcessor` alone: `stop`/`length` on an open session keeps it open
    (8 tests, pass on the starting code); `abort`/`error` ends it (4); the
    same reasons on an ordinary request (2, pass on the starting code).
  - `AsyncLLM.generate()` with an async generator as input, using the real
    output processor and the real output-handler loop, against a stand-in
    engine (`tests/_helpers.py`). The stand-in keeps a set of live sessions
    with the engine's rules: a request for an unknown id starts a session, a
    non-resumable request for a live session ends it, an abort removes it.
    Every scenario ends with the same two assertions: the output processor
    tracks nothing, and the stand-in engine holds no live session. Scenarios:
    normal session (2 tests) and caller cancels (2), both pass on the starting
    code; engine ends the session while the input is idle (4); a chunk goes
    out before the frontend reads the engine's report (12: two finish
    reasons x three shapes of the remaining input x send suspends or not);
    a chunk is ready just after the frontend read the report (12); a second
    session is not disturbed (2).
- `tests/test_lb_client_session_abort.py` (8 tests): `DPLBAsyncMPClient` is
  built by its own constructor with the parent constructor replaced, and
  `_send_input` replaced by a recorder that models three replicas. Driven
  through `add_request_async`, `process_engine_outputs`,
  `abort_requests_async`. Five tests describe behaviour that already works
  (ordinary aborts go to one replica only, nothing is sent for finished or
  unknown ordinary requests, session affinity, abort of a running session,
  chunk sent after the client knew the session ended); three fail on the
  starting code (session restarted by a chunk in flight cannot be aborted).

### Results inside the image (harness/score.sh)

```
RUN_ROOT=<run root> bash harness/build_image.sh tasks/serving/vllm-streaming-session-abort-zombies
bash harness/score.sh tasks/serving/vllm-streaming-session-abort-zombies val-base-vllm-streaming-session-abort-zombies /dev/null
bash harness/score.sh tasks/serving/vllm-streaming-session-abort-zombies val-ref-vllm-streaming-session-abort-zombies  tasks/serving/vllm-streaming-session-abort-zombies/solution/reference.patch   (3 times)
```

| Run | Result | reward |
|---|---|---|
| starting code (empty patch) | 37 failed, 15 passed in 163.18s | 0 |
| reference patch, run 1 | 52 passed in 14.23s | 1 |
| reference patch, run 2 | 52 passed in 14.30s | 1 |
| reference patch, run 3 | 52 passed in 14.19s | 1 |

Logs: `results/validation/val-base-vllm-streaming-session-abort-zombies/` and
`results/validation/val-ref-vllm-streaming-session-abort-zombies/`
(`output.log`, `result.json`; for the reference these are from the first of
the three runs, and `result_repeats.json` holds the result lines of runs 2 and 3).

Before that, in the working area (same commit, same packages, no container):
starting code `37 failed, 15 passed in 163.91s`; reference `52 passed` three
times (20.3 to 20.7 s).

On the starting code the 37 failures are assertion failures, not import
errors or pytest timeouts. Typical messages:
`finish_reason=abort on a streaming-input session was reported with
finished=False, so the caller keeps waiting`;
`generate() did not finish after the engine ended the session`;
`the session is still alive on an engine after it was aborted`.
The starting-code run is slow (about 3 minutes) because 30 tests each wait
the full 5 seconds for a `generate()` that never returns. The tests wait on
conditions, with 5 seconds as an upper bound only; a correct solution never
gets near it (whole run 14 s).

## How the hidden tests differ from the pull request's tests

The pull request added five tests (parametrised) to three existing modules.
None is used unchanged.

- `test_output_processor.py` (chunk boundary on `stop`; `abort`/`error` is
  terminal): kept as scenarios. Dropped the assertion that the request id is
  in `reqs_to_abort` (that is the reference's way of telling the engine;
  whether the engine ends up clean is checked end to end instead) and the
  look into `request_states[...]` internals. Added `length`, the no-queued-
  chunk case, "late output is ignored", and ordinary requests.
- `test_async_llm_streaming.py` (input task stops once the session is gone):
  the upstream test replaces the output processor by a mock and steers
  `has_request()`, which is exactly the call the reference adds. Replaced by
  the end-to-end scenarios above, which state the result (nothing left in
  frontend or engine) and not the mechanism.
- `test_engine_core_client.py` (abort goes to all engines): the upstream test
  cannot run here at all (the module skips without CUDA and loads a gated
  tokenizer at import), builds the client with `object.__new__`, sets the
  reference's private `streaming_reqs` set by hand and asserts the exact list
  sent to each engine, including that every engine gets the abort. Replaced
  by a replica model and the assertion "no replica still holds the session",
  plus "ordinary aborts go only to their own replica".

## Check against partial, trivial and alternative solutions

Run in the working area; the source was restored with `git checkout` after
each (status clean).

| Variant | Result |
|---|---|
| Empty change | 37 failed, 15 passed |
| Reference without its `async_llm.py` part | 16 failed, 36 passed |
| Reference without its `core_client.py` part | 3 failed, 49 passed |
| Reference, but the output processor does not ask for an engine abort when a session ends | 8 failed, 44 passed |
| Alternative client fix (different design: the client keeps remembering the replica of an open session, abort goes to that one replica; no broadcast), rest as reference | client tests 8 of 8 passed |
| Alternative frontend fix (different design: the output processor cancels the input task when the session ends, `async_llm.py` unchanged), rest as reference | frontend tests 44 of 44 passed |

So each of the three parts of the reference is needed, and two solutions
built differently from the reference pass. "Send every abort to every
replica" was also tried on the client: 3 of the 8 client tests fail. Turning the feature off cannot pass: the
normal-session test needs streaming input to work.

## Not verified / known limits

- No real engine process, model or GPU. The engine's behaviour (a chunk for
  an unknown id starts a session) is modelled by the stand-in, following the
  pull request's description; it was not confirmed against a running engine.
- The frontend tests build `AsyncLLM` with `__new__` and a fixed list of
  attributes, and the client tests replace the parent constructor and
  `_send_input`. A correct fix that needs a new attribute on `AsyncLLM`, new
  state set up in a parent class of the client, or a send path that bypasses
  `_send_input` would fail. The instruction states all three, which narrows
  the solution space and is a mild hint about where the change goes.
- Which task the event loop wakes first is set by call order
  (`gate.set()` before or after the engine's report). This is how asyncio
  schedules ready callbacks today; both orders are tested and the reference
  passes both, so a change in that order would not make the check wrong, but
  one of the two tests could stop producing the race it is named after.
- The upstream test also asserts that a session whose final request was
  already sent is *not* aborted on every replica, and that the client's
  bookkeeping set is empty afterwards. Neither is checked here (the first is
  an optimisation, the second a private attribute), so a solution that leaks
  a little bookkeeping per session in the client would pass.
- The instruction names the three places and the three symptoms. That makes
  the task easier than finding the cause from "the session hangs" alone; it
  was needed so that the hidden tests' interface is stated.
- Setup depends on the project's wheel server still offering a pre-built
  wheel for this commit.
