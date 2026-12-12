# Validation record: vllm-queue-admission-limits

Result: **validated = yes**. Inside the task image the hidden check gives
reward 0 on the unchanged starting code and reward 1 on the reference patch
(three runs, all the same).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used. Containers were run
with Enroot (Docker is not usable on this machine).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/49445
  "[Core] Add `max_num_queued_reqs` and `max_num_queued_tokens` for queue size
  management", merged 2026-08-31.
- `fix_commit` dafbef15a1c879c64ebb99427917e4ca8d5bca1e (squash commit),
  `base_commit` 76ff0cdff2defded8d912d550299c902ff33cdca (its only parent;
  checked with `git log`).
- Non-test change: 15 files, +225 / -34 lines. `solution/reference.patch` is
  `git diff base fix -- vllm` (the three changed test files left out, nothing
  edited).
- People and review, taken from the candidates list and not re-checked on the
  pull request page (to stay off the rate-limited GitHub API): author
  NickLucche (project member, merged it himself), approved by chaunceyjiang.
  The commit message carries one human `Signed-off-by` line and no model
  co-author line; AI assistance is not declared.

## What the environment is

`environment/image.env` and `environment/setup.sh` are the example task's
files with this task's base commit:

1. clone vLLM, check out `base_commit`;
2. Python 3.12 virtual environment (`uv`);
3. `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`
   (Python source from the checkout, compiled parts from the project's
   pre-built wheel).

Installed in the working copy: `vllm 0.28.1rc1.dev158+g76ff0cdff`,
`torch 2.13.0+cu130`, `pytest 9.2.0`. The same three steps were typed by hand
in a scratch directory; `setup.sh` itself was not run as a script. The image
was built by `harness/build_image.sh`, which performs the same steps.

Image: `vllm-queue-admission-limits.sqsh`, 8.33 GB (8,333,074,432 bytes).

## The check

`tests/run_tests.sh` runs 80 tests in three files with pytest, from the test
directory, with a 60-second limit per test:

| File | Tests | What it drives |
|---|---|---|
| `test_admission_engine.py` | 32 | the real `AsyncLLM.add_request`, `generate`, `abort`, `check_admission` and the real `OutputProcessor`; only the engine process and tokenization are small stand-ins (`_helpers.py`) |
| `test_admission_http.py` | 31 | the real `/v1/chat/completions` and `/v1/completions` routes, the real endpoint classes and the server's real exception handlers, through FastAPI's in-process test client; the engine client and prompt rendering are stand-ins |
| `test_admission_config.py` | 17 | `SchedulerConfig` fields and the command-line parser |

No model, no tokenizer file, no network: `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` are set, and the run inside the image passed with
them. `VLLM_TARGET_DEVICE=cpu` is set because vLLM cannot build its
command-line parser in a container without GPU libraries otherwise (found
when the first run in the image failed; the instruction tells the agent).

### Results inside the image (harness/score.sh)

```
RUN_ROOT=<fast disk> bash harness/build_image.sh tasks/serving/vllm-queue-admission-limits
bash harness/score.sh tasks/serving/vllm-queue-admission-limits val-base-vllm-queue-admission-limits /dev/null
bash harness/score.sh tasks/serving/vllm-queue-admission-limits val-ref-vllm-queue-admission-limits  tasks/serving/vllm-queue-admission-limits/solution/reference.patch   # 3 times
```

| Run | Result | Reward |
|---|---|---|
| starting code (empty patch) | 65 failed, 15 passed (11.1 s) | 0 |
| reference patch, run 1 | 80 passed (10.6 s) | 1 |
| reference patch, run 2 | 80 passed (10.7 s) | 1 |
| reference patch, run 3 | 80 passed (10.5 s) | 1 |

Logs: `results/validation/val-base-vllm-queue-admission-limits/` and
`results/validation/val-ref-vllm-queue-admission-limits/`.

The same numbers were seen outside the image in the scratch working copy
(reference: 80 passed, three times before the last small edits to the tests
and once after; starting code: 65 failed, 15 passed).

### Why the tests fail on the starting code

- Tests that set a limit fail with "SchedulerConfig does not accept
  ['max_num_queued_reqs']" (the option does not exist), or "vllm.exceptions.
  QueueOverflowError does not exist". The error classes are looked up inside
  each test, not imported at the top of the file, so the files still load.
- HTTP tests fail on the status: the server answers 200 where 503 is
  required.
- Command-line tests fail with "unrecognized arguments".

The 15 tests that pass on the starting code guard existing behaviour: no
limit set (requests admitted, finished, aborted, `generate` delivers output),
normal and streaming HTTP answers, 404 for an unknown model, the mapping of
other errors, existing command-line options.

### The pull request's own tests

`tests/v1/engine/test_admission_control.py` as it is in `fix_commit`, run in a
directory of its own: on the reference source `45 passed`; on the starting
source `1 error` (it cannot be imported: the exception classes are missing).

## How the hidden tests differ from the pull request's tests

The pull request's tests were not used as they are. Most of them replace the
`OutputProcessor` by a mock with a method `get_num_queued_tokens`, set a
private attribute `scheduler_config` on the engine client, and call the
private `_add_request`; a correct solution that keeps its counters elsewhere
would fail them, and on the starting code they fail at import.

- Kept as scenarios: every admission case of the pull request (under the
  limit, at the limit, `n` at the boundary, limit 0, both limits, request
  limit reported first, pooling request = one place, concurrent admission,
  503 mapping, config defaults and validation, refusal before a chat response
  starts for `stream` true and false).
- Changed: the engine scenarios now go through the public `add_request` /
  `generate` / `abort` with a real `OutputProcessor`; load is created by
  really submitting requests and by feeding engine outputs to
  `process_outputs`, so no counter name is assumed. The limits are given as a
  real `SchedulerConfig`, reachable both as `vllm_config.scheduler_config`
  and as `scheduler_config`.
- Changed: the chat test of the pull request used the repository's test
  helpers, which load the gpt2 tokenizer from the network, and only checked
  that an exception leaves `create_chat_completion`. Here the request goes
  through the real route and exception handlers and the HTTP status and body
  are checked, for chat and for completions, with rendering replaced by a
  stand-in.
- Added: the place is free again after finish and after abort; a refused
  request with `n > 1` leaves nothing registered; prompts leave the token
  count at the first output; the new request's own prompt is not counted;
  concurrent requests that still need tokenizing; `generate()` raises the
  refusal itself; a request for `n` results needs `n` places at the HTTP
  level; unknown model stays 404 on a full server; `EngineClient` default
  accepts everything; command-line options including the short notation.
- Dropped: the pull request's tests of `human_readable_int` (an existing
  helper, unchanged by the pull request) and the checks of message wording
  beyond "says to try again".

Interface the tests rely on, all stated in `instruction.md`: the two config
field names and command-line options, the three exception classes with
`message` / `http_status`, `check_admission(n=1, request_id=None)` on
`EngineClient` and `AsyncLLM`, the list of attributes set on the
`AsyncLLM` built with `__new__`, and that endpoints call
`engine_client.check_admission(n)`.

## Check against trivial or partial solutions

Each was applied on top of the reference in the scratch copy and the check
run once; the source was restored afterwards.

| Variant | Result |
|---|---|
| empty change | 65 failed, 15 passed |
| `AsyncLLM.check_admission` returns at once (feature off) | 22 failed, 58 passed (38 s) |
| engine part only, endpoints never ask | 14 failed, 66 passed |
| limit checked only on entry to `add_request`, before tokenization | 1 failed, 79 passed (`test_concurrent_requests_that_still_need_tokenizing`) |
| token count includes prompts that already produced output | 2 failed, 78 passed |
| `n` parts checked one by one (a refused request leaves parts registered) | 3 failed, 77 passed |

## Not verified / known limits

- Not run with a real engine process, model or GPU, and not with a real HTTP
  server process (the in-process test client is used).
- Only the chat-completions and completions endpoints are exercised. The
  reference also changes the responses, token-in / token-out, speech-to-text,
  generative-scoring and batch-chat endpoints; a solution that forgets those
  still passes.
- The step from the command line to `SchedulerConfig`
  (`EngineArgs.create_engine_config`) is not exercised, because building an
  `EngineArgs` object looks the default model up on the Hugging Face hub. The
  tests check the parser result and the `EngineArgs` field defaults only.
- Requests with streaming input (sessions that send further chunks under the
  same id) are not exercised; the reference exempts an already registered
  request from the check.
- The concurrency tests cover single-result requests. For `n > 1` the
  reference checks on entry to `add_request`, which is not safe against
  simultaneous arrivals during tokenization (the pull request leaves a TODO
  for it); the tests do not require more than the reference does.
- The `AsyncLLM` object is built without its constructor and with a fixed
  list of attributes. The instruction lists them, including
  `scheduler_config`, which is a mild hint about where the reference keeps the
  limits.
- The instruction fixes details that a designer could choose differently
  (`>=` for the token limit, own prompt not counted, request limit reported
  first, 503 for both). They are the reference's choices and the tests check
  them, so the instruction states them outright.
- The one test that separates "check on entry" from "check next to the
  registration" depends on the stand-in tokenizer yielding to other tasks
  three times; it is deterministic (no clock), and passed in every run.
- A wrong solution that admits a request it should refuse makes three tests
  wait 10 s each before failing; the whole check then takes about 40 s.
- Setup depends on the project's wheel server still offering a pre-built
  wheel for this commit.
