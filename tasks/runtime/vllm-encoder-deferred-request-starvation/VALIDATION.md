# Validation record: vllm-encoder-deferred-request-starvation

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used
(`CUDA_VISIBLE_DEVICES=""`, `VLLM_TARGET_DEVICE=cpu`). Containers: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/67385
  "[Bugfix][Scheduler] Don't let later image requests overtake a request
  deferred for encoder limits", merged 2026-11-19.
- `fix_commit` cdb3593068fc338ac0fbe1e96dd4eacafc2eb141 (squash commit),
  `base_commit` fab6445e755c82fce10cba833e372436a7ea3629 (its only parent).
- Non-test change: 1 file, +60 / -0 lines (`vllm/v1/core/sched/scheduler.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (the two test
  files of the commit left out, nothing else edited).
- AI assistance: not declared. Checked in a local clone: the commit trailers
  name the author (sign-off and co-author line) and the merge bot only.
- Review: approved by a maintainer according to
  `docs/candidates/vllm_runtime.md`. Not looked up again here (no GitHub API
  calls were made).
- The project changed this area again the same day (pull request 68799,
  commit 12924016eb): it removed the mechanism of this fix and instead gives
  encoder cache space back when a step is scheduled. Both designs cure the
  symptom, so the hidden tests assert only what gets scheduled and when. That
  later commit was used here as a second, independent solution (see below).

## What the environment is

`environment/setup.sh` (without a container) and `environment/image.env`
(image built by `harness/build_image.sh`) do the same thing: clone the
project, check out `base_commit`, create a Python 3.12 environment with `uv`,
and run `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio
pytest-timeout tblib` (Python source from the checkout, compiled parts from
the project's pre-built wheel). Installed: `vllm 0.34.0rc1.dev958+gfab6445e7`,
`torch 2.14.0+cu130`.

Image: `vllm-encoder-deferred-request-starvation.sqsh`, 9.79 GB
(9,785,446,400 bytes).

## The check

`tests/run_tests.sh` runs `tests/test_encoder_deferral.py` (24 tests) with
pytest from the test directory, 120-second limit per test. It asserts first
that the imported `vllm` is the checkout. Exit code 0 = all tests pass.

The tests build a real `Scheduler` / `AsyncScheduler` for an image + text
model and drive it only through `add_request()`, `schedule()`,
`update_from_output()` and `has_requests()`. They read only
`SchedulerOutput.num_scheduled_tokens` and `.scheduled_encoder_inputs`.

No network, no weights, no tokenizer:

- The model is a directory with one file, `tests/tiny_llava/config.json`
  (written by hand in the LLaVA-1.5 layout, 28 lines). Nothing is downloaded;
  `run_tests.sh` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and points
  `HF_HOME` at an empty temporary directory.
- One fake: the constructor of `vllm.multimodal.encoder_budget.MultiModalBudget`
  is replaced. The real one builds the model's image processor and tokenizer
  (hub files) only to learn the largest number of tokens one image takes. The
  replacement is given that number (576) and computes the encoder budget and
  the encoder cache size with the same repository function
  (`compute_mm_encoder_budget`) as the real class. The instruction tells the
  agent about this.
- `VLLM_TARGET_DEVICE=cpu` makes the result the same with or without GPUs in
  the machine (without it, vLLM picks the CUDA platform on a GPU host and
  finds no platform in a GPU-less container). For the CPU, vLLM's
  configuration code switches asynchronous scheduling off; the helper switches
  it back on in the finished configuration before the scheduler is built, so
  `max_concurrent_batches` is 2. The upstream tests do the same thing (after
  construction). The instruction states this as well.

The 24 tests:

| Group | Tests | On starting code |
|---|---|---|
| Waiting big request is scheduled, whole, within 8 steps while one-image requests keep arriving; later requests are all served afterwards (4 image layouts x 3 arrival rates) | 12 | 9 fail, 3 pass |
| Same with other sizes of arriving requests | 3 | 2 fail, 1 pass |
| Same with `encoder_cache_size=600` set | 1 | fails |
| Two big requests waiting one behind the other | 1 | fails |
| Text-only requests behind a waiting request are scheduled in the next step | 3 | pass |
| A request that can never fit the encoder cache does not block later image requests | 1 | passes |
| Steps not overlapping: big request scheduled at step 1 | 1 | passes |
| Chunked prefill on: big request starts at step 1 and completes | 1 | passes |
| Requests that do not fit the encoder cache together are not put in one step | 1 | passes |

Every step of every test is also checked for: total prompt tokens within
`max_num_batched_tokens`, total encoder tokens within the per-step encoder
limit, no request scheduled for more tokens than its prompt has.

The 4 cases of the first two groups that pass on the starting code are layouts
where the big request happens to fit after a few steps (for example one image
of 700 tokens that starts at position 150). They were kept as extra cases.

### Results in the image (harness/score.sh)

```
bash harness/build_image.sh tasks/runtime/vllm-encoder-deferred-request-starvation
bash harness/score.sh <task_dir> val-base-<task_id> /dev/null
bash harness/score.sh <task_dir> val-ref-<task_id> <task_dir>/solution/reference.patch   # three times
```

| Run | exit code | reward | pytest summary |
|---|---|---|---|
| starting code (empty patch) | 1 | 0 | 13 failed, 11 passed in 37.66s |
| reference patch, run 1 | 0 | 1 | 24 passed in 33.87s |
| reference patch, run 2 | 0 | 1 | 24 passed in 33.87s |
| reference patch, run 3 | 0 | 1 | 24 passed in 34.86s |

Logs: `results/validation/val-base-<task_id>/` and
`results/validation/val-ref-<task_id>/` (`output.log`, `result.json`; the
repeats are `output-repeat2.log` and so on).

Typical failure on the starting code: `AssertionError: 'big' was not
scheduled in 8 steps while later image requests kept being scheduled`. With
the limit raised from 8 to 200 steps (tried once outside the image) the same
13 tests still fail, so the request is starved, not merely slow.

A first scoring attempt, before `VLLM_TARGET_DEVICE=cpu` was added to
`run_tests.sh`, failed all 24 tests in the image for both patches with
"Failed to infer device type". Those runs were discarded; the numbers above
are from the final test files.

The same numbers were seen outside the image (clone + virtual environment as
in `setup.sh`): starting code 13 failed / 11 passed, reference 24 passed (three
runs, 8.4 to 8.9 s each). The tests use no clocks, threads or random numbers.

### A second correct solution

The project's later rework (commit 12924016eb, a different design: no holding
back of later requests) was applied on top of the reference, outside the
image: **24 passed**. An earlier draft of the three text-request tests failed
on it, because they asserted that the waiting request is *not* scheduled in a
given step; they were rewritten to assert only that the text requests are
scheduled and that the waiting request is scheduled by a stated step.

## How the hidden tests differ from the pull request's tests

The pull request added four test functions (10 cases) to
`tests/v1/core/test_scheduler.py`. They were not used as they are:

- They build the scheduler for `llava-hf/llava-1.5-7b-hf`, which downloads
  configuration, tokenizer and image-processor files. Replaced by the local
  configuration file and the one fake described above.
- They assert exact outcomes of the author's mechanism: the step number at
  which the request is scheduled (`(2, 1020)`), an empty step while the
  mechanism holds requests back, and which later requests are held. The
  project's own rework changed those tests the same day. Here the step number
  became a bound (8 steps), and "is held" assertions were dropped.
- Kept as scenarios: starvation under steady arrivals (four images; one image
  at position 0), no overlap, chunked prefill on, text request behind a
  waiting request, the request that can never fit a configured cache.
- Added: more image layouts, arrival rates and sizes (so no fixed answer
  works), a user-set cache size, two waiting requests, the check that later
  requests are all served afterwards, the per-step limit checks, a longer
  run for the never-fits case (12 later requests).
- Dropped: the pull request's test with a mock KV connector about images
  whose placeholder has positions without embeddings (4 cases). It tests
  which requests the mechanism holds, needs the repository's test helpers,
  and has no counterpart after the rework.

## Check against trivial solutions

All tried outside the image, then the source was restored.

| Change | Result |
|---|---|
| Empty change | 13 failed, 11 passed |
| Reference, but holding later image requests behind *any* waiting request (no "can it ever fit" test) | 1 failed (never-fits test), 23 passed |
| Reference, plus holding *every* later request behind a waiting one | 3 failed (text-request tests), 21 passed |
| Starting code with chunked prefill treated as always on | 21 failed, 3 passed |
| Starting code with the encoder cache check switched off | 24 failed |

There is no option or parameter whose value makes the tests pass.

## Not verified / known limits

- Not run with a real model, a GPU or a real engine loop. The overlap of two
  steps is produced by the test calling `schedule()` before
  `update_from_output()`.
- The reference patch has three details no test reaches: images with
  positions that carry no embeddings (`is_embed`), the draft-model look-ahead
  window, and the exclusions for encoder-decoder and encoder-only models. A
  solution that ignores them passes.
- The requirement "a request that can never fit does not block others" is
  taken from the pull request. It already holds on the starting code; the
  test guards against a fix that breaks it.
- The 8-step bound is a choice made here. The reference needs 2 steps, the
  rework 1. A correct but slower design (for example one that lets a request
  wait 10 steps before protecting it) would fail.
- The fake `MultiModalBudget` constructor means a solution that changes how
  the scheduler gets its encoder limits from that class could behave
  differently under the check than in a real server.
- The repository's own scheduler tests need a download (model configuration)
  and, in a GPU-less container, the variables `VLLM_TARGET_DEVICE=cpu
  CUDA_VISIBLE_DEVICES=""`; the instruction gives that command. Checked in the
  image with network: 4 existing encoder tests pass that way.
- Setup depends on the project's wheel server still offering a pre-built
  wheel that matches the base commit.
