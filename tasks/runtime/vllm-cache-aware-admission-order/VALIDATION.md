# Validation record: vllm-cache-aware-admission-order

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used. Container runtime:
Enroot (Docker is not usable on this machine).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/54625
  "[Core] Add cache-aware admission ordering", merged 2026-11-04.
- `fix_commit` 2a777ce26e8315fa503ac5e88b595235d1c2b928 (squash commit),
  `base_commit` 586d2f7324bf2d0da2cfd666c7628b6212673b13 (its only parent).
- Non-test change: 4 files, +113 / -0 lines (`vllm/config/scheduler.py`,
  `vllm/engine/arg_utils.py`, `vllm/v1/core/kv_cache_manager.py`,
  `vllm/v1/core/sched/scheduler.py`). `solution/reference.patch` is
  `git diff base fix -- vllm` (the two files under `tests/` left out, nothing
  else edited).
- AI assistance: declared. The squash commit carries `Co-authored-by: Cursor
  Agent`, `Co-authored-by: Claude Opus 5 (1M context)` and `Co-authored-by:
  vllm-agent` (read in a local clone).
- Review: one approval, by a contributor from the author's company; no
  maintainer approval in the review list. This is taken from
  `docs/candidates/vllm_runtime.md` and was not checked again (the GitHub API
  was not used).

## Environment

`environment/setup.sh` and `environment/image.env`, same recipe as the other
vLLM tasks: clone at `base_commit`, Python 3.12 virtual environment,
`VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`.
Installed in the working area: `vllm 0.33.0rc1.dev753+g586d2f732`,
`torch 2.14.0+cu130`.

Image: built with `harness/build_image.sh`; `vllm-cache-aware-admission-order.sqsh`
is 9.62 GB (9,619,374,080 bytes).

The first build attempt failed in the last step (`enroot export`) with
`find: ... /opt/task/repo/.git/objects/NN: No such file or directory`. The
image content had been built and checked (`image ok`) before that. The likely
cause is the background clean-up that git starts by itself after the large
first commit, which deletes object folders while the export is listing them;
the machine was busy with other builds at the time. The build was repeated
unchanged and succeeded. The harness was not edited. (A possible harness fix:
run `git gc` in the foreground, or set `gc.auto=0`, before the export.)

**Answer leak check.** The package is installed in editable mode, so the
Python code that runs is the checkout at `base_commit`; the pre-built wheel
only supplies compiled parts. Checked in a container made from the
built image: `grep -rl cache_aware_admission /opt` (the environment and the
repository) finds no file, so neither the installed package nor the checkout
contains the new option. Installed version in the image:
`0.33.0rc1.dev753+g586d2f732.precompiled`.

## The check

`tests/run_tests.sh` runs `tests/test_cache_aware_admission.py` (18 test
functions, 29 cases) with pytest, from the test directory. Helpers are in
`tests/sched_helpers.py`. The script sets `VLLM_TARGET_DEVICE=cpu`, hides
GPUs, puts the Hugging Face libraries in offline mode with an empty cache,
and first asserts that the imported `vllm` is the checkout.

No network, no weights, no tokenizer: the scheduler is built on a 22-line
model description (`config.json`, the public configuration values of
`facebook/opt-125m`) that the helper writes to a temporary folder. Nothing is
timed, and nothing in the tests depends on the wall clock (arrival times are
set by a counter).

All cases observe the scheduler from outside: configure through
`SchedulerConfig`, `add_request`, `schedule()`, `update_from_output()`,
`finish_requests()`; then read `scheduled_new_reqs` (who was admitted, in
which order), `num_scheduled_tokens` (how much each has to compute), the
number of free blocks and the prefix cache statistics.

| Test | What it checks | On starting code |
|---|---|---|
| `test_default_configuration_admits_in_arrival_order` | option off: arrival order, prefix cache still works | passes |
| `test_default_configuration_lets_a_cold_request_evict_a_cached_prefix` | option off: the problem exists (control for the protection test) | passes |
| `test_new_options_have_documented_defaults_and_bounds` | defaults 0 and 0.5; negative window, threshold outside 0..1 rejected | fails |
| `test_new_options_are_command_line_arguments` | both flags parse, defaults, values reach `create_engine_config().scheduler_config` | fails |
| `test_cached_prefix_is_admitted_first` | cold, warm -> warm, cold | fails |
| `test_single_free_slot_goes_to_the_cached_request` | one running slot: warm gets it; the cold ones keep arrival order | fails |
| `test_deeper_cached_prefix_first_and_arrival_order_between_equals` | 32 cached tokens before 16 before 0; ties in arrival order | fails |
| `test_only_the_first_n_waiting_requests_are_considered` (6 window sizes) | window boundary | fails |
| `test_usage_threshold_with_a_busy_cache` (5 thresholds) | usage about 0.65: applied for 0, 0.5 and default, not for 0.9 and 1.0 | fails |
| `test_usage_threshold_with_an_almost_empty_cache` (3 thresholds) | usage about 0: applied only for 0.0; default is 0.5 | fails |
| `test_cached_prefix_is_protected_from_eviction` | 4 usable blocks: warm goes first and computes 16 tokens only | fails |
| `test_blocked_request_keeps_its_place_and_nothing_moves_past_it` | queue cold, blocked, warm, tail -> later admission order blocked, cold, tail | fails |
| `test_blocked_request_at_the_head_is_not_overtaken_for_good` | blocked request at the head is still first once it is ready | fails |
| `test_blocked_requests_count_towards_the_window` | blocked entries count towards N | fails |
| `test_looking_at_the_queue_changes_nothing` | a request looked at but not admitted holds no blocks, is not in the statistics, and still finds its prefix later | fails |
| `test_priority_policy_ignores_the_option` | priority order unchanged | fails |
| `test_option_without_prefix_caching_is_harmless` | arrival order, no reuse | fails |
| `test_option_works_with_a_state_space_model_cache` | Mamba cache spec: no failure, arrival order | fails |

On the starting code every failing case fails with the same error, raised by
the configuration class: `ValidationError ... cache_aware_admission_window:
Unexpected keyword argument` (in the two option tests: `AttributeError:
... has no attribute 'cache_aware_admission_window'`). That is the right reason for an "implement" task:
the option does not exist. A change that only adds the two fields and the
flags still fails 15 cases (see "Partial solutions" below).

## Results in the image

Commands (as in README "Run it yourself"):

```
bash harness/build_image.sh tasks/runtime/vllm-cache-aware-admission-order
bash harness/score.sh tasks/runtime/vllm-cache-aware-admission-order val-base-vllm-cache-aware-admission-order /dev/null
bash harness/score.sh tasks/runtime/vllm-cache-aware-admission-order val-ref-vllm-cache-aware-admission-order \
     tasks/runtime/vllm-cache-aware-admission-order/solution/reference.patch      # three times
```

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base, score-113902 | none (starting code) | 27 failed, 2 passed in 34.85s | 0 |
| val-ref, score-113957 | reference | 29 passed in 33.95s | 1 |
| val-ref, score-114053 | reference | 29 passed in 33.10s | 1 |
| val-ref, score-114151 | reference | 29 passed in 35.78s | 1 |
| val-alt, score-114246 | second solution (below) | 29 passed in 33.24s | 1 |

Logs: `results/validation/val-base-vllm-cache-aware-admission-order/`,
`val-ref-...` and `val-alt-...` (one
`score-HHMMSS/` folder per run; scratch paths replaced by `/scratch`).

The same counts were seen in the working area before the image was built
(starting code 27 failed / 2 passed; reference 29 passed; about 16 s per run).

### The pull request's own tests

For reference, in the working area: `tests/v1/core/test_scheduler.py -k
cache_aware_admission` at `fix_commit` gives `9 passed` (7 test functions).
These tests need the `facebook/opt-125m` configuration from the network and
were run with network access; the hidden tests do not.

## How the hidden tests differ from the pull request's tests

The pull request's tests were not used unchanged. Three of the seven call
names that only the reference has (`scheduler._reorder_waiting_by_cached_prefix()`,
`scheduler.cache_aware_window`, `kv_cache_manager.get_num_cached_tokens()`),
and all of them use the repository's test helpers, which download a model
configuration.

- Kept, same scenario, now through `schedule()` only: cached prefix first;
  protection from eviction with a 5-block cache (and its control with the
  option off); window limit; threshold; Mamba cache; priority policy and
  prefix caching off.
- Rewritten: "blocked and started requests keep their place". Upstream calls
  the private reorder method and reads the queue. Here the queue order is read
  from the order of later admissions with one running slot. The blocked state
  is a request waiting for a grammar (status set by hand while queued, as
  upstream does with another blocked status).
- Rewritten: "priority / no prefix caching". Upstream asserts a private
  attribute is 0; here the admission order is checked.
- Rewritten: "Mamba". Upstream asserts the new probe method returns 0; here
  two scheduling rounds run without failure.
- Added: defaults, bounds and command line flags; ordering by depth of the
  cached prefix and arrival order between equals; six window sizes; the
  default threshold 0.5 from both sides (busy cache and empty cache); blocked
  entries count towards the window; no side effects of looking (free blocks,
  statistics, prefix still usable); one-slot case.
- Dropped: the "already partly computed request keeps its place" half of the
  upstream test. Upstream produces that state by writing
  `num_computed_tokens = 16` into a queued request, which the scheduler cannot
  then admit, and the starting code never puts such a request in this queue.
  The instruction still states the rule; it is not checked.

## A second, independent solution

Written for this validation (not from upstream): no new method on the cache
manager; the scheduler uses the existing `get_computed_blocks` lookup as the
probe, computes usage from the block pool, and rewrites the first N queue
positions in place by index. It applies only when the queue is the
first-come-first-served queue.

Result: `29 passed` in the working area, and reward 1 in the image (run id
`val-alt-vllm-cache-aware-admission-order`; the scored patch is kept with the
logs. It contains a switch used only to produce the partial variants below;
the scored run used the complete variant)..

## Partial solutions (all must fail; working area)

| Variant | Result | Failing cases |
|---|---|---|
| Only the two options and flags, no change to admission | 15 failed, 14 passed | all ordering cases, protection, blocked, side-effect test |
| Reorder but ignore the usage threshold | 4 failed, 25 passed | the 0.9 / 1.0 busy cases, the 0.5 / default empty cases |
| Reorder the whole queue, ignoring the window | 5 failed, 24 passed | four window sizes, "blocked count towards the window" |
| Stable sort of the whole window, blocked requests shifted like cold ones | 1 failed, 28 passed | "blocked keeps its place" |
| Ignore request state (blocked requests take part) | 1 failed, 28 passed | "blocked keeps its place" |
| Cached / not cached only (no ordering by depth) | 1 failed, 28 passed | "deeper cached prefix first" |

Switching the feature off is the first row. There is no parameter value that
makes the tests pass: the tests set the options themselves, and several cases
need opposite outcomes for different values.

## Not verified / known limits

- The rule "a request that is already partly computed does not take part" is
  stated but not checked (see above). Preempted requests are not exercised.
- Only the synchronous `Scheduler` is driven, not `AsyncScheduler`; no KV
  connector, no speculative decoding, no `prefill_schedule_interval` (the
  reference skips the reordering in steps where new prefills are deferred;
  this is not in the instruction and not checked).
- Exactly-equal usage and threshold is checked only at 0.0 (rule applies).
- The "nothing moves across a blocked request" rule is checked by one case
  only (two of the partial solutions fail only that case).
- The instruction states the ordering rule in full (window, who takes part,
  order, threshold). This is needed for an "implement" task with one right
  answer per scenario; what is left to the agent is finding where admission
  happens, how to ask the cache without side effects, and how to rearrange the
  queue types.
- Not run with a model or a GPU. Whether the option improves throughput in a
  real deployment was not measured.
- Setup depends on the project's wheel server still offering a pre-built
  wheel that matches this commit.
