# Validation record: vllm-same-step-unmaterialized-block-hit

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 (9 of 17 tests fail) and the reference patch scores 1 (17 of 17
pass, three runs in a row).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used. Container runtime:
Enroot (Docker is not available here).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/69899
  "[Bugfix][Core] Track unmaterialized blocks in BlockPool to prevent
  same-step CoW hazards", merged 2026-12-10.
- `fix_commit` fa947c1c8b03e7d182e608f6bd21179052520fa3 (squash commit),
  `base_commit` 7d183981fead779192df8adab38af2e967500be4 (its only parent;
  checked with `git log -1 --format=%P`).
- Non-test change: 4 files, +111 / -35 lines (`vllm/v1/core/block_pool.py`,
  `kv_cache_coordinator.py`, `kv_cache_manager.py`,
  `single_type_kv_cache_manager.py`). `solution/reference.patch` is
  `git diff base fix -- vllm` (the two changed test files are left out,
  nothing else edited).
- AI assistance: declared. The commit message has
  `Co-authored-by: Antigravity <noreply@google.com>`.
- Review: "approved by cjackal (contributor)" is taken from
  `docs/candidates/vllm_runtime.md`. The pull request page was not fetched
  again for this record.

## What the environment is

`environment/image.env` for the image (built by `harness/build_image.sh`), and
`environment/setup.sh` for the same thing without a container: clone at
`base_commit`, Python 3.12 virtual environment, then
`VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`
(the project's "Python-only development" route: Python source from the
checkout, compiled parts from the project's pre-built wheel).

Installed in the working copy used for development of this task:
`vllm 0.35.0rc1.dev732+g7d183981f`, `torch 2.14.0+cu130`, `pytest 9.2.0`,
Python 3.12.9, uv 0.12.23.

Image: `vllm-same-step-unmaterialized-block-hit.sqsh`, 9.86 GB (9,863,372,800 bytes).

## The check

`tests/run_tests.sh` runs `tests/test_same_step_block_hits.py` (17 test cases
from 9 test functions) with pytest from the test directory, GPUs hidden. It
first asserts that the imported `vllm` is the repository under test. No
network, no model files, no tokenizer or configuration download: the tests
build a `KVCacheManager` directly from a `KVCacheConfig` (one full-attention
group, one Mamba group with prefix caching) and requests from plain token
lists. Run time about 7 s (15 s in the container, mostly imports).

The tests call only methods that exist in the starting code:
`get_computed_blocks`, `allocate_slots`, `take_kv_cache_block_copies`,
`take_mamba_prefill_checkpoints`, `new_step_starts`, `free`, `evict_blocks`,
`get_blocks` on the manager, `get_cached_block` and `free_blocks` on the pool.
They never ask the engine which blocks it considers empty. Instead a small
class in the test file (`Steps`) keeps its own record: every block that first
appears in a request's block table in the current step other than as a cache
hit, and every target of a copy scheduled in the current step, counts as
"filled in this step". Two rules are checked on every admission:

- rule A: no copy scheduled in a step reads a block filled in this step;
- rule B: no request is admitted with a Mamba-state hit that ends on a block
  filled in this step.

| Test | Starting code | Reference |
|---|---|---|
| `test_second_request_copies_from_the_block_filled_in_an_earlier_step` (4 layouts) | fail (chained copy, rule A) | pass |
| `test_no_copy_from_a_block_first_filled_in_this_step` (4 layouts) | fail (copy from an empty block, rule A) | pass |
| `test_duplicate_blocks_cached_in_this_step_do_not_hold_back_an_old_hit` | fail (request held back) | pass |
| `test_running_request_does_not_hold_back_hits_on_its_filled_partial_block` | pass | pass |
| `test_siblings_of_a_state_filled_in_an_earlier_step_are_all_admitted` | pass | pass |
| `test_mamba_state_filled_in_this_step_is_not_used_in_this_step` | pass | pass |
| `test_partial_state_moved_by_its_owner_is_not_used_in_the_move_step` | pass | pass |
| `test_partial_hit_on_filled_blocks_is_admitted_and_copied` (3 values of `dcp_world_size`) | pass | pass |
| `test_full_block_hit_on_attention_blocks_of_this_step_is_still_shared` | pass | pass |

The eight cases that pass on the starting code guard existing behaviour: the
Mamba protection must stay, requests must not be held back without need, and
partial hits must keep working.

### Commands and observed results (in the image, with the harness)

```
export RUN_ROOT=/scratch/harness_run
bash harness/build_image.sh tasks/runtime/vllm-same-step-unmaterialized-block-hit
bash harness/score.sh tasks/runtime/vllm-same-step-unmaterialized-block-hit val-base-vllm-same-step-unmaterialized-block-hit /dev/null
bash harness/score.sh tasks/runtime/vllm-same-step-unmaterialized-block-hit val-ref-vllm-same-step-unmaterialized-block-hit \
     tasks/runtime/vllm-same-step-unmaterialized-block-hit/solution/reference.patch      # three times
```

```
{"task":"vllm-same-step-unmaterialized-block-hit","run":"val-base-vllm-same-step-unmaterialized-block-hit","exit_code":1,"reward":0,"summary":"9 failed, 8 passed in 15.59s"}
{"task":"vllm-same-step-unmaterialized-block-hit","run":"val-ref-vllm-same-step-unmaterialized-block-hit","exit_code":0,"reward":1,"summary":"17 passed in 14.09s"}
{"task":"vllm-same-step-unmaterialized-block-hit","run":"val-ref-vllm-same-step-unmaterialized-block-hit","exit_code":0,"reward":1,"summary":"17 passed in 14.27s"}
{"task":"vllm-same-step-unmaterialized-block-hit","run":"val-ref-vllm-same-step-unmaterialized-block-hit","exit_code":0,"reward":1,"summary":"17 passed in 14.06s"}
```

Logs: `results/validation/val-base-vllm-same-step-unmaterialized-block-hit/`
and `results/validation/val-ref-vllm-same-step-unmaterialized-block-hit/`.

Typical failure on the starting code (the reason is the wrong behaviour, not
a missing name):

```
AssertionError: rule A: a copy scheduled in this step reads block 2, which is only filled in this step (copies so far: [(1, 2), (3, 5), (2, 8)])
```

Before the image was built, the same file was run in a plain checkout
(`environment/setup.sh` steps): 9 failed / 8 passed on the starting code,
17 passed with the reference patch.

## How the hidden tests differ from the pull request's tests

The pull request added four tests to
`tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py` and edited one
line in `tests/v1/core/test_prefix_caching.py`. On the starting code three of
the four fail and one passes (checked by running them standalone).

- All four scenarios are kept, rewritten as standalone tests (the upstream
  file imports helpers from other test modules and from the scheduler).
- Assertions that pin the reference's choice of block in the lookup result
  (`cb2.blocks[0] == b1`, `cb2.blocks[0] == [b3]`) and the shared-prefix
  boundary value (`spb2 == 7168`) are replaced by rules A and B and by checks
  on the list of scheduled copies (which block is read, which is written).
- In the "only an empty block exists" scenario the upstream test requires a
  deferral and then retries with the old lookup result. The hidden test
  accepts either a deferral followed by admission in the next step after a new
  lookup (what the scheduler does), or admission in the same step as long as
  no copy reads the empty block. With the reference the deferral path is
  taken (checked).
- The two main scenarios run on four block layouts (context parallelism 8, 4,
  2 and none) instead of one, so that a solution keyed to one set of numbers
  does not pass.
- Added guard tests, adapted from tests that already exist in the repository:
  Mamba deferral in the same step, the moved partial entry, siblings of an
  older state all admitted, partial hit with copies on filled blocks. One new
  guard: whole full-attention blocks are still shared without a copy.
- Nothing in the hidden tests uses a name the reference introduces
  (`is_block_unmaterialized`, `has_unmaterialized_hit`, the `materialized=`
  argument, the pool-level `new_step_starts`).

## Check against trivial solutions

Run on the starting code in the plain checkout:

| Change | Result |
|---|---|
| Nothing (starting code) | 9 failed, 8 passed |
| Refuse (defer) every request whose hit ends inside a block | 14 failed, 3 passed |
| Remove the existing Mamba protection (fixes the "held back" case only) | 10 failed, 7 passed |

Switching partial hits off or rounding every hit down to a block boundary
fails the tests that require a given hit length and a copy from the filled
block.

## Not verified / known limits

- The check is on bookkeeping only (which blocks are handed out and which
  copies are scheduled). No forward pass runs, so "the output is wrong" is not
  observed directly; the rules above stand in for it.
- The test's record of "filled in this step" does not see Mamba checkpoint
  blocks that are not in a request's block table, so rule B is weaker for
  those. A partly filled block whose cached prefix grows in the current step
  (the reference marks it too) is not covered by a separate test.
- `BlockPool.reset_prefix_cache` clearing the reference's new record, and the
  reference's new assertion inside the copy helper, are not exercised.
- The scheduler itself is not run; requests are driven through
  `KVCacheManager` as the repository's own unit tests do.
- The agent was not run on this task; the difficulty estimate is a judgement.
- The repository's own test
  `tests/v1/core/test_prefix_caching.py::test_mamba_sync_external_hit_fits_its_prediction`
  reaches into an attribute that the reference removes; the instruction tells
  the agent it may update such a test. Edits under `tests/` are dropped by the
  harness anyway.
