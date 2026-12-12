# Validation record: sglang-spf-shared-prefix-dedupe-order

Result: **validated = yes**. The check fails on the starting code and passes
with the reference patch. Both results were observed on 2026-12-12, first in a
plain checkout plus virtual environment and then inside the task image through
`harness/score.sh` (reference patch scored three times).

## Source

- Change: https://github.com/sgl-project/sglang/pull/46022, "[Fix] scheduler:
  Dedupe shared prefixes in shortest-first order under SPF", merged 2026-11-16.
- `fix_commit` 0e8c25511701f7303e8d9a29c2d4d5a35a5ab7cc, `base_commit` = its
  only parent 0bf51f9d0b49c0f1e6e4e0e08ff770cc88f7a50b.
- The change touches two files: `python/sglang/srt/managers/schedule_policy.py`
  (75 changed lines, the reference patch) and the unit test file
  `test/registered/unit/managers/test_schedule_policy.py` (+12, one new test).
- AI assistance: the fix commit message (read with git) is a subject line
  only, with no co-author trailer and no mention of a model or coding agent.
  The pull request page was not opened. This rules out *declared* assistance
  only.
- Review: per the candidates file, comments from one collaborator and no
  approval on record. Not re-checked here.

## Environment actually used

- Linux x86-64; no GPU was used.
- Python 3.12 virtual environment made with `uv`;
  `uv pip install "sglang==0.5.23" blake3 pytest`.
  0.5.23 (tagged 2026-10-29) is the nearest release before the base commit. It
  is installed only for its dependencies; `blake3` is added because the base
  commit imports it and 0.5.23 did not depend on it yet (without it,
  `import sglang.srt.managers.schedule_policy` fails with
  `ModuleNotFoundError: No module named 'blake3'`). The code under test is the
  checkout (`PYTHONPATH=<repo>/python`). The installed release is older than
  the fix, so the answer is not in `site-packages`.
- Resulting PyTorch version: 2.14.1+cu130.
- As a sanity check of the environment, the project's own
  `test_schedule_policy.py` at the base commit was run in it: 14 passed.

## Results

Plain checkout (`WORK_DIR=<scratch> bash tests/run_tests.sh`):

| State | Result | Exit code |
|---|---|---|
| starting code | 8 failed, 5 passed | 1 |
| reference patch, run 1 | 13 passed | 0 |
| reference patch, run 2 | 13 passed | 0 |
| reference patch, run 3 | 13 passed | 0 |

Inside the image (`harness/score.sh`, logs in
`results/validation/val-base-<task_id>/` and `val-ref-<task_id>/`):

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base | none | 8 failed, 5 passed | 0 |
| val-ref, 1 | reference.patch | 13 passed | 1 |
| val-ref, 2 | reference.patch | 13 passed | 1 |
| val-ref, 3 | reference.patch | 13 passed | 1 |

One check takes about 10 seconds of test time (mostly imports), about 30
seconds in a new container. Image size: 10.85 GB (`.sqsh`).

The 8 failures on the starting code are all assertion failures on the returned
order (for example `['long', 'other', 'short'] != ['short', 'other', 'long']`);
none is an import error or a missing name.

## The hidden tests and how they differ from upstream

Upstream added one test method to an existing `unittest` class. Our file
`tests/test_spf_shared_prefix_order.py` is standalone (pytest functions, no
dependency on `sglang.test` helpers) and has 13 tests. All of them call only
`SchedulePolicy.calc_priority` and compare the order of request ids.

Fail on the starting code, pass with the reference (8):

1. the upstream scenario, same token lists and same expected order;
2. a group of three plus an unrelated request (held ones ordered by length);
3. the shortest request in the middle of the queue;
4. two groups in one queue, each with its own shortest;
5. groups are per `extra_key` (the shortest of key A runs, key B is untouched);
6. three calls in a row give the same order;
7. requests that agree on far more than 32 tokens;
8. five requests with 6000-token prompts: correct order, and afterwards
   `policy.waiting_queue_radix_tree.total_size() <= 32 * 5`. This is the only
   test that looks at something other than the returned order. The attribute
   exists on the starting code under that name and the instruction states the
   bound. A solution that keeps nothing in that tree also passes.

Already pass on the starting code; they guard existing behaviour (5):

9. a group already in shortest-first order is unchanged;
10. requests agreeing on 31 tokens are not grouped;
11. identical prompts shorter than 32 tokens are never held;
12. two requests continuing a 128-token prefix that is in the cache are not
    held (and their `prefix_len` is 128);
13. under `"lpm"` the first request of a group in queue order still goes ahead.

## Checks that the tests do not depend on the reference implementation

Two other changes were applied to the starting code in the scratch checkout:

- An independent rewrite that does not use the scratch tree at all (a set of
  `(first 32 tokens, extra_key, cache_salt)` tuples, candidates sorted by the
  policy's rank and arrival time): **13 passed**.
- A stub that never holds any request (switching the feature off):
  **4 failed, 9 passed**.

## What is not covered

- Ties in prefill work inside a group (reference: the earlier in the queue
  goes ahead). Not tested, because a solution that breaks ties by arrival time
  is equally reasonable.
- A non-zero aging factor, non-default thresholds, `cache_salt`, the
  `SGLANG_RADIX_FORCE_MISS` switch, and requests with retracted output tokens.
- Policies other than shortest-prefill-first and `lpm` (for example `hrrn`).
- No end-to-end server run: the check is at the level of the scheduling
  policy object, as upstream's test is.
- An ordering-only fix that still stores whole prompts fails test 8 only. That
  requirement is in the instruction (point 4); it is part of the upstream
  change but has no visible effect on the returned order.
- `environment/setup.sh` was not run from an empty directory as a script; the
  same commands were run by hand in the scratch directory, and the image
  build uses the same package list.
