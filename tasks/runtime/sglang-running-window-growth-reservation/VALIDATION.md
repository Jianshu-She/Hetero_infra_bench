# Validation record: sglang-running-window-growth-reservation

Result: **validated = yes**. Inside the task image the hidden check fails on
the starting code (reward 0) and passes with the reference patch (reward 1,
three runs out of three). Observed on 2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/51682, merged 2026-12-06.
- `fix_commit` 3c273067904b46626aad4284ce52f59c2948812f (squash commit),
  `base_commit` = its only parent 58859cd81a40909faa7fdf85aa1ac00dbbb32d3b.
- The change touches three source files (the reference patch, +88 / -10):
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/mem_cache/kv/alloc/demand.py`,
  `python/sglang/srt/mem_cache/prefill_budget.py`, and one test file
  (`test/registered/unit/mem_cache/test_prefill_memory_budget.py`, +190 / -2),
  which is left out of the patch.
- AI assistance: not declared. The commit message is the subject line only, no
  trailers; a pattern search for claude, copilot, cursor, codex, gpt, gemini,
  devin, agent, bot, "generated with" finds nothing. Undeclared help cannot be
  excluded.
- Review on record (from the candidates file, not re-checked here): comments
  from two collaborators, no approval.

## What the fault is

At the start of every admission pass (one round of deciding which waiting
requests may start), the scheduler sets aside the rows that already-running
requests will still generate, but only in the main pool. A running request
also keeps adding rows to each sliding-window pool (a pool for layers that
only look at the last N tokens; old rows are freed in batches, with a lag).
Nothing was set aside there, so a new request could be admitted into room a
running request needed a few steps later.

## Environment actually used

- Linux x86-64; no GPU used.
- Scratch check: Python 3.12 virtual environment made with `uv`,
  `uv pip install torch==2.14.1 sglang==1.0.0 pytest`. Release 1.0.0 (tagged
  2026-11-30, six days before the base commit) is installed only for its
  dependencies; `torch==2.14.1` is the version the base commit pins. The code
  under test is the checkout (`PYTHONPATH=<repo>/python`).
- Image: built by `harness/build_image.sh` from `environment/image.env`
  (same package list). Image size 10.27 GB (`.sqsh`).
- `environment/setup.sh` mirrors the scratch steps; the script itself was not
  run from an empty directory (the same commands were run by hand).

## Commands run and results

```
RUN_ROOT=/scratch/harness_run bash harness/build_image.sh tasks/runtime/sglang-running-window-growth-reservation
bash harness/score.sh <task_dir> val-base-<task_id> /dev/null
bash harness/score.sh <task_dir> val-ref-<task_id>  <task_dir>/solution/reference.patch    # three times
```

| Run | Exit code | Reward | pytest summary |
|---|---|---|---|
| starting code (empty patch) | 1 | 0 | 10 failed, 7 passed, 9 subtests passed |
| reference patch, run 1 | 0 | 1 | 7 passed, 19 subtests passed |
| reference patch, run 2 | 0 | 1 | 7 passed, 19 subtests passed |
| reference patch, run 3 | 0 | 1 | 7 passed, 19 subtests passed |

pytest counts every failed sub-case as a failure. In terms of the 7 test
functions: on the starting code 3 fail and 4 pass; with the reference all 7
pass. The failures on the starting code are assertion failures about
behaviour (a request admitted that must be refused; 0 rows reserved where 12,
17, ... are needed), not import errors. Logs:
`results/validation/val-base-<task_id>/` and `val-ref-<task_id>/`.

One check takes about 35 seconds in the container, nearly all of it importing
the package. There are no timing assertions and no randomness.

## The hidden tests and how they differ from the upstream tests

One file, `tests/test_running_window_reservation.py`, 7 test functions. The
source change added two tests and a helper class to an existing 700-line test
module; those were extracted and rewritten as follows.

1. **No new name is used.** The upstream second test calls the method the
   reference adds on the budget object. Here every test goes through
   `PrefillAdder` (the object the scheduler builds per pass) and reads
   `adder.memory_budget.window_offsets`, an attribute that exists on the
   starting code. The instruction names this as the place where the
   reservation must be visible. The running request in that test is a real
   `Req` (upstream used a bare namespace), so a solution may read any of the
   request's normal fields.
2. **Admission test** (upstream: one running request, refuse at 72 rows,
   admit at 76). Kept the refusal at 72, added a second scenario with three
   running requests (refuse at 128 and 136), and moved the "must admit" sizes
   up to 84 / 96 (one running) and 168 / 176 (three running). Reason: 76 is
   exactly the reference's threshold, one page above the starting code's; a
   correct solution that reserves slightly more would fail there. The sizes
   were measured: starting code admits from 72 / 128; the reference from
   76 / 144; the reference plus 4 pages per request from 84 / 168; a
   reservation of only 8 rows per request still refuses at 72 / 136.
3. **Simulation test** (upstream: one scenario, tolerance 2 pages). A request
   decodes step by step, rows are freed by the scheduler's real code, and at
   every step the reservation must be at least the number of rows the request
   really still adds to each window and at most 4 pages more. Five scenarios
   instead of one (different window sizes, batch sizes of retirement 1 / 5 /
   8 / 16, and one decode shorter than the windows). The tolerance was widened
   from 2 to 4 pages because the reference itself sits exactly at +2 in
   several steps, which would leave another correct solution no room; the
   instruction states the 4-page limit. The retirement rule is not patched in
   this test: it comes from the real configuration plus the environment
   setting for the batch size (the test asserts the rule has the expected
   value first).
4. **Guards that already pass on the starting code**: nothing is reserved
   when the earlier requests are not in the running batch; the count for
   mixed decode tokens is unchanged; a pool without windows still admits and
   refuses as before with a running batch (this last one is an existing
   upstream test, copied unchanged).
5. The rest of the upstream module (15 unrelated tests) is not included.

A detail that cost time and is handled in the file: the tests replace the
function that describes the retirement rule in three modules. If one of those
modules is imported for the first time while another replacement is active,
it keeps the replaced function for the rest of the process. The file imports
all three up front.

## Checks against trivial or shortcut solutions

Run in the scratch checkout, same environment, same test file.

| Variant | Result (test functions) |
|---|---|
| No change | 3 fail, 4 pass |
| Reserve a fixed worst case per running request and window (window + retirement batch + lag + one page, capped by remaining output), ignoring what the request already holds | 1 fails (simulation, 4 of 5 scenarios), 6 pass. The admission tests alone would accept this. |
| Reference without the "nothing credited before the first decode step" rule | 1 fails (simulation, all 5 scenarios) |
| Reference crediting prompt rows owned by the prefix tree | 1 fails (simulation, all 5 scenarios) |
| Reference crediting no held rows at all | 1 fails (simulation, 4 of 5 scenarios) |
| Reference | 7 pass |

Reasoned, not run: refusing everything while a request runs fails the "still
admits" test; reserving nothing fails three tests.

The repository's own tests for this area
(`test/registered/unit/mem_cache/test_prefill_memory_budget.py`, 14 tests, and
`test/registered/unit/mem_cache/kv/test_request_demand.py`, 15 tests) pass
with the reference in the scratch environment. They are not part of the
hidden check.

## Not verified / limits

- **No independent second solution was written.** Fairness to other correct
  solutions rests on the widened margins above and on the variants in the
  table, not on a second full implementation.
- The simulation scenarios all use pages of one row. With larger pages the
  test's own model of "rows the request occupies" did not match the real
  allocation closely enough (one trial with pages of 4 rows showed the
  reference 3 rows below the modelled need), so those scenarios were left
  out. Page rounding is covered only by the admission test (pages of 4).
- The tree cache and allocator in the tests are small stand-ins. A solution
  that calls a method on them that the starting code does not call would fail
  with an attribute error. The instruction says so and lists what is
  available.
- A solution that gets the retirement rule through a new import of its own
  (a fresh `from ... import window_retirement` in a new module) would not see
  the admission tests' replacement of that function. The instruction tells
  the agent to use the budget's existing `retirement` attribute.
- Speculative decoding, state (Mamba) pools, the ROCm retirement mode and the
  mixed-chunk double count mentioned in the reference's comments are not
  exercised.
- Real serving under load (the situation the fault shows up in) was not run;
  the check is CPU-only with a few dozen rows.
- The environment is release 1.0.0's dependency set, not an install of the
  base commit itself.
