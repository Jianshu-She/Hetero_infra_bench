# Validation record: sglang-lora-drainer-starvation

Result: **validated = yes**. The check fails on the starting code and passes
with the reference patch. Both results were observed on 2026-12-12, first in a
plain checkout plus virtual environment and then inside the task image through
`harness/score.sh` (reference patch scored three times).

## Source

- Change: https://github.com/sgl-project/sglang/pull/46500, "[Feat] LoRA:
  revamp LoRADrainer for better performance", merged 2026-10-29.
- `fix_commit` 259f0131c926c31a82afa165e2079e37e8f1f998, `base_commit` = its
  only parent 3a3a8611a45f5a81fd07ffa6b0ed3ba33e7a4db9.
- The change touches seven files. The reference patch holds the three under
  `python/`: `srt/lora/lora_drainer.py` (rewritten, 247 changed lines),
  `srt/managers/scheduler.py` (12 lines: the call into the drainer) and
  `srt/arg_groups/fields/lora.py` (help text of one option). Left out: two
  documentation pages, the new unit test file
  `test/registered/unit/lora/test_lora_drainer.py` (+172) and the edit to
  `test/registered/lora/test_lora_drainer.py`, which starts a server with a
  model on a GPU.
- AI assistance: the fix commit message (read with git) is a subject line and
  one co-author trailer naming a person. No model or coding agent is named.
  The pull request page was not opened. This rules out *declared* assistance
  only.
- Review: per the candidates file, approved by one collaborator. Not
  re-checked here.

## Environment actually used

- Linux x86-64; no GPU was used.
- Python 3.12 virtual environment made with `uv`;
  `uv pip install "sglang==0.5.23" blake3 pytest` (the same package list as
  the other SGLang tasks of this period). The release is installed only for
  its dependencies; the code under test is the checkout
  (`PYTHONPATH=<repo>/python`).
- Resulting PyTorch version: 2.14.1+cu130.
- `environment/setup.sh` was run once from an empty directory (1 min 9 s with
  a warm download cache); the check then gave the "starting code" result below.

Answer leak check: the tag `v0.5.23` is an ancestor of the base commit (211
commits earlier), so the installed release predates the fix. In the built
image, both `/opt/venv/.../site-packages/sglang/srt/lora/lora_drainer.py` and
`/opt/task/repo/python/sglang/srt/lora/lora_drainer.py` were read out of the
image file and searched for `pinned_loras`, `anchor_req` and `is_retracted`
(strings only the fix has in that file): 0 matches in each; both are the
191-line starting version. The installed `scheduler.py` has 0 matches for
`pinned_loras`.

## Results

Plain checkout (`WORK_DIR=<scratch> bash tests/run_tests.sh`):

| State | Result | Exit code |
|---|---|---|
| starting code | 27 failed, 7 passed | 1 |
| reference patch, run 1 | 34 passed | 0 |
| reference patch, run 2 | 34 passed | 0 |
| reference patch, run 3 | 34 passed | 0 |

Inside the image (`harness/score.sh`, records in
`results/validation/val-base-sglang-lora-drainer-starvation/` and
`val-ref-sglang-lora-drainer-starvation/`, one `score-HHMMSS/` folder per run):

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base | none | 27 failed, 7 passed | 0 |
| val-ref, 1 | reference.patch | 34 passed | 1 |
| val-ref, 2 | reference.patch | 34 passed | 1 |
| val-ref, 3 | reference.patch | 34 passed | 1 |

One check takes about 20 seconds, nearly all of it importing the package.
Image size: 10.87 GB (`.sqsh`).

On the starting code, 23 tests fail on an assertion about behaviour (wrong
adapter drained, drain not ended, request wrongly accepted). The other 4 fail
with `TypeError: update_draining_state() got an unexpected keyword argument
'pinned_loras'`; that argument is new, it is stated in the instruction, and
there is no way to test pinned adapters without it. No test fails at import.
The 7 tests that pass on the starting code guard behaviour that must be kept
(a starving adapter causes a drain; no drain below the threshold or while a
slot is free; a drain ends when the drained adapter leaves; the base model can
be drained).

## The hidden tests and how they differ from the upstream tests

`tests/test_lora_drainer_behaviour.py`, 20 test functions, 34 cases. It is a
rewrite of the upstream unit test file (9 tests), not a copy. Differences:

- **No private names.** The upstream pairing test reads
  `drainer.drained_adapter_to_drain[...].starving_adapter`, an attribute only
  the reference has. Here the pairing is observed through `can_schedule`:
  after two drains start, the requests of one starving adapter are withdrawn
  and only its partner may be released. This runs for both starving adapters
  and for several orders of the waiting and running lists (12 cases).
- **Real requests, real clock.** Upstream uses stand-in objects with six
  fields and replaces `time.monotonic` by a constant. Here the requests are
  real `Req` objects, so a solution may read any request field, and no clock
  is patched: starving requests entered the queue 1000 s or 2000 s ago, others
  0 to 1 s ago, and the threshold is 30 s. A solution that reads another
  monotonic clock (for example `time.perf_counter`, which the scheduler itself
  uses to stamp the queue entry time) still passes on Linux.
- **One upstream assertion dropped.** Upstream checks that `can_schedule`
  refuses requests right after the limiting request finished or was retracted,
  *before* the next `update_draining_state`. That fixes when the state is
  read, which is a design choice; here the same situation is checked after the
  next update. The same holds for the token limit after the limiting request
  generated more tokens.
- **Added cases**: the base model as the drained side; a finished request must
  not decide which adapter leaves soonest; an adapter's "tokens left" is taken
  from its longest request and counts tokens already generated; a new drain
  can start after one ended; with a pinned adapter in the batch and two
  starving adapters, only the unpinned one is drained; a starving pinned
  adapter drains nobody; `pinned_loras` may be omitted, `None` or empty.

Upstream cases kept in substance: exact token limit (100 accepted, 101 not);
nothing accepted once the limiting request stopped; drain ends when the
starving adapter got a slot or has nothing waiting; an adapter in the batch
does not drain others; the base model can trigger a drain; idle and running
pinned adapters; finished requests hold no slot.

For reference, the upstream unit test file itself was also run unchanged in
the scratch environment: 9 passed on the reference.

## Second correct solution and shortcut solutions

All run in the scratch checkout with the same test file; the second solution
was also scored in the image.

| Variant | Result |
|---|---|
| Second solution written by us from the instruction only: state keyed by the starving adapter, a plain class instead of the reference's struct, candidates sorted once per call | 34 passed (image: reward 1). On the upstream test file it fails 1 of 9, the test that reads the private attribute, which shows why that test was rewritten. |
| Starting code with the 20% tolerance set to 0 and `pinned_loras` accepted but ignored | 24 failed, 10 passed |
| Reference with `can_schedule` always returning `True` (feature off) | 28 failed, 6 passed |
| Reference, but the limiting request is chosen again on every update | 2 failed, 32 passed |
| Reference, but a drain ends only when the drained adapter leaves the batch | 15 failed, 19 passed |
| Reference, but the pinned set is ignored | 3 failed, 31 passed |

## What the instruction reveals

The six defects of the current drainer as symptoms, the rules for when a
drain starts and ends, the pairing order, the token limit and the "limiting
request" rule, the new keyword argument `pinned_loras`, and what the scheduler
must pass. It does not name data structures or the reference's helper names.
The rules are stated fairly completely because the tests cannot be fair to
other solutions otherwise (for example, whether the limit follows one fixed
request or the adapter's current longest request is a choice the project
made, and the tests check it). This makes the task more a careful
implementation of a stated specification than a design exercise.

## Not verified

- **The scheduler change is not tested.** The 12 changed lines in
  `scheduler.py` sit inside `get_new_batch_prefill`, which needs a full
  scheduler with a model. A solution that rewrites only `lora_drainer.py`
  passes. The instruction asks for the scheduler change and says the tests do
  not exercise it.
- The help text change is not checked.
- The GPU server test of the source change (batch results with the drainer on
  equal results without LoRA batching) was not run.
- Ties (two adapters with the same tokens left, two starving adapters with the
  same wait) are not tested; the instruction leaves them open.
- Whether `can_schedule` reflects a request that stopped since the last
  update (see the dropped upstream assertion above).
- The exact dependency versions of the base commit; the environment is that
  of release 0.5.23.
