# Validation record: vllm-structured-output-reasoning-scan-cost

Result: **validated = yes**. Inside the task image, the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64, Enroot containers, no GPU used.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/55223
  "[Perf] Eliminate full-history reasoning scans for structured outputs",
  merged 2026-09-08.
- `fix_commit` 29f46ac475322cfc14ced890825b9a149ada3608 (squash commit),
  `base_commit` 73f61d12aa5cfa55092bb45b582475b4e2ba20ff (its only parent).
- Non-test change: 4 files, +132 / -42 lines
  (`vllm/v1/structured_output/__init__.py` +71/-42,
  `vllm/parser/engine/parser_engine.py` +39, `vllm/parser/abstract_parser.py`
  +15, `vllm/parser/engine/adapters.py` +7). `solution/reference.patch` is
  `git diff base fix -- vllm` (test files left out, nothing edited).
- AI assistance: not declared. The commit message has two `Signed-off-by`
  lines and one human `Co-authored-by` line (read in a local clone). The pull
  request page was not fetched.
- Review: "approved by yewentao256 (maintainer)" is taken from
  `docs/candidates/vllm_runtime.md`; not re-checked here.

## Environment

`environment/image.env` (used by `harness/build_image.sh`) and
`environment/setup.sh` (the same without a container): the repository at
`base_commit`, Python 3.12, `VLLM_USE_PRECOMPILED=1 uv pip install -e .` plus
`pytest pytest-asyncio pytest-timeout tblib`. Installed:
`vllm 0.28.1rc1.dev553+g73f61d12a.precompiled`, `torch 2.13.0+cu130`. The
project's wheel server still had a pre-built wheel for this September commit.

Image: `vllm-structured-output-reasoning-scan-cost.sqsh`, 8 337 248 256 bytes
(8.3 GB).

Answer-leak check, run inside the built image: `grep -r
find_reasoning_end_offset /opt --include=*.py` (a name only the fix has)
finds nothing, in `/opt/venv` or in `/opt/task/repo`. `/opt/venv` holds no
copy of the vLLM Python source at all (only the `.dist-info` of the editable
install). The repository in the image is a one-commit git repository
("starting state"), without the project history.

## The check

`tests/run_tests.sh` runs `tests/test_reasoning_scan_cost.py` (61 tests, helper
module `tests/so_helpers.py`) with pytest from the test directory, with
`VLLM_TARGET_DEVICE=cpu`, GPUs hidden, and the Hugging Face libraries in
offline mode with an empty cache. One run takes about 10 s of test time.

Nothing is timed. The tests call the three places where the manager looks
for the end of reasoning (`grammar_bitmask` with draft tokens,
`should_advance` with and without `new_token_ids`) and check two things:

- **Results** (39 tests, all pass on the starting code): the return value,
  `reasoning_ended`, `reasoning_end_token_index`, what
  `trim_reasoning_for_advance` returns, every row of the bitmask (the fake
  grammar's mask shows which grammar state a row was filled in), and that the
  grammar is rolled back. They cover the engine-based Qwen3 parser, four small
  parsers of the older kind (single-token, order-sensitive, two-token marker,
  whole-sequence), `-1` padding, drafts rejected after the marker, two
  requests in one batch, a request driven step by step until reasoning ends,
  requests past reasoning, no parser, and `enable_in_reasoning`.
- **Cost** (22 tests, all fail on the starting code): the same scenarios with
  a token history that counts every element read from it (`CountingHistory`;
  `len()` is free). With the engine-based parser one call may read at most
  `4 * w + 8` elements, `w` = number of tokens of the step, for histories of
  40 and of 200 000 tokens; one test also requires the count to be identical
  for 40, 5 000 and 200 000 tokens. The cost tests assert the results too, so
  a fast but wrong answer fails.

No tokenizer is downloaded: the engine parser is built on a stub tokenizer
with a four-entry vocabulary (the same shape as `make_mock_tokenizer` in the
repository's `tests/parser/engine/conftest.py`), the grammar and the backend
are small fakes with the real interface, and the manager is built with
`skip_tokenizer_init`.

### Results in the image (`harness/score.sh`)

| Run | Patch | Result |
|---|---|---|
| `val-base-…/score-113713` | none | reward 0: `22 failed, 39 passed` |
| `val-ref-…/score-113746` | `solution/reference.patch` | reward 1: `61 passed` |
| `val-ref-…/score-113818` | same | reward 1: `61 passed` |
| `val-ref-…/score-113850` | same | reward 1: `61 passed` |
| `val-alt-…/score-113920` | second solution (below) | reward 1: `61 passed` |

Logs: `results/validation/val-{base,ref,alt}-vllm-structured-output-reasoning-scan-cost/`.

Typical failure on the starting code:
`AssertionError: history of 200000 tokens, 4 draft tokens: 200000 elements of
the history were read` (allowed: 24). All 22 failures are of this kind; no
result assertion and no import fails on the starting code.

The same numbers were seen before in a plain virtual environment built as
`setup.sh` does: starting code `22 failed, 39 passed`; reference `61 passed`
three times.

### The pull request's own tests

- `tests/v1/structured_output/test_reasoning_structured_output.py`,
  `tests/parser/engine/test_parser_engine.py`,
  `tests/parser/engine/test_deepseek_v4.py` as in `fix_commit`: on the
  starting code `10 failed, 202 passed`, with the reference `212 passed`.
  Most of the ten failures are on names that only the fix introduces
  (for example `reasoning_end_token_ids` on the parser engine).
- `tests/v1/spec_decode/test_mtp_structured_output.py` loads the `gpt2`
  tokenizer from the Hugging Face hub. In offline mode all of its 22 tests
  fail with `OSError`, so it could not be used as it is.

## How the hidden tests differ from the pull request's tests

- The pull request detects history access with a sequence that raises on any
  read (`UntouchableTokenIds`), in one test, for one entry point. Here the
  history counts reads and a small budget is allowed, for all three entry
  points and for a whole request driven step by step. So a solution may read
  the step's own tokens from the history (the reference does, in the call
  without `new_token_ids`), but not the old part.
- The pull request's tests of `reasoning_end_token_ids` and
  `find_reasoning_end_offset` (new names on the parser engine) and the stub
  that records the "windows" it was given were dropped: they fix the
  reference's design.
- The two behaviour tests from `test_mtp_structured_output.py` (padding with
  an engine parser, order-sensitive older parser) were rewritten on the fake
  grammar, so no tokenizer is needed; the row-by-row expectations are
  stricter than in the original.
- Kept in spirit: the "marker seen only on the whole delta pins the last
  index" test and the engine-parser `should_advance` tests (marker found, no
  marker, call without new tokens).
- Dropped on purpose: the pull request also makes `<tool_call>` end reasoning
  for Qwen3 in this path (the starting code does not). That is a change of
  behaviour, not of cost, and cannot be asked for without describing the
  mechanism; the hidden tests use only `</think>` as marker, so both
  behaviours pass.

## Second solution and shortcuts

- **Second correct solution** (written here, 71-line diff, one file,
  `vllm/v1/structured_output/__init__.py` only; stored as
  `results/validation/val-alt-…/score-113920/scored_patch.diff`): for
  engine-based parsers that resolved a single end-token id, ask the parser's
  existing `is_reasoning_end` about one token at a time and never build the
  history copy. No new parser method. Result: `61 passed`, reward 1.
- **Only `should_advance` fixed**: `12 failed, 49 passed`.
- **Only `grammar_bitmask` fixed**: `12 failed, 49 passed`.
- **Starting code, but only the last 64 history tokens are read**:
  `22 failed, 39 passed` (the budget is far below 64).
- **Fixed, but the end of reasoning is never looked for among draft tokens
  of engine parsers**: `17 failed, 44 passed` (bitmask result tests fail).
- Switching a feature off does not help: with no reasoning parser or with
  `enable_in_reasoning` the expected bitmask rows differ.

## Not verified / known limits

- The cost requirement is checked only with the Qwen3 engine parser. The
  reference solution also covers the other engine parsers and deliberately
  falls back to the old path for parsers whose marker is not one token; none
  of that is checked.
- No cost requirement for older (legacy) parsers: the reference solution
  still copies the history once per call for them, so nothing could be
  required. Their behaviour is checked with four small stand-in parsers, not
  with the repository's real legacy parsers.
- The requests are small stand-ins with the attributes listed in the
  instruction, and the history is the counting sequence, not vLLM's own
  `ConstantList`. A solution that depends on other request attributes fails;
  the instruction lists what is available. This is a mild narrowing.
- The instruction names the three entry points, says that the requirement is
  for engine-based parsers with a single-token marker, and states the two
  legacy properties that must stay (asked one draft at a time; last index
  recorded when only the whole step fires). These come close to the design of
  the reference but are needed to make the check fair. It does not say how to
  find the marker without the history.
- Not run with a real model, real speculative decoding, xgrammar or guidance
  grammars, or a GPU. No wall-clock measurement was made, so the size of the
  real speed-up is not confirmed here.
- A case where reasoning "reopens" inside the same step (`</think>` followed
  by `<think>`) is treated differently by the starting code and by the
  reference for engine parsers; it is not tested.
- Setup depends on the project's wheel server still offering the pre-built
  wheel for this commit.
