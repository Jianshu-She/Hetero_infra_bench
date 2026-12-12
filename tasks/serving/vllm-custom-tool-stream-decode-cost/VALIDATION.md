# Validation record: vllm-custom-tool-stream-decode-cost

Result: **validated = yes**. The hidden check fails on the starting code and
passes on the reference solution. Both were observed twice on this machine:
in a working directory built as `environment/setup.sh` does, and inside the
task image through `harness/score.sh` (reference: three runs).

Date: 2026-12-12. Machine: Linux x86-64. No GPU was used
(`CUDA_VISIBLE_DEVICES=""`). Containers: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/64674
  "[Perf][Frontend] Decode streamed custom-tool input incrementally", merged
  2026-10-31.
- `fix_commit` 8777b4c86ce89ba21cb8376621ad8a7d7a9a1a59 (squash commit),
  `base_commit` 8ecf86ba83c547ea33eb5c75ffa88004c86cab2a (its only parent).
- Non-test change: 2 files, +65 / -3 lines
  (`vllm/entrypoints/openai/responses/streaming_events.py`,
  `vllm/entrypoints/openai/responses/utils.py`).
  `solution/reference.patch` is `git diff base fix -- vllm` (the test file of
  the pull request left out, nothing else edited).
- AI assistance: declared, according to the candidates list (the pull
  request's description). The commit message itself has no assistant trailer.
  Review: the candidates list records approval and merge by a maintainer
  (sfeng33). Neither was looked up again (no GitHub API calls were made for
  this task).

## What the task is

A "custom tool" in the Responses API takes free text as input. The model
writes it as a small JSON object, `{"input": "<text>"}` (the "arguments");
the server streams the decoded text (the "payload") to the client piece by
piece. The starting code decodes the whole arguments text again for every
piece, so one piece costs time proportional to everything streamed before
it. The reference keeps the position up to which the arguments were decoded
and decodes only what is new; it falls back to the full decode when the
arguments are not laid out the way the server's encoder writes them, and
once the payload's closing quote arrives.

## What the environment is

Exactly what `environment/setup.sh` does: clone, check out `base_commit`,
`uv venv --python 3.12`,
`VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`.
The image has Python 3.12.16.

Answer leak check: the project is installed in editable mode from the
checkout at `base_commit`, so there is no second copy of the Python source in
`site-packages`. In a container made from the built image,
`grep -rl -e extend_custom_tool_input_prefix -e tool_call_payload_end /opt`
(two names that only the fix has) found nothing; see "In the task image".

## The check

`tests/run_tests.sh` runs `tests/test_custom_tool_stream.py` (35 tests) with
pytest from the test directory, GPUs hidden, vLLM's CPU platform selected
(`VLLM_TARGET_DEVICE=cpu`), Hugging Face libraries in offline mode with an
empty cache. It first asserts that the imported `vllm` is the checkout. No
model, tokenizer, network or server is used: the tests build `DeltaMessage`
objects and feed them to `SimpleStreamingEventProcessor` with the same loop
as the server (`_process_simple_streaming_events` in `serving.py`).

Files in `tests/`:

- `test_custom_tool_stream.py` the tests.
- `stream_helpers.py` the driver loop, the event normalisation (random item
  and call ids are replaced by their order of appearance), the work counter.
- `baseline_streaming_events.py`, `baseline_utils.py` unchanged copies of
  the two source files at `base_commit`. The helpers load them under other
  module names (the one import between them is redirected) and the tests use
  them as the reference for "events must not change" and for "cost compared
  with the starting code".

Two groups of tests:

1. **Events** (22 tests; all pass on the starting code and guard against
   changed behaviour).
   - 16 kinds of arguments x 250 seeded random cases, each cut into pieces at
     random places: the layout the encoder writes (non-ASCII as it is, or as
     `\uXXXX`; payloads built from raw characters and from ready-made escape
     sequences including upper-case hex, `\/` and single surrogate halves);
     the same cut off at any character; compact, indented and otherwise
     differently spaced layouts; extra keys before or after; the key twice;
     text after the closing brace; plain text; `input` that is not a string;
     other JSON values. After every message the events of the code under test
     must equal those of the baseline copy; so must the collected output
     items.
   - one character per piece (160 cases);
   - 300 random streams of two to five items each (reasoning, text,
     function tool calls, custom tool calls), name and first piece of a call
     sometimes in one message, closed as "completed" or "incomplete";
   - two long custom calls in a row (also with absolute expected values);
   - without the baseline: deltas add up to the payload, the done event and
     the item carry the payload, and half of the payload has been streamed
     after half of the pieces (so "send everything at the end" fails);
   - function tool arguments still pass through unchanged.
2. **Counted work** (13 tests). Nothing is timed. A `sys.monitoring` tool
   counts Python function calls (`PY_START` + `PY_RESUME`) and bytecode
   instructions (`INSTRUCTION`) inside the processor calls. "Work per piece"
   = count for one whole custom tool call / number of pieces. The payload is
   a 31-character line (with a quote pair, a newline, one accented letter and
   one emoji) repeated.
   - payloads of 20, 80, 320, 1280 lines: work per piece at each size
     ≤ 1.25 x that of the previous size and of the smallest (+2 calls, +50
     instructions); six combinations of piece size (1, 4, 7, 37, 64) and
     escaping (non-ASCII as it is / as `\uXXXX`). Checked size by size, so
     the starting code fails at 80 lines and the large sizes are not run;
   - 120 lines: ≤ 1/3 of the baseline's calls and ≤ 1/8 of its instructions
     (piece sizes 4 and 37);
   - 0 and 1 line: ≤ 1.5 x the baseline (+5 calls, +100 instructions), piece
     sizes 1, 4, 16 (passes on the starting code);
   - three calls in a row cost per piece like one (passes on the starting
     code; fails when per-call state is not reset);
   - a self-check that the counter does see the growth in the baseline copy.

Measured work per piece (function calls, bytecode instructions), pieces of 4
characters; the numbers were identical in repeated runs:

| lines | starting code | reference |
|---|---|---|
| 1 | 52.8, 1516 | 22.8, 626 |
| 20 | 69.6, 7447 | 18.1, 638 |
| 80 | 129.4, 26224 | 17.6, 631 |
| 120 | 169.4, 38744 | 17.6, 631 |
| 320 | 369.4, 101343 | 17.5, 630 |
| 1280 | not run | 17.5, 629 |

With one character per piece the reference needs 16.9 calls / 496
instructions at every size from 20 lines up; with 37 characters per piece
19 to 23 calls / about 1270 to 1310 instructions.

### Commands and observed results, working directory

```
export WORK_DIR=<empty dir>
bash environment/setup.sh
bash tests/run_tests.sh                                   # starting code
git -C "$WORK_DIR/vllm" apply solution/reference.patch
bash tests/run_tests.sh                                   # reference
```

Starting code:

```
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[4-False]
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[4-True]
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[1-False]
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[7-True]
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[37-False]
FAILED test_custom_tool_stream.py::test_work_per_piece_does_not_grow_with_the_input[64-True]
FAILED test_custom_tool_stream.py::test_long_input_costs_a_fraction_of_the_starting_code[4]
FAILED test_custom_tool_stream.py::test_long_input_costs_a_fraction_of_the_starting_code[37]
8 failed, 27 passed
```

The eight failures are assertions on the counted work (for example
`function calls per piece, 80 lines vs fewer: 129.4 <= 1.25 * 69.6 + 2`);
there is no import error. The 27 that pass are the 22 event tests, the
counter self-check, the three short-input tests and the three-calls test.

Reference: `35 passed`, three runs in a row (about 43 s each; the starting
code takes about 47 s).

### In the task image (harness/score.sh)

Image: 9.61 GB `.sqsh`, Python 3.12.16, `vllm 0.33.0rc1.dev408+g8ecf86ba8`
(editable, pre-built binary parts), `torch 2.14.0+cu130`, `pytest 9.2.0`,
`pydantic 2.14.4`, `openai 3.68.0`. Scored with `harness/score.sh` in a fresh
container each time. Logs are in
`results/validation/val-base-vllm-custom-tool-stream-decode-cost/`,
`val-ref-...` and `val-alt-...` (the second solution).

| Run | Patch | Result | Reward |
|---|---|---|---|
| val-base, score-115612 | empty | 8 failed, 27 passed in 64.6 s (the same eight tests as above) | 0 |
| val-ref, score-115732 | reference.patch | 35 passed in 51.8 s | 1 |
| val-ref, score-115841 | reference.patch | 35 passed in 52.2 s | 1 |
| val-ref, score-115951 | reference.patch | 35 passed in 52.1 s | 1 |
| val-alt, score-120100 | second solution (see below) | 35 passed in 52.6 s | 1 |

After these runs one comment in `tests/test_custom_tool_stream.py` was
corrected (the length of the payload line, 31 characters, not 28). No code
changed.

Leak check in a container made from this image:
`grep -rl -e extend_custom_tool_input_prefix -e tool_call_payload_end /opt`
printed nothing. `site-packages` holds only the editable-install pointer
files for vllm, no copy of its source. The repository in the image is a
single commit ("starting state").

**The image build needed one manual step.** `harness/build_image.sh` failed
twice at its `enroot export` step with `find: ... /opt/task/repo/.git/objects/NN: No such file or directory`.
The likely cause: `git commit` inside the build container starts an automatic
clean-up of the new repository in the background (`git gc --auto`), which
was still deleting object folders while the export was listing files. Everything before
that step had succeeded ("image ok" was printed). After the clean-up had
finished (one pack file, `git fsck` clean), the script's last two commands
were run by hand on the container it had left behind:
`enroot export -o $RUN_ROOT/images/<task_id>.sqsh build-<task_id>` and
`enroot remove -f build-<task_id>`. The harness was not edited. A fix for the
harness would be to commit with `git -c gc.auto=0 commit ...`.

### The pull request's own tests

The pull request added two tests (three with parametrisation) to
`tests/entrypoints/openai/responses/test_streaming_events.py`. Run in the
repository with the test file of `fix_commit`:

- on `fix_commit` source: `16 passed`
- on `base_commit` source: `1 failed, 15 passed`. The failure is
  `test_payload_deltas_do_not_reparse_the_input` (`assert 44 == 404`: the
  number of full decodes for 10 and for 100 lines).
  `test_streamed_payload_matches_prefix_decode` passes on both.

## How the hidden tests differ from the pull request's tests

- `test_payload_deltas_do_not_reparse_the_input` counts calls of
  `partial_json_parser.loads` through the `utils` module. That ties the check
  to one library function: a solution that keeps calling it on short pieces
  would fail, and one that replaces it by another full decoder would pass.
  Here it is replaced by counts of Python function calls and bytecode
  instructions over the whole processor call, compared between input sizes
  and with a copy of the starting code. No function name is involved.
- `test_streamed_payload_matches_prefix_decode` reads
  `state.tool_call_payload` and `state.accumulated_text` and compares with
  `decode_custom_tool_input_prefix`. Here only emitted events are compared,
  and the reference is the whole starting code, so no state attribute is
  needed. The input classes are wider than upstream's (upstream: the
  encoder's layout only, 2 x 200 cases).
- The existing upstream tests of this class (`test_custom_tool_input_events`,
  `test_unrelated_keys_are_not_streamed_as_payload`) are covered by the
  comparison with the baseline on the same kinds of input.
  `test_done_reported_authoritative_payload_on_mismatch` sets private state
  fields by hand and was not taken over.
- Not compared: arguments with an escape sequence JSON does not allow
  (`\q`, `\u12"`). There the reference itself differs from the starting code
  (the starting code sends an empty delta event when the decode fails; the
  reference does not notice the bad escape until later). Seen in a wider
  fuzz run: 21 of 4500 such cases differed. The instruction says that these
  inputs are not part of the comparison.

## Second solution and wrong solutions

Each variant was applied in the working directory and `tests/run_tests.sh`
was run.

| Variant | Result |
|---|---|
| Starting code (empty change) | 8 failed, 27 passed |
| Reference | 35 passed |
| **Independent second solution**: a character-by-character scanner object kept in the stream state; no JSON library call, no change to `utils.py`; gives up (full decode from then on) on anything unexpected | 35 passed |
| Nothing streamed until the call is done | 18 failed |
| Decode only on every 8th piece | 26 failed |
| "Close the string and call `json.loads` on everything", full decode when that fails | 24 failed (events and work) |
| Reference without holding back trailing whitespace | 12 failed (events) |
| Reference without holding back the first half of a surrogate pair | 3 failed (work, `\uXXXX` input: it falls back to the full decode) |
| Reference without resetting its position when a new call opens | 2 failed |
| Reference that never falls back to the full decode | 18 failed |
| Whole text decoded again on every piece, but by the C JSON parser, with all edge cases handled by hand | **35 passed** (see limits) |

The second solution is not stored in the task folder; the patch that was
scored is `results/validation/val-alt-vllm-custom-tool-stream-decode-cost/score-120100/scored_patch.diff`.
A wider comparison than the hidden tests (22 kinds of input, also with
invalid escape sequences, 500 to 800 cases each) found no difference between
the second solution and the starting code.

## Not verified / known limits

- **Work inside native code is not seen.** The counters see Python function
  calls and bytecode instructions. A solution that still hands the whole
  text to a C function for every piece (for example `json.loads` on
  everything received so far, after trimming an unfinished escape) passes,
  although one piece then still costs time proportional to the text so far,
  with a constant about a hundred times smaller than in the starting code.
  No deterministic count separates this from the reference, because the
  reference also does work proportional to the text so far in native code
  for every piece (it concatenates and compares the payload strings).
  Catching it would need a wall-clock measurement, which this task avoids on
  purpose. The instruction forbids it in words only. Such a solution still
  has to get every edge case right to pass the event tests.
- The work requirement covers only the encoder's layout
  (`{"input": "` ...). Other layouts (for example no space after the colon)
  stay as slow as before in the reference, so they are only checked for
  equal events.
- Events for arguments with invalid escape sequences are not compared (see
  above).
- `tests/baseline_*.py` import everything else from the patched repository.
  A patch that changes other modules (protocol classes, tool name
  resolution) changes the baseline in the same way; the absolute tests
  (`test_streamed_input_is_the_payload`, the two-calls test, the function
  tool test) still hold then.
- Only the simple (non-Harmony) streaming path is exercised, without a
  server, a model or a tool parser.
- `sys.monitoring` needs Python 3.12 or newer (the image has 3.12).
- Setup depends on the project's wheel server still offering a pre-built
  wheel that matches this commit.
