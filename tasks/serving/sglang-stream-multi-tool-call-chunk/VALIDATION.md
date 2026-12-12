# Validation record: sglang-stream-multi-tool-call-chunk

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs). Observed on
2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/50615, "[Fix]
  function_call: Process every complete tool call in a streamed chunk",
  merged 2026-11-25.
- `fix_commit` 5ceb14e1adb8294fcf15cf527338cbeef92acbf4 (squash commit),
  `base_commit` = its only parent 357c4b639db30011bdbbb81969aa81fd3d7d6690.
- The commit touches nine files. The reference patch holds the five source
  files (+185 / -152): `entrypoints/openai/serving_chat.py`,
  `entrypoints/openai/serving_responses.py`,
  `function_call/base_format_detector.py`,
  `function_call/function_call_parser.py`,
  `function_call/json_array_parser.py`. About 100 added and 100 removed lines
  are one block of `serving_chat.py` that only moved one indentation level in.
  Left out: the four test files under `test/registered/unit/`.
- AI assistance: not declared. The commit message has two trailers,
  `Signed-off-by` (the author) and `Co-authored-by: hnyls2002` (a person, a
  maintainer), and no text naming a model or coding agent. The pull request
  page was not opened (to stay off the rate-limited GitHub API); "merged by
  hnyls2002, no review on record" is taken from
  `docs/candidates/sglang_serving.md`.

## Environment actually used

- Linux x86-64, CPU only. Python 3.12.
- `uv pip install sglang==0.5.23 blake3 pytest`. 0.5.23 (tagged 2026-10-28) is
  the nearest earlier PyPI release and is installed only for its dependencies;
  the code under test is the checkout, put first on `PYTHONPATH`. `blake3` is
  a dependency the project added between that release and the base commit.
- Resulting versions: torch 2.14.1, transformers 5.19.0, pydantic 2.14.4,
  fastapi 0.168.0, starlette 1.10.0, xgrammar 0.2.7, pytest 9.2.0.
- Image: built with `harness/build_image.sh`, 10.88 GB (`.sqsh`).
- Answer-leak check: release 1.0.0 was not used because its source tree
  already has the fix (the tag's `base_format_detector.py` contains the method
  the fix adds). In the built image, a search of all of `/opt` (the
  environment and the repository) for three names that only the fix has
  (`parse_streaming_segments`, `parse_stream_segments`,
  `_MAX_STEPS_PER_CHUNK`) found 0 files; a control search for a name the
  starting code has found 2. The repository in the image has one commit.

## Commands run and results

```
bash harness/build_image.sh tasks/serving/sglang-stream-multi-tool-call-chunk
bash harness/score.sh tasks/serving/sglang-stream-multi-tool-call-chunk val-base-sglang-stream-multi-tool-call-chunk /dev/null
bash harness/score.sh tasks/serving/sglang-stream-multi-tool-call-chunk val-ref-sglang-stream-multi-tool-call-chunk \
     tasks/serving/sglang-stream-multi-tool-call-chunk/solution/reference.patch      # three times
```

| Run | Exit code | Reward | pytest summary |
|---|---|---|---|
| starting code (empty patch) | 1 | 0 | 84 failed, 483 passed in 22.35s |
| reference patch, run 1 | 0 | 1 | 567 passed in 22.06s |
| reference patch, run 2 | 0 | 1 | 567 passed in 22.22s |
| reference patch, run 3 | 0 | 1 | 567 passed in 22.15s |

Logs: `results/validation/val-base-sglang-stream-multi-tool-call-chunk/` and
`results/validation/val-ref-sglang-stream-multi-tool-call-chunk/`, one
`score-HHMMSS/` folder per run (`output.log`, `result.json`,
`scored_patch.diff`).

The 84 failures on the starting code are all assertion failures about what
was streamed (no import or collection error): 48 on the Chat path, 36 on the
Responses path.

| Test | Cases | Fail on starting code |
|---|---|---|
| `test_two_calls_arrive_however_the_output_is_cut` | 256 | 34 |
| `test_whole_calls_are_sent_before_the_next_piece_is_read` | 84 | 22 |
| `test_required_json_array_calls` | 25 | 12 (Chat only) |
| `test_text_and_calls_keep_generation_order` | 20 | 12 |
| `test_single_call_then_text_in_one_piece` | 4 | 0 |
| `test_text_after_the_last_call_is_not_lost` | 4 | 4 |
| `test_plain_text_is_sent_once_and_unchanged` | 90 | 0 |
| `test_malformed_call_is_not_sent_twice` | 84 | 0 |

Also run outside the image, from an empty directory with only the files of
this package: `environment/setup.sh` (exit 0, 1 min 3 s with a warm download
cache), then `tests/run_tests.sh` before (`84 failed, 483 passed`) and after
`git apply solution/reference.patch` (`567 passed`).

## The hidden tests and how they differ from the upstream tests

The pull request's own tests could not be used as they are: three of them call
the new methods the fix introduces (`parse_stream_segments`,
`parse_streaming_segments`), one patches a private method of a detector, and
two only rename a mocked method. A different correct design would fail them.

What the hidden tests do instead (`tests/test_stream_tool_calls.py`, written
by us):

- `tests/stream_harness.py` builds the real `OpenAIServingChat` and
  `OpenAIServingResponses` objects with a fake tokenizer manager and a fake
  engine (an async generator of cumulative-text dictionaries), and runs the
  two streaming generators that exist in the starting code,
  `_generate_chat_stream` and `responses_stream_generator_non_harmony`. The
  fakes follow the mock managers in the project's own unit tests. The tests
  look only at the frames sent to the client. No method of the parser classes
  is called.
- The fake engine also records how many frames had been sent each time the
  server asked it for the next piece. This is how "sent with the piece, not
  later" is checked without any timing.
- `tests/tool_call_samples.py` is the sample table of the project's own
  `test_streaming_chunk_boundaries.py` at the base commit (the same two calls
  written in the format of each of 45 parsers), copied unchanged. Upstream
  feeds these samples to the parser object; here they go through both
  streaming paths. The upstream `KNOWN_FAILURES` table is replaced by a
  7-entry `NOT_CHECKED` set: the (parser, chunking) pairs that still fail
  after the fix (`hermes` both calls in one piece, `interns1` one token per
  piece, `mistral` x3, `step3` x2). They are left out in both directions and
  the instruction names them.
- Kept from the upstream ideas: the two-calls matrix, the order test for
  `glm47` (`Sure.<call> Mid <call> End`), whole JSON-array calls in one piece.
- Added: the Responses path for every case, the "before the next piece is
  read" checks, text after the last call, the JSON-array form through the
  Chat path with four parsers, and 178 cases that pass on the starting code
  and guard existing behaviour (plain text unchanged, cut-off and malformed
  calls not repeated, one token per piece).
- Text runs are compared after trimming blanks at both ends, because the
  Responses path trims the start of a message item (existing behaviour).
- `run_tests.sh` runs pytest under `timeout 1500` so that a solution that
  never stops sending for one piece ends the run instead of hanging it; a
  normal run takes about 25 seconds. It prints no tracebacks (`--tb=no`).

## A second, independent solution

Written by us to check that the tests do not depend on the reference design:
the parser classes are left untouched (no new method), and a helper in
`serving_chat.py` steps the existing parser repeatedly for one piece and
hands each step to the unchanged emit code of both paths (2 files, +85 / -33).
Scored in the image as `val-alt-sglang-stream-multi-tool-call-chunk`:
`567 passed`, reward 1. On 9 kinds of malformed input for all 45 parsers its
Chat output equals the reference output except for how two text frames are
split.

## Checks against partial or shortcut solutions

Run in a scratch checkout with the same environment and the same test files.

| Variant | Result observed |
|---|---|
| No change | 84 failed, 483 passed |
| Reference without the `serving_responses.py` part (Chat fixed only) | 12 failed (order and trailing text on the Responses path) |
| Reference without the `serving_chat.py` part (Responses fixed only) | 28 failed (order, trailing text, JSON-array form on the Chat path) |
| Only the parser-level part (the existing `parse_stream_chunk` returns everything merged; neither serving file changed) | 40 failed: all calls arrive, but text and calls are out of order on both paths and the JSON-array form is still late |
| Second solution, changed to keep stepping only while a step returns calls | 26 failed (text after a call lost; two matrix cases) |
| Second solution, changed to keep stepping until a step returns nothing at all (no protection against a detector that repeats its held text) | **567 passed** |

The last row is a gap, stated plainly: the reference has a guard for
detectors whose error path returns their whole buffer again without consuming
it. We tried 9 kinds of malformed output for each of the 45 parsers and could
not make any detector do that through the public streaming paths, so a
solution without the guard is not caught. The upstream test of this guard
replaces a private method with a fake, which is why it was not kept. The
84 malformed-call cases and the `timeout` in `run_tests.sh` are what stands in
for it.

Reasoned, not run: turning tool-call parsing off sends markup as content and
fails every matrix case; holding the answer back to the end fails the
"before the next piece is read" cases.

## Not verified

- A real server, a real model or a real tokenizer. The engine is a fake that
  yields prepared text; whether a given model really produces several calls
  in one piece is not part of the check.
- The reference's upper bound on steps per piece and its error log.
- Requests with `n > 1`, reasoning parsers combined with tool calls, the
  token-level (Harmony and encoding-adapter) streaming paths, and
  `continuous_usage_stats`. The reference re-indents the usage code on the
  Chat path; nothing here checks usage numbers.
- The project's own unit-test suite was not run against the reference in this
  environment.
- The exact dependency versions of the base commit: the environment comes
  from release 0.5.23 plus `blake3`, not from the base commit's pins.
- The step-per-piece behaviour is visible in the starting repository: its
  `test/registered/unit/function_call/test_streaming_chunk_boundaries.py`
  lists the failing (parser, chunking) pairs with a one-line reason. The
  agent can read it. This is part of the real starting state and was left in.
