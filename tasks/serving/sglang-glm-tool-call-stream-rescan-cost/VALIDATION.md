# Validation record: sglang-glm-tool-call-stream-rescan-cost

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three). Observed
on 2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/45143, merged 2026-10-26.
- `fix_commit` 316ff4dce2f09ba04b09d5a910061ee89243a6d1 (squash commit whose
  subject ends in `(#45143)`), `base_commit` = its only parent
  af21e2b989e482cfdce39689126562f2209d53ac.
- The change touches three files: `glm4_moe_detector.py` and
  `glm47_moe_detector.py` under `python/sglang/srt/function_call/`
  (+61 / -15, the reference patch) and the project's test file (+36, left out).
- AI assistance: not declared. The commit message is one subject line, no
  trailers; a pattern search for model or agent names found nothing. Review:
  the candidates list records an approval by JustinTong0323. The pull request
  page was not opened, so neither statement was re-checked there.

## What the task is

Both GLM streaming tool-call parsers ran a regular expression over their whole
buffer for every new piece of text, so one long argument cost time
proportional to the square of its length. The task: make the cost
proportional to the length, with output that is identical piece by piece.

## Environment actually used

- Linux x86-64, CPU only. Python 3.12, environment made with `uv`.
- `uv pip install sglang==0.5.22 deepseek-recipe==0.2.0 pytest`. The release is
  installed only for its dependencies; the code under test is the checkout
  (`PYTHONPATH=<repo>/python`).
- **Answer leak check.** `sglang==0.5.23` was tagged 2026-10-28, two days
  after the fix, and contains it, so it must not be used. 0.5.22 (tagged
  2026-10-13) is older than the fix. In the built image, a search of `/opt`
  for the three names only the fix has (`_TOOL_CALL_END_PATTERN`,
  `_end_scan_pos`, `_open_call`) found nothing in the Python environment or
  in the Python source. The only hit is an unrelated Rust test name
  (`..._open_call_are_dropped`) in `sgl-router`.
- `deepseek-recipe` is a dependency the project added after 0.5.22. The hidden
  check does not need it; without it 5 unrelated tests of the project's own
  `test/registered/unit/function_call` folder fail on import, which would
  mislead an agent that runs that folder. With it the folder passes on the
  starting code (638 passed).
- `environment/setup.sh` lists the same steps that were run by hand in the
  scratch directory; the script itself was not run from an empty directory.
  The image build (`harness/build_image.sh`) was.

## The hidden check

No clock is used anywhere. Files in `tests/`:

| File | Role |
|---|---|
| `test_glm_stream_equivalence.py` | Output must be what the starting code returns. |
| `test_glm_stream_work.py` | Exact count of regular-expression input must grow in proportion to argument length. |
| `regex_accounting.py`, `conftest.py` | The counter; installed before `sglang` is imported. |
| `glm_cases.py` | The inputs (shared with the recorder). |
| `expected_streams.json` | What the starting code returned for every input (1.3 MB). |
| `gen_expected.py` | The script that recorded it. Not run at scoring time. |

**Equivalence (151 tests, all pass on the starting code).** 30 model outputs
in each of 3 formats (GLM-4.5 with real line breaks, GLM-4.5 with the literal
two-character `\n`, GLM-4.7), each cut in 14 ways (whole, fixed sizes 1, 2,
3, 5, 8, 13, 29, and six seeded random cuts): 1,260 streams, one test per output and format. For each, every
single return value of `parse_streaming_increment` and the final
`current_tool_id`, `prev_tool_call_arr`, `streamed_args_for_tool` must equal
the record. The outputs cover: plain text, text with `<`, one / two / three
calls, text before, between and after calls, a call with no arguments, an
unknown function, typed values (integer, number, object, array, boolean),
empty value, Unicode, quotes and backslashes, line breaks, values containing
markup and fragments of the markers, an unfinished call, and a tool whose
argument type depends on a sibling argument (GLM-4.7 holds the arguments back
for these). 60 more streams (one test each) with arguments of 1,500 and 6,000 characters are
compared through a SHA-256 digest of all per-piece results.

**Work (45 measured cases + 2 tests of the counter).** A tool call with an
argument of N characters is streamed in pieces of 1, 4 and 16 characters, for
3 formats and 5 shapes (long string alone; after a short argument; in the
second of two calls; long JSON object; after ordinary text), for N = 3,000
and N = 12,000. During the stream the counter adds, for every
regular-expression call made through a pattern compiled inside the `sglang`
package or through a module-level `re` function, the number of characters the
call may look at (`endpos - pos`). Required: correct reassembled tool calls;
`count(12,000) <= 6 x count(3,000)`; `count(12,000) <= 64 x pieces + 8 x
stream length`. The instruction states the counting rule and both limits.

Numbers observed (one case; the others are within a few percent):

| GLM-4.7, long string alone, piece = 1 | count(N=3,000) | count(N=12,000) | growth | budget |
|---|---|---|---|---|
| starting code | 4,753,897 | 73,005,397 | 15.4x | 869,904 |
| reference patch | 40,067 | 157,067 | 3.9x | 869,904 |

The counts are exact integers and were the same in every run.

## Difference from the tests in the source change

The source change added one test per parser. Each replaces the private class
attribute `_STREAMING_PARTIAL_PATTERN` with a mock and asserts that its
`search` was called exactly once. That ties the test to the reference: the
GLM-4.7 attribute does not exist in the starting code, and a correct solution
that keeps no such attribute, or that calls it twice per tool call, fails.
Neither test was kept. Their intent (long argument, 3-character pieces, right
final arguments, no rescanning) is covered by the work tests, which name no
attribute, function or class other than the two public parser classes and
`parse_streaming_increment`.

## Results in the image

`harness/build_image.sh`, then `harness/score.sh`; logs are in
`results/validation/val-base-<id>/`, `val-ref-<id>/` and `val-alt-<id>/`.

| Patch | Runs | Result |
|---|---|---|
| none (starting code) | 1 | reward 0: `45 failed, 153 passed in 53.42s`. All 45 failures are the work tests, on the growth and budget assertions. No import error. |
| `solution/reference.patch` | 3 | reward 1 each: `198 passed` in 11.37 s, 11.52 s, 11.30 s |
| independent second solution | 1 | reward 1: `198 passed in 11.25s` |

Image: 11.1 GB (`.sqsh`).

## Second correct solution

Written by us (`results/validation/val-alt-<id>/alt_solution.diff`); it does
not use the reference's design. It keeps the original regular expression and
runs it over the whole buffer only when the newly arrived piece, together
with the last 11 characters before it, contains `</tool_call>`; otherwise it
builds the same values from the remembered start of the arguments. It passes
all 198 tests (one whole-buffer scan per tool call stays inside the budget).

## Partial and shortcut solutions tried

In the scratch checkout, same environment and test files; the three marked *
were also scored in the image with the same result.

| Variant | Result |
|---|---|
| Only the GLM-4.5 parser fixed * | fails: 15 work tests (GLM-4.7) |
| Only the GLM-4.7 parser fixed | fails: 30 work tests (GLM-4.5, both separators) |
| End marker searched only in the new piece, no overlap with earlier text * | fails: 182 tests (a marker split over pieces is missed) |
| Overlap one character too short | fails: 123 tests |
| Remembered state not cleared when a call closes | fails: 38 tests (streams with more than one call) |
| Closer search restarts at the start of the arguments on every piece * | fails: all 45 work tests (still quadratic) |
| Unchanged regular expression, run only when the new piece contains `>` | fails: 163 tests (per-piece output changes) |

## Limits of the check (what is not covered)

- **Only regular-expression input is counted.** A solution that replaces the
  regular expression by `str.find` calls that still start at the beginning of
  the buffer on every piece hands nothing to the counter and passes. This was
  tried for the GLM-4.5 parser: it passes all 198 tests. Its measured time for
  N = 40,000 in 4-character pieces was 0.28 s, against 0.17 s for the
  reference and 4.1 s for the starting code (single informal timing on a busy
  machine). So such a solution removes about 95% of the cost but is not
  strictly proportional. The reference is not strictly proportional either:
  it copies the argument text once per piece (0.027 s at N = 10,000, 0.165 s
  at N = 40,000, a factor of 6 for 4 times the length). A count of machine
  instructions would have covered all of this, but hardware counters are not
  available to unprivileged processes on this machine
  (`perf_event_paranoid` = 4), and no instruction-counting tool is in the image.
  The instruction says that moving the rescanning into another whole-buffer
  operation is not the intent, but the check does not enforce it.
- **The counter can overcount.** A call such as `pattern.match(buffer)` that
  fails after a few characters is counted with the whole length. A solution
  that makes one such call per piece would be rejected although it is cheap.
  The instruction states the counting rule so that this can be avoided.
- **Patterns the counter does not see.** A pattern compiled outside the
  `sglang` package, or through a third-party engine, is not counted. One test
  asserts that no uncounted pattern object is reachable from the two modules,
  classes or parser objects; anything hidden deeper would pass.
- Equivalence is checked on the recorded inputs only, not on arbitrary text.
  The record was produced with the dependency versions of this image; a
  different JSON or pydantic version was not tried.
- The exact dependency versions of the base commit were not used (the 0.5.22
  release supplied them). The two files changed do not depend on the difference.
- Behaviour behind a real server (the HTTP path that calls the parser) is not
  exercised; the parsers are driven directly.
- Docker: not available on this machine, so no Dockerfile was written.
