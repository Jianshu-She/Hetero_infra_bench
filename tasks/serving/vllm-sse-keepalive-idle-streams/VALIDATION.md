# Validation record: vllm-sse-keepalive-idle-streams

Result: **validated = yes**. Inside the task image the hidden check gives
reward 0 on the starting code and reward 1 on the reference solution (three
runs, all pass). A second, independently written solution also passes; five
partial or shortcut solutions fail.

Date: 2026-12-12. Machine: Linux x86-64, CPU only (no GPU was used). Containers:
Enroot. Other jobs were running on the machine at the same time.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/51034, merged
  2026-08-24.
- `fix_commit` 585bb07c7001ce52737ff0d18183d7a4b663cce4 (squash commit),
  `base_commit` a7195188a4b45dec40030467ec6b69b4f1283c8e (its only parent;
  checked with `git log`).
- Non-test change: 4 files, +93 / -2 lines: new file
  `vllm/entrypoints/openai/sse_keep_alive.py`, the chat and completion
  routers (`.../chat_completion/api_router.py`, `.../completion/api_router.py`)
  and `vllm/entrypoints/openai/cli_args.py`.
  `solution/reference.patch` is `git diff base fix -- vllm` (the two test
  files of the pull request left out, nothing else edited).
- AI assistance and review: taken from `docs/candidates/vllm_serving.md`
  (declared in the pull request description; approved and merged by njhill).
  The pull request page was not fetched again for this record.

## Environment

`environment/image.env` (used by `harness/build_image.sh`) and
`environment/setup.sh` (the same without a container): clone at
`base_commit`, Python 3.12 virtual environment,
`VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest pytest-asyncio pytest-timeout tblib`.
Installed: `vllm 0.26.1rc1.dev1128+ga7195188a.precompiled`, `starlette 1.10.0`,
`fastapi 0.136.3`, `uvicorn 0.56.0`.

Image: `images/vllm-sse-keepalive-idle-streams.sqsh`, 8.32 GB (7.75 GiB).

**Answer leak check.** The image contains no released copy of vLLM: the
package is an editable install that points at the repository copy, and
`site-packages` holds only its `.dist-info` and the editable-install finder.
In a container made from the image, `grep -rIl "sse_keep_alive\|sse-keep-alive" /opt`
and `grep -rIl ": keep-alive" /opt/task /opt/venv/lib/python3.12/site-packages/vllm*`
both returned nothing. `/opt/task/repo` has one commit ("starting state").

## The check

`tests/run_tests.sh` runs `tests/test_sse_keepalive_idle_streams.py` (33 test
cases from 11 test functions) with pytest, from the test directory, with
`VLLM_TARGET_DEVICE=cpu`, GPUs hidden, and a 180-second safety limit per test.
It first asserts that the imported `vllm` is the repository copy.

No model, no engine, no network, no socket. Each test:

1. builds the `vllm serve` parser (`make_arg_parser`), parses a command line,
   calls `validate_parsed_serve_args`;
2. creates the real application with `build_app(args, supported_tasks=("generate",))`;
3. replaces `app.state.openai_serving_chat` / `openai_serving_completion` by a
   stand-in whose `create_chat_completion` / `create_completion` return a
   generator the test controls (it waits on events the test sets, and records
   whether it ended by running out, by an error, by being closed or by being
   cancelled);
4. sends one request to the application in-process over the ASGI interface
   (HTTP spec version 2.3, as Uvicorn reports it) and reads the response bytes
   as they are sent; a client disconnect is an `http.disconnect` message.

Every test that touches the endpoints runs for both `/v1/chat/completions`
and `/v1/completions`.

| Test function | Cases | What it checks | On starting code |
|---|---|---|---|
| `test_option_default_and_valid_values` | 3 | default 0; `0` and `15` parse to that integer and pass validation | fail (option missing) |
| `test_option_rejects_negative_values` | 2 | `-1`, `-5` refused by the parser or by validation (`ValueError`) | pass (unknown option is refused) |
| `test_option_rejects_non_integers` | 4 | `nan`, `inf`, `0.5`, `abc` refused | pass (same) |
| `test_disabled_stream_is_unchanged_even_when_idle` | 4 | default and explicit `0`: 2.5 s of silence adds no bytes, body is exactly the events | 2 pass (default), 2 fail (option missing) |
| `test_non_streaming_error_reply_is_unchanged` | 2 | with the feature on, an `ErrorResponse` is still a plain JSON 400 | fail (option missing) |
| `test_keep_alives_repeat_before_first_chunk` | 2 | three keep-alive lines arrive before any event; the generator is still running untouched; then the events arrive complete; exact wire text; no task left | fail |
| `test_keep_alives_between_chunks_lose_and_reorder_nothing` | 2 | five events with two idle gaps: keep-alives appear in the gaps, events complete and in order, no task left | fail |
| `test_no_keep_alive_while_chunks_keep_coming` | 2 | 30 events 0.25 s apart with a 3 s interval: body is exactly the events | fail (option missing) |
| `test_fast_and_empty_streams_end_at_once` | 2 | interval 3600 s: a fast stream and an empty stream end without waiting | fail (option missing) |
| `test_stream_error_surfaces_as_without_keep_alive` | 2 | generator raises after an idle period: same error, same delivered events as with the feature off | fail |
| `test_disconnect_stops_the_stream_and_cleans_up` | 8 | client disconnects while the stream waits (before the first event / after two events; interval 1 s / 3600 s): the generator is closed, the request ends, no task left | fail (option missing) |

On the starting code 8 cases pass and 25 fail. All 25 fail because the option
`--sse-keep-alive-interval` does not exist (24 times the parser exits with
"unrecognized arguments", once the attribute is missing). No test fails on an
import of a name that only the reference adds: the test file imports only
names that exist at `base_commit`.

### Timing

The smallest interval that can be configured is one second, so the tests
cannot use millisecond timers. No test asserts that something happens within
a short time. They wait for an event (a keep-alive line, the end of the
response) with a limit of 25 s (20 s for "generator closed after disconnect")
and then check content and order. Two tests rest on a time margin:

- "no keep-alive while events keep coming": events every 0.25 s against a 3 s
  interval. It would fail wrongly only if the test process were stalled for
  more than 2.75 s between two events.
- "disabled stream unchanged": a fixed 2.5 s pause; it cannot fail wrongly.

A correct solution needs about 56 s for the whole check. A wrong one can take
up to about 7 minutes because each failing wait runs to its limit.

## Results in the image (harness/score.sh)

Records are in `results/validation/val-base-vllm-sse-keepalive-idle-streams/`
and `results/validation/val-ref-vllm-sse-keepalive-idle-streams/`.

| Run | Patch | Result |
|---|---|---|
| `val-base-…/score-115826` | empty | exit 1, reward 0, `25 failed, 8 passed in 17.41s` |
| `val-ref-…/score-115901` | `solution/reference.patch` | exit 0, reward 1, `33 passed in 55.48s` |
| `val-ref-…/score-120019` | same | exit 0, reward 1, `33 passed in 55.57s` |
| `val-ref-…/score-120132` | same | exit 0, reward 1, `33 passed in 55.41s` |
| `val-ref-…/second-solution` | second solution (below) | exit 0, reward 1, `33 passed in 55.31s` |

Before these final runs the same check (with longer wait limits and without
the `--show-capture=no` option, no other difference) had been run three times
on the starting code (once in a plain virtual environment, twice in the image)
and seven times on the reference (once plain, six times in the image), with
the same counts every time. The `second-solution` record was
made just before `--show-capture=no` was added to `run_tests.sh`; that option
only shortens the log of failing runs.

## Other solutions tried

All were written for this validation and applied to the starting code; they
put the logic in `vllm/entrypoints/serve/utils/api_utils.py` and none uses a
name from the reference patch.

| Variant | What it does | Result |
|---|---|---|
| second solution, "queue" | A background task copies the generator into a queue of size 1; the response reads the queue with a time limit and sends the keep-alive line on expiry; on exit it cancels the copier and closes the generator. A different design from the reference (which keeps one pending "next item" task and no queue). | **33 passed** (plain environment and image) |
| "timeout around next item" | `asyncio.wait_for(generator.__anext__(), N)`; on timeout send the line and retry. The timeout cancels the generator. | 10 failed, 23 passed (both keep-alive tests, the error test, four disconnect cases) |
| "periodic" | Sends the line every N seconds whether or not events flow. | 2 failed, 31 passed (`test_no_keep_alive_while_chunks_keep_coming`) |
| "no clean-up" | Correct keep-alive lines (shielded pending task), but nothing closes the generator when the response is cancelled. | 8 failed, 25 passed (all disconnect cases) |
| "once" | One keep-alive line at the start of every stream. | 10 failed, 23 passed |
| "option only" | Adds and validates the option, changes nothing else. | 10 failed, 23 passed |

Switching the feature off is the starting state and fails. There is no
parameter whose value makes the tests pass.

## How the hidden tests differ from the pull request's tests

The pull request added `tests/entrypoints/openai/test_sse_keep_alive.py` (11
tests) and three parametrized tests in `test_cli_args.py`.

- The 11 tests import `with_sse_keep_alive` and `SSE_KEEP_ALIVE_COMMENT` from
  the new module and call the wrapper directly, with intervals of 0.01 s.
  Both names exist only in the reference, so every correct solution organised
  differently would fail on import. **All 11 were rewritten** to go through
  the application and the two endpoints instead; the scenarios were kept
  (silent start, gaps between events, fast stream, empty stream, error from
  the generator, close while waiting, disconnect through a real
  `StreamingResponse`, no task left).
- Dropped: `test_disabled_returns_same_generator` (asserts that the wrapper
  returns the identical object when off; an implementation detail). It is
  replaced by "feature off adds no bytes during 2.5 s of silence".
- Dropped: `test_upstream_cancelled_error_propagates` (a generator that raises
  `CancelledError` by itself); through the application this cannot be told
  apart from a normal cancellation.
- Changed: intervals are whole seconds given on the command line, because
  that is the only public way to set them; waits are event-driven.
- Added: keep-alive lines repeat (three in a row); their position in the
  stream; exact wire text; no keep-alive when events flow steadily; the
  generator is not cancelled or closed by a keep-alive; disconnect with a
  3600 s interval (clean-up must not wait for the timer); disconnect after
  some events; non-streaming error answers unchanged; the error case is
  compared with the feature-off behaviour instead of pinning one exception
  path.
- Command-line tests: kept. Negative values may be refused by the parser or by
  `validate_parsed_serve_args` (upstream: only the latter).

## What the instruction reveals

The symptom, the option name and its attribute, the exact keep-alive text,
the required behaviour (idle-based, repeating, nothing lost, generator not
disturbed, same error behaviour, prompt close on disconnect, nothing left
running), and how the check drives the code (`make_arg_parser`,
`validate_parsed_serve_args`, `build_app` without `init_app_state`, the two
`app.state` handler attributes, ASGI spec version 2.3). It does not say where
to put the code or how to wait for "next item or timer". The sentence that
the interval can only come from the `args` given to `build_app` is a mild
hint; it is needed because a solution that copied the value in
`init_app_state` would otherwise fail for a reason unrelated to the feature.

## Not verified / known limits

- Not run with a real engine, a real Uvicorn server or a real proxy.
- The race the pull request discusses (an event arriving at the very moment
  the timer fires) is not provoked on purpose: with one-second intervals it
  cannot be hit reliably. The tests catch the usual wrong implementation
  (timeout that cancels the generator) deterministically, because that one
  breaks at the first keep-alive, but a solution that loses an event only in
  a narrow timing window could pass.
- Only the disconnect path of ASGI spec version 2.3 is exercised (the
  application receives `http.disconnect`). The path of newer spec versions,
  where sending raises an error, is not.
- The reference accepts fractional intervals internally; the check uses whole
  seconds only.
- The instruction fixes the keep-alive text; a solution that sends another
  comment line fails although a proxy would accept it.
- Setup depends on the project's wheel server still offering a pre-built
  wheel for this commit.
