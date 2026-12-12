# Validation record: sglang-stream-disconnect-abort

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs). Observed on
2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/46586, "[Fix] srt:
  Promptly abort running requests on client disconnect", merged 2026-11-09.
- `fix_commit` c81230bffe32a0ddb7d4b601d301af3a314ce9bf (squash commit),
  `base_commit` = its only parent 6ec54519545f3255e2678c47464906f241da4ad7.
- The commit touches five files. The reference patch holds the two source
  files: `python/sglang/srt/entrypoints/openai/serving_chat.py` and
  `python/sglang/srt/managers/tokenizer_manager.py` (+40 / -19). Left out:
  the unit test file (+267), and two files that only serve the project's own
  GPU test runs and have nothing to do with the fix
  (`python/sglang/test/few_shot_gsm8k.py`, an evaluation helper, and
  `test/registered/amd/disaggregation/test_disaggregation_pp.py`).
- AI assistance: not declared. The commit message has one trailer,
  `Co-authored-by: BBuf` (a person), and a pattern search for model or agent
  names found nothing. The pull request page was not opened (to stay off the
  rate-limited GitHub API); the approval by BBuf is taken from the candidates
  list in `docs/candidates/sglang_serving.md`.

## Environment actually used

- Linux x86-64, CPU only. Python 3.12.
- `uv pip install sglang==0.5.23 blake3 starlette==1.10.0 fastapi==0.168.0 pytest`.
  0.5.23 is the nearest earlier PyPI release (2026-10-30, ten days before the
  base commit) and is installed only for its dependencies; the code under test
  is the checkout, put first on `PYTHONPATH`. `blake3` is a dependency the
  project added between that release and the base commit (without it the
  tokenizer manager does not import). Starlette and FastAPI are pinned to the
  versions that an unpinned install resolved to on this date, because the bug
  depends on how Starlette ends a streamed response.
- Resulting versions: torch 2.14.1 (as pinned by the base commit), starlette
  1.10.0, fastapi 0.168.0, anyio 4.16.0, uvicorn 0.56.0, uvloop 0.24.0,
  pytest 9.2.0.
- Image: built with `harness/build_image.sh`, 10.85 GB (`.sqsh`).

## Commands run and results

```
bash harness/build_image.sh tasks/serving/sglang-stream-disconnect-abort
bash harness/score.sh tasks/serving/sglang-stream-disconnect-abort val-base-sglang-stream-disconnect-abort /dev/null
bash harness/score.sh tasks/serving/sglang-stream-disconnect-abort val-ref-sglang-stream-disconnect-abort \
     tasks/serving/sglang-stream-disconnect-abort/solution/reference.patch      # three times
```

| Run | Exit code | Reward | pytest summary |
|---|---|---|---|
| starting code (empty patch) | 1 | 0 | 6 failed, 6 passed in 36.13s |
| reference patch, run 1 | 0 | 1 | 12 passed in 34.60s |
| reference patch, run 2 | 0 | 1 | 12 passed in 34.21s |
| reference patch, run 3 | 0 | 1 | 12 passed in 42.19s |

Logs: `results/validation/val-base-sglang-stream-disconnect-abort/` and
`results/validation/val-ref-sglang-stream-disconnect-abort/` (`output.log`,
`result.json`; the repeats carry the suffix `_repeat2`, `_repeat3`).

The six failures on the starting code are all assertion failures about the
behaviour, none is an import or set-up error:

```
AssertionError: 'chat' not found in [] : the client is gone but the engine was never told to stop     (4 tests)
AssertionError: 'chat' not found in [] : client reported as disconnected, but the stream ran to the end   (2 tests)
```

The same results (6 failed / 6 passed, then 12 passed three times, about 15
seconds each) were seen before that in a plain clone with a virtual
environment made as `environment/setup.sh` describes. `setup.sh` itself was
not run from an empty directory as one script.

## The hidden tests and how they differ from the upstream tests

Upstream added two test classes (six tests) to
`test/registered/unit/managers/test_tokenizer_manager_rid_cleanup.py`, a
1,700-line module. On the starting code four of those six already pass and two
fail. `tests/test_chat_stream_disconnect.py` is a standalone rewrite (12
tests); it reuses the upstream way of building a `TokenizerManager` without an
engine (those helpers are copied in), and changes the following.

| Upstream | Here | Why |
|---|---|---|
| Calls the private `_stream_one_response` and expects `ValueError` matching `type 3` and zero chunks | Dropped. Replaced by two tests at the HTTP level: `raw_request.is_disconnected()` turns true in mid-stream; an abort must be sent and output arriving two or more engine outputs later must not reach the client | Pins a private function, an exception type and a message text. A fix that asks the request object in the chat handler is just as correct |
| Expects `ClientDisconnect` to be raised by the response call | Any exception or a normal return is accepted | That exception is Starlette's choice, not part of the fix |
| Expects the abort list to equal `["chat"]` | The set of aborted ids must be `{"chat"}` | A second, harmless abort for the same id should not fail a solution |
| Checks `state.abort_sent` | After the engine's abort confirmation is fed in, the id must be gone from `rid_to_state` | Private flag |
| Write failure only for ASGI spec 2.4, first body message | Spec 2.4 first and fourth body message, 2.5 first, 2.3 third | The requirement holds for any version; on the starting code the 2.3 case fails as well |
| `asyncio.sleep` replaced by a mock in some tests | Replaced in all tests by a version that yields once | A solution that reaches the abort through the existing delayed path is not failed for the delay |
| Two tests of `create_abort_task` / `_handle_batch_output` alone that already pass on the starting code | Dropped | They do not touch the changed behaviour and pin a helper |
| (none) | Added, pass on the starting code: a stream whose client stays is complete, ends with `[DONE]`, sends no abort, leaves no state (spec 2.3 and 2.4); a finished request whose id was taken by a new request is not aborted when the old response fails, and the new one still streams to its end; a non-streaming request reported as disconnected is still aborted | Guards against "abort always", against aborting by id without checking who owns it, and against removing the existing check |
| `CustomTestCase` (retries, CI registration) | plain `unittest.TestCase` | No retries in a check |

Kept from upstream in substance: write failure aborts and releases state;
`http.disconnect` message aborts (passes on the starting code); a finished
`"job"` does not abort `"job-1"` (passes on the starting code).

Every wait is bounded by counting event-loop turns; there is no wall-clock
assertion. A 60-second limit per test exists only to stop a solution that
hangs.

## Checks against partial, wrong and different-but-correct solutions

Run in the scratch clone, same environment and test file.

| Variant | Result observed |
|---|---|
| No change | 6 failed, 6 passed |
| Only the `serving_chat.py` half of the reference | 2 failed (the two "reported disconnect" tests), 10 passed |
| Only the `tokenizer_manager.py` half of the reference | 4 failed (the four write-failure tests), 8 passed |
| Shortcut: close the body iterator at the end of the response and, in the handler's `finally`, abort by id whenever the id is present | 1 failed (`..._new_request_reusing_its_id`), 11 passed |
| A correct solution built differently from the reference: plain ASGI wrapper around an ordinary `StreamingResponse`, abort only if the request's own state object is still registered, disconnect asked in the chat handler, `tokenizer_manager.py` untouched | 12 passed |
| Full reference patch | 12 passed (3 of 3 runs here, 3 of 3 in the image) |

## What the instruction reveals

The symptom, the five required behaviours, how a web server reports a lost
client (`send` raising `OSError`, `http.disconnect`, `is_disconnected()`), that
the ASGI spec version in the scope varies, prefix matching of aborts and id
reuse, and the entry points the tests call. It does not say why the engine is
not told (what the web framework does with the response generator and with the
background task), nor where or how to fix it. Requirement 2 (ask
`is_disconnected()` for streaming requests too) does state one half of the
upstream change as a requirement; without stating it, a solution that only
handles write failures could not be told to be incomplete.

## Not covered

- No real web server, socket or engine: the ASGI call is simulated, the engine
  is a recorder. That Uvicorn really raises `OSError` from `send` after a
  disconnect was not checked here.
- Only the chat endpoint. The completions and `/generate` endpoints build
  their streaming responses the same way; the upstream change did not touch
  them and neither does the check.
- Batch requests (several ids in one call), multi-worker front ends
  (`tokenizer_worker_num > 1`), background requests.
- The tests set up the tokenizer manager by assigning the attributes the
  current code reads. A solution that reads further attributes of the manager
  or of the request object in these paths could fail for that reason alone.
- A solution that keeps a long fixed delay before the abort passes, because
  the tests replace `asyncio.sleep`.
- GPU behaviour: not relevant, nothing here uses one.
- Exact dependency versions of the base commit other than torch.
- Found in a later audit (2026-12-12): when an old response ends *normally* after a new request has reused its
  id, the reference patch still aborts the new request (through the existing background task). The hidden tests do
  not cover that case, and requirement 4 of the instruction was narrowed to the client-left cases so that it does
  not ask for more than the reference does. The three evaluation runs of 2026-12-12 saw the earlier wording
  ("however its response ends"); the audit found their two failures fair under either wording.
