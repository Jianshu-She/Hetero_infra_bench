# Validation record: vllm-generate-derender-streaming

Result: **validated = yes**. Inside the task image the hidden check scores 0 on
the starting code and 1 on the reference solution (three runs out of three).

Date: 2026-12-12. Machine: Linux x86-64, CPU only (GPUs hidden with
`CUDA_VISIBLE_DEVICES=""`). Container runtime: Enroot.

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/63103, merged
  2026-11-02. It adds `stream: true` support to the `"derender"` output mode of
  `/inference/v1/generate` (the mode that parses generated tokens back into a
  chat message).
- `fix_commit` 7ff608a03c8682aac2e2ec393580afeda2af5d38 (squash commit),
  `base_commit` 6044ab06099025db08188dc44ffac45268f5b3bd (its only parent).
- Non-test change: 3 files, +196 / -49 lines
  (`vllm/entrypoints/scale_out/token_in_token_out/serving.py`, `protocol.py`,
  `vllm/renderers/online_derenderer.py`). `solution/reference.patch` is
  `git diff base fix -- vllm`; the test files and the two documentation files
  of the pull request are left out.
- Author, review and AI-assistance fields in `task.toml` are taken from
  `docs/candidates/vllm_serving.md` and the commit message (author Martin
  Hickey, sign-off only, no assistant trailer). The pull request page was not
  fetched again.

## Environment

`environment/setup.sh` / `image.env`: clone at `base_commit`, Python 3.12
virtual environment, `VLLM_USE_PRECOMPILED=1 uv pip install -e . pytest
pytest-asyncio pytest-timeout tblib`. Installed in the scratch environment:
vllm 0.33.0rc1.dev504+g6044ab060 (precompiled), torch 2.14.0+cu130,
transformers 5.22.2, tokenizers 0.23.3, pydantic 2.14.4, pytest 9.2.0.

Image: built with `harness/build_image.sh`, 9.61 GB (`.sqsh`).

Answer leak check: in a container made from the image,
`grep -rlE "GenerateDerenderStreamResponse|make_stream_processor|_close_result_generator" /opt --include=*.py`
finds nothing (these three names exist only in the fix). The environment's
site-packages holds only the metadata folder of the editable install, no
released copy of the package; `/opt/task/repo` has one commit ("starting
state").

## The check

`tests/run_tests.sh` runs `tests/test_generate_derender_stream.py` (34 tests)
with pytest from the test folder, with `VLLM_TARGET_DEVICE=cpu`, GPUs hidden,
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

No network, no weights, no server. The tests call
`ServingTokens.serve_tokens` directly. The engine is a mock whose `generate()`
yields prepared outputs. The tokenizer is a 40-word word-level tokenizer that
the test file itself builds and saves to a temporary folder (the upstream
tests download the `openai-community/gpt2` tokenizer instead; that is avoided
here). The derenderer is a real `OnlineDerenderer`; only its `parser`
attribute is set to a small test subclass of the repository's `Parser` class,
or to `None`.

### Results inside the image (`harness/score.sh`)

| Run | Patch | Result |
|---|---|---|
| val-base-vllm-generate-derender-streaming | empty | reward 0: `31 failed, 3 passed in 17.53s` |
| val-ref-vllm-generate-derender-streaming (1) | reference | reward 1: `34 passed in 17.72s` |
| val-ref-vllm-generate-derender-streaming (2) | reference | reward 1: `34 passed in 18.26s` |
| val-ref-vllm-generate-derender-streaming (3) | reference | reward 1: `34 passed in 18.84s` |

Logs: `results/validation/val-base-vllm-generate-derender-streaming/` and
`results/validation/val-ref-vllm-generate-derender-streaming/` (one
`score-HHMMSS/` folder per run).

On the starting code the 31 failures are assertion failures on the behaviour
(the handler answers `output_mode='derender' does not support stream=true.`,
or the chunk union rejects a derender chunk), not import errors. The 3 tests
that pass on the starting code guard existing behaviour: text-mode streaming,
tokens-mode streaming, non-streaming derender.

The same was seen outside the container in the scratch environment
(`31 failed, 3 passed` on base; `34 passed` three more times with the
reference, 18.1 to 18.4 s). No test asserts on wall-clock time; the waits are
upper limits of 10 to 20 s for things that normally take milliseconds.

## How the hidden tests differ from the pull request's tests

The pull request adds about 11 unit tests to
`tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py`, one
to `test_protocol.py`, and server tests in `test_derender_parity.py`.

- Kept as scenarios (rewritten): flush on a final output without token ids;
  abort without tokens; hidden reasoning hides token ids / logprobs / sampling
  mask; independent state with `n=2`; server without parser; invalid requests
  refused before generating; parser failure in mid-stream; no null keys in
  `delta`; the chunk union accepts derender chunks.
- Made independent of the reference's names:
  - The upstream helper replaces the derenderer by a mock and binds the
    reference's new method `OnlineDerenderer.make_stream_processor` onto it.
    Here a real `OnlineDerenderer` is used and no new name is called.
  - Upstream asserts `processor.parser.history_tool_call_cnt == 3` on the
    object returned by that new method. Here the test parser records the call
    to the existing interface method `set_history_tool_call_count`, and the
    tool call id seen by the client is checked.
  - Upstream imports the new class `GenerateDerenderStreamResponse`. Here
    chunks are validated through the existing union `GenerateStreamResponse`.
  - Upstream's failure test patches the module logger and asserts the text
    `"Failed to abort request %s."`, and asserts `engine.abort` was not
    called. Here both ways of stopping the engine (closing the generator or
    calling `engine.abort`) are accepted, no log text is checked, and instead
    the event loop must see no unhandled background-task error. The test also
    keeps a reference to the generator, so that garbage collection cannot
    close it on the solution's behalf.
  - Upstream compares one raw JSON substring (key order); here the parsed
    `delta` is compared.
- Added: parser receives every output in order including one with text but no
  token ids; reasoning deltas; an output with nothing to show produces no
  chunk, and the role then goes on the first chunk actually sent; finish
  reason and `tool_choice` rules (required, required + length, none, named);
  logprobs in chat shape with the chat cut, and equal to what non-streaming
  derender returns (three settings); usage chunks; `prompt_token_ids` on the
  first chunk only; a parser-less server needs no `parse_context`; three guard
  tests for existing behaviour.
- Dropped: the server tests in `test_derender_parity.py` (they start a real
  model server) and the removed `derender-stream` case of
  `test_serving_tokens.py` (also a server test).
- The pull request's own test files were not run here (they need the gpt2
  tokenizer download).

## Second solution and shortcut solutions

All run in the scratch environment; the second solution also in the image.

- **Independent second solution** (written for this validation, about 300 diff
  lines): does not touch `online_derenderer.py`, does not use the
  repository's shared per-chunk stream processor, keeps per-choice state in
  plain dictionaries inside `serving.py`, calls `parse_delta` itself, uses
  different class names in `protocol.py` and a different way to drop null
  delta fields, and stops the engine with `engine.abort(...)` in a guarded
  background task instead of closing the generator. Result: `34 passed`
  (scratch) and reward 1 in the image (`34 passed in 17.48s`).
- Shortcuts, each made from the reference by removing one part:

| Variant | Result |
|---|---|
| engine request not stopped after a mid-stream failure | 2 failed, 32 passed |
| engine stopped inline (awaited before the error event) | 2 failed, 32 passed |
| one parser shared by all choices | 2 failed, 32 passed |
| hidden-reasoning rule ignored | 3 failed, 31 passed |
| chunks with nothing to show still sent | 2 failed, 32 passed |
| history tool call count not passed to the parser | 2 failed, 32 passed |
| role on every chunk | 10 failed, 24 passed |
| logprobs without the chat `top_logprobs` cut | 4 failed, 30 passed |
| parser ignored, text sent as content | 15 failed, 19 passed |

- Removing only the 400 refusal (so that the request falls through to the
  existing text streaming code) is the starting code plus one line; it cannot
  pass because the choices then have no `delta`.

## Not covered / known limits

- No real tool or reasoning parser is run. The test parser is a subclass of
  `Parser` that follows simple text rules, so mistakes that only show with a
  real parser (for example wrong `chat_template_kwargs` passed to its
  constructor) are not caught. The reference passes the context's
  `chat_template_kwargs` as they are; the second solution does the same.
- One variant of the reference still passes: not sending an engine output
  that has no token ids, no text and no finish reason to the parser after
  the choice has produced tokens. With the test parser this makes no visible
  difference, and the instruction does not demand it.
- The instruction states the interface the tests rely on: the `parser`
  attribute, construction "with the same arguments the repository already
  uses", `set_history_tool_call_count`, one `parse_delta` call per engine
  output. It says the result must equal chat completions streaming, which
  points towards the existing shared code without naming it. This is a hint.
- The instruction names the two accepted ways of stopping the engine after a
  failure. Without that, the requirement could not be checked fairly.
- A solution that awaits the stop in a `finally` after `[DONE]` fails,
  because the stream then does not end while the stop is blocked. The
  instruction says so ("must not delay ... the end of the stream").
- Not run with a real engine, a real model or over HTTP. The route function
  in `api_router.py` is not exercised.
- Setup depends on the project's wheel server still offering the pre-built
  binary parts for this commit.
