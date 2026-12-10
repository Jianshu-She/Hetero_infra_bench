# Validation record: vllm-kimi-k3-streaming-tool-arguments

Result: **validated = yes** (check fails on the starting code, passes on the
reference solution, both observed on 2026-12-09 on a Linux x86-64 machine,
CPU only, Python 3.12).

## Source

- Pull request: https://github.com/vllm-project/vllm/pull/67021
  "[Frontend][ToolParser] Stream Kimi K3 tool arguments incrementally"
- `fix_commit` 99b0b0b0f34adf48122e54396448950d72efb0fe (squash commit on main,
  2026-11-24), `base_commit` = its only parent
  04b920eca4173e64fb7564dd814fbd4096fde961.
- The change touches two files: `vllm/tool_parsers/kimi_k3_tool_parser.py`
  (+189 / -37, the reference solution) and
  `tests/tool_use/test_kimi_k3_tool_parser.py` (the hidden test).
- Human author: checked with `git log` (author "Sherif Waly
  <sherif.waly@mistral.ai>", co-author trailer names a second person) and with
  the pull request web page, whose embedded metadata has
  `"author":{"isAgent":false,...,"login":"SherifWaly"}`. The GitHub API was not
  used. This shows the author is not a bot account; it cannot show whether an AI
  assistant was used while writing.

## What was run

Everything below was run from a fresh directory using only the files in this
package.

```
export WORK_DIR=<empty scratch directory>
bash environment/setup.sh          # 54 s here with a warm uv download cache
cd $WORK_DIR/vllm
bash <package>/tests/run_tests.sh  # BEFORE
git apply <package>/solution/reference.patch
bash <package>/tests/run_tests.sh  # AFTER (run twice)
```

How the environment is built (see `environment/setup.sh`): blob-less clone of
vLLM, checkout of `base_commit`; `uv venv --python 3.12`;
`uv pip install vllm==0.34.0 pytest`. 0.34.0 is the nearest released wheel
before the base commit (`git describe` of the fix commit is
`v0.34.1rc0-11-g99b0b0b0f3`). The wheel is used only for third-party
dependencies and compiled extension modules: its `*.so` files and `_version.py`
are symlinked into the checkout (all git-ignored paths) and the checkout is put
first on `PYTHONPATH`, so the Python code under test is the checkout. The
setup script asserts this. The compiled modules are needed only because
importing `vllm` on a machine with NVIDIA drivers loads one of them; the tests
do not exercise them. `environment/freeze.txt` is the exact package list that
was installed (202 packages; e.g. torch 2.14.0, pydantic 2.14.4,
regex 2026.12.8) since `setup.sh` itself pins only the vLLM version.

The check runs with `CUDA_VISIBLE_DEVICES=` (empty). No GPU, no model weights,
no tokenizer download: the tests use a small fake tokenizer.

## Observed results

BEFORE (starting code, exit status 1):

```
FAILED test_kimi_k3_tool_parser.py::test_streaming_split_markers_do_not_leak
FAILED test_kimi_k3_tool_parser.py::test_streaming_string_arguments_before_call_closes
FAILED test_kimi_k3_tool_parser.py::test_streaming_does_not_emit_partial_typed_arguments
FAILED test_kimi_k3_tool_parser.py::test_streaming_unclosed_argument_respects_call_boundary[string]
FAILED test_kimi_k3_tool_parser.py::test_streaming_stops_at_tools_close[1]
FAILED test_kimi_k3_tool_parser.py::test_streaming_stops_at_tools_close[3]
FAILED test_kimi_k3_tool_parser.py::test_streaming_stops_at_tools_close[7]
FAILED test_kimi_k3_tool_parser.py::test_streaming_stops_at_tools_close[4096]
FAILED test_kimi_k3_tool_parser.py::test_chat_stream_processor_streams_kimi_k3_tool_arguments
9 failed, 90 passed in 7.78s
```

AFTER (`solution/reference.patch` applied, exit status 0, two runs, same result):

```
99 passed in 7.63s
99 passed in 7.68s
```

Time for one check: about 10 seconds wall clock (8 s of tests plus imports).

The 90 tests that already pass before the change cover the non-streaming
method, reply-text handling and request validation; they act as regression
tests (the instruction says these must keep working).

## Hidden test file

`tests/test_kimi_k3_tool_parser.py` is the file
`tests/tool_use/test_kimi_k3_tool_parser.py` exactly as it is at `fix_commit`
(no edits). `run_tests.sh` runs it from the package directory with
`--rootdir` set there, so the repository's own `tests/conftest.py` is not
loaded and the agent's edits to the repository's test files cannot affect the
check.

## Check against trivial solutions

- No change / no-op change: the starting code is exactly that case and fails
  (9 failures above). Observed.
- Switching the feature off: there is no flag or setting involved; the old
  behaviour (send the call only when it closes) is what fails. Returning no
  tool calls at all, or `None`, fails the same tests plus the 63
  parametrised `test_streaming_call_boundaries` cases. Reasoned from the test
  code, not run.
- Hard-coding: not practical. The tests feed nine different outputs at seven
  chunk sizes (1 to 4096 characters) and compare the concatenated streamed
  arguments with what the non-streaming method returns, and separately test
  truncated output, early call close, early channel close and a value of 4096
  characters. Reasoned, not run.
- A half-measure (send the name early, then all arguments when the call
  closes) would fail `test_streaming_string_arguments_before_call_closes`,
  `test_streaming_does_not_emit_partial_typed_arguments` and the stream
  processor test. Reasoned, not run.

## Not verified / known weak points

- Only the reference solution was run against the hidden tests. Nobody has yet
  tried to solve the task from `instruction.md` alone, so it is not confirmed
  that the instruction is sufficient for an independent implementation to pass.
  Three tests assert the exact pieces sent per step
  (`test_streaming_split_markers_do_not_leak` expects exactly 3 tool-call
  deltas, `test_streaming_does_not_emit_partial_typed_arguments` and
  `test_chat_stream_processor_streams_kimi_k3_tool_arguments` expect exact
  fragments). Rules 1, 3, 4 and 8 of the instruction were written to pin this
  down, and include one worked example; a correct-in-spirit solution that
  groups pieces differently (for example sends `{` in a separate delta from
  the name within the same step) could still fail these three tests. If that
  is judged too strict, relax those three assertions to compare concatenated
  arguments only.
- Instruction rule 10 (no re-parsing of completed calls) is not checked by the
  hidden tests; the upstream change removed the old test that counted decodes.
- The visible repository still contains the old version of the same test
  file, including two tests that describe the old behaviour. The instruction
  tells the agent this. The agent can see the test helpers there but not the
  new tests.
- Docker was not used (not available on this machine); there is no Dockerfile.
- `setup.sh` depends on PyPI still serving `vllm==0.34.0` and compatible
  dependency versions; use `environment/freeze.txt` to pin if this drifts.
- Python 3.12 only; other versions not tried.

## Candidates considered and rejected

About 45 non-Rust vLLM entries at the top of `serving__implement.tsv` were
looked at (title, author, list of changed files and line counts from
`git show --stat`); the chosen change was read in full. For the rejected ones
below the reason comes from the title and file list, not from a full read of
the diff, unless stated.

| PR | Title (short) | Why not |
|---|---|---|
| vllm, all "[Rust Frontend]" entries (about a third of the list) | Rust HTTP/gRPC front end | Truly serving, but needs a Rust build of the front end to test; set aside in favour of a pure-Python check for this first sample. Worth mining later. |
| vllm 71191 | min_tokens in Responses API | Two-line change. |
| vllm 63896 | thinking_token_budget in Responses API | Three-line change. |
| vllm 68904, 67765 | bound batch size / model name in errors | Three- to five-line changes. |
| vllm 70216 | return_documents in rerank | About 24 lines; test is an "online" test that starts a real server with a model. |
| vllm 66853 | log outputs for batched chat | 10-line change. |
| vllm 64097 | /v1/completions in run-batch | Good fit (39 lines, unit tests); runner-up. Smaller and less streaming-specific than the chosen one. |
| vllm 66156 | reasoning_content/join in response templates | Plausible (75 lines, pure Python); it is a template mini-language feature, less clearly "request-level" than streaming. Second runner-up. |
| vllm 48121 | expose KV cache group metadata | Mis-sorted: engine/core client plumbing, i.e. Runtime, not serving. |
| vllm 51006, 62525 | MoE "router" changes | Mis-sorted: model-internal routing kernel (Operator). |
| vllm 67335 | several structured-output backends | Mis-sorted: lives in the engine's structured-output manager (Runtime). |
| vllm 63369 | TorchCodec image decoding | Mis-sorted: media decoding and requirements files. |
| vllm 63692 | stop preload groups when daemon exits | Mis-sorted: weight preloading (Communication and storage). |
| vllm 70913 | Azure Blob Storage for tensor refs | Mostly storage transport (Communication and storage); needs cloud mocks. |
| vllm 61544 | cross-machine snapshot | Over 900 lines, snapshot/restore, not request-level. |
| vllm 70307, 68344 | move defaults into renderer / tri-state flag | Refactors. |
| vllm 69939, 69967, 69852, 69969, 68249, 68907, 64503 | "[Security] bound ..." series | Input-limit hardening; closer to Debug than Implement, and several are spread over many files with online tests. |
| vllm 69211, 35508 | Responses API tool search / input normalisation | Serving, but 500+ lines across protocol files; description would be very long. |
| vllm 60542 | generate: logprobs as engine rows | 800+ lines, largely an optimisation/refactor. |
| vllm 63103 | stream derender on /generate | Good serving/streaming content, but 9 files and a parity test against other components; heavier to describe. |
| vllm 65779 | stream diarized_json transcriptions | Half of the change is a specific audio model implementation; tests need audio processing. |
| vllm 64027 | output logprobs for gpt-oss | Plausible; 7 files and depends on the harmony parser package; not tried. |
| vllm 62728, 65216 | new parsers on the parser engine | Mostly adding a new model format (port-like), tied to trace fixtures. |
| vllm 50265, 59371, 70011, 68135, 57796, 65018, 67348, 66478 | fault tolerance, RL weight check, scale-out /generate changes, limits, flag default | Cross Python and Rust or several subsystems, or are flag-default changes; tests partly end-to-end. |
| sglang entries | (not examined beyond titles) | The chosen vLLM change met all criteria first; the top sglang entries were Rust router/server or diffusion changes. |
