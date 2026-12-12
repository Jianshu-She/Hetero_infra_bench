# vLLM candidates for the inference-serving layer

Source repository: https://github.com/vllm-project/vllm
Search date: 2026-12-12 (repository head at that time: `c6a0f5563f33f071335ab1956f5b27dbfa4b9102`).

This file lists 23 merged pull requests that could become benchmark tasks for the inference-serving layer
(request handling and response delivery: streaming, cancellation, protocol, routing across workers, timeouts,
backpressure, shutdown). It is a search result, not a set of finished tasks.

## How the list was made

- A local clone of the repository was searched with `git log` over the serving code (`vllm/entrypoints/`,
  `vllm/v1/engine/async_llm.py`, `vllm/v1/engine/output_processor.py`, `vllm/v1/engine/admission_control.py`,
  `rust/`), first for the last ~4 months and then for the last ~12 months.
- The non-test part of the diff was read for every candidate listed here.
- Author, account type, approving reviewers, merge time and the "AI assistance" statement were read from the
  public GitHub REST API (pull request and reviews endpoints).
- Already used elsewhere in the benchmark and therefore excluded: vLLM PRs 67021, 11100, 70454, 57299.

## What was not verified (applies to every candidate)

- No test was run and no environment was built. Whether the check fails on the base commit and passes on the
  fix commit is unconfirmed for all 23.
- "Needs GPU?" is judged from reading test imports and fixtures, not from running anything.
- "Human review on record" means at least one non-bot account gave an APPROVED review. The review threads were
  not read, so the depth of review is unknown. Under the current policy this is recorded only; it is not used
  to rank or exclude.
- "AI declared" is taken from co-author trailers on the merge commit and from the PR description (free text or
  the ticked "AI assistance was used" checkbox). "No" means nothing was declared, not that no assistant was used.
- Sizes count added/removed lines outside `tests/`, `docs/` and `examples/`. For Rust changes, test modules
  that live inside source files are included in the count.
- Merge dates are UTC, from the API.
- For some candidates the upstream test file also contains older tests that need a running server, a GPU or
  large weights. Where noted, the new tests would have to be copied into a standalone file. This extraction was
  not attempted.

## Summary table

"Check" says where the hidden test would come from: "tests in PR" (possibly after extraction or light rewriting,
see the section) or "must be written by us".

| # | PR | Kind | Merged | Non-test size | Difficulty | Needs GPU? | AI declared | Human review on record | Check |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [58942](https://github.com/vllm-project/vllm/pull/58942) | debug | 2026-10-15 | 3 files, +42/−11 | hard | no | yes | yes | tests in PR (one needs extraction) |
| 2 | [56617](https://github.com/vllm-project/vllm/pull/56617) | debug | 2026-11-19 | 2 files, +79/−12 | hard | no | yes | yes | tests in PR |
| 3 | [60723](https://github.com/vllm-project/vllm/pull/60723) | implement | 2026-10-09 | 3 files, +147/−4 | hard | no | yes | yes | tests in PR |
| 4 | [62967](https://github.com/vllm-project/vllm/pull/62967) | debug | 2026-10-31 | 1 file, +117/−4 | hard | no | yes | yes | tests in PR |
| 5 | [63103](https://github.com/vllm-project/vllm/pull/63103) | implement | 2026-11-02 | 3 files, +196/−49 | medium-hard | no | no | yes | tests in PR (drop server tests) |
| 6 | [61947](https://github.com/vllm-project/vllm/pull/61947) | debug | 2026-10-17 | 3 files, +239/−239 | medium-hard | no | yes | yes | tests in PR (need extraction/rewrite) |
| 7 | [58941](https://github.com/vllm-project/vllm/pull/58941) | debug | 2026-10-15 | 2 files, +55/−2 | medium | no | yes | yes | tests in PR (needs rewrite) |
| 8 | [64674](https://github.com/vllm-project/vllm/pull/64674) | optimize | 2026-10-31 | 2 files, +65/−3 | medium | no | yes | yes | tests in PR; timing check to be added |
| 9 | [52505](https://github.com/vllm-project/vllm/pull/52505) | implement | 2026-10-20 | 1 file, +360/−136 | hard | not confirmed | yes | yes | tests in PR (select new ones) |
| 10 | [69500](https://github.com/vllm-project/vllm/pull/69500) | optimize | 2026-11-24 | 1 file, +37/−60 | medium | no | yes | yes | must be written by us |
| 11 | [70361](https://github.com/vllm-project/vllm/pull/70361) | port | 2026-12-01 | ~13 files, ~+786/−10 | medium-hard | no | yes | yes | tests in PR (Rust) |
| 12 | [62164](https://github.com/vllm-project/vllm/pull/62164) | debug | 2026-10-21 | 2 files, +44/−10 | medium-hard | no | yes | yes | tests in PR |
| 13 | [59307](https://github.com/vllm-project/vllm/pull/59307) | debug | 2026-09-30 | 3 files, +86/−73 | medium | no | no | yes | tests in PR |
| 14 | [49445](https://github.com/vllm-project/vllm/pull/49445) | implement | 2026-08-31 | 15 files, +225/−34 | medium-hard | no | no | yes | tests in PR (one needs extraction) |
| 15 | [54746](https://github.com/vllm-project/vllm/pull/54746) | implement | 2026-09-15 | 4 files, +95/−6 | medium | no | no | yes | tests in PR |
| 16 | [51034](https://github.com/vllm-project/vllm/pull/51034) | implement | 2026-08-24 | 4 files, +93/−2 | medium | no | yes | yes | tests in PR |
| 17 | [59324](https://github.com/vllm-project/vllm/pull/59324) | debug | 2026-10-15 | 8 files, +99/−57 | medium | no | no | yes | tests in PR (some need extraction) |
| 18 | [56249](https://github.com/vllm-project/vllm/pull/56249) | debug | 2026-09-15 | 3 files, +24/−8 | medium | not confirmed (offline test) | yes | yes | tests in PR |
| 19 | [39626](https://github.com/vllm-project/vllm/pull/39626) | debug | 2026-04-14 | 1 file, +83/−5 | medium-hard | no | no | yes | tests in PR |
| 20 | [44303](https://github.com/vllm-project/vllm/pull/44303) | debug | 2026-07-08 | 1 file, +15/−1 | medium | no | no | yes | tests in PR |
| 21 | [41266](https://github.com/vllm-project/vllm/pull/41266) | debug | 2026-05-10 | 1 file, +93/−54 | medium | no | yes | yes | tests in PR |
| 22 | [63345](https://github.com/vllm-project/vllm/pull/63345) | debug | 2026-10-24 | 4 files, +76/−18 | medium (low end) | no | no | yes | tests in PR |
| 23 | [56914](https://github.com/vllm-project/vllm/pull/56914) | implement | 2026-11-25 | 26 files, +297/−31 | medium | no for unit level | yes | yes | mostly must be written by us |

Kinds: debug 13, implement 7, optimize 2, port 1.

Numbers 1–12 are the first search pass, ranked by engineering substance and checkability. Numbers 13–23 come
from the widened search and are ranked among themselves; they are not all weaker than 1–12 (13–16 are
comparable to 5–8).

Commits that are close in time and could share one environment: 1, 3, 4, 5, 6, 7, 8, 9, 12, 13, 17, 22
(2026-09-30 to 2026-11-02); 2, 10, 23 (late November 2026); 14, 15, 16, 18 (late August to mid September 2026).
Numbers 19, 20 and 21 are older and would each need their own environment. Number 11 needs a Rust toolchain.

## Candidates

### 1. PR 58942 — Terminate streaming sessions on ABORT/ERROR and prevent zombie sessions

- Link: https://github.com/vllm-project/vllm/pull/58942
- Merged: 2026-10-15
- Fix commit: `146350155321de06d178f50a5d5fff7afaad0128`
- Base commit: `766c837bd535160dd52f8c3cc61f8a1782c847d4`
- Kind: debug. Size class: multi-file. Non-test size: 3 files, +42/−11 (`vllm/v1/engine/async_llm.py`,
  `core_client.py`, `output_processor.py`).
- People: author sawsa307 (user account, contributor); approved and merged by njhill.
- Problem: some requests send their input as a stream of chunks (realtime sessions). An abort or an error on
  such a request was treated like an ordinary "end of chunk", so the session never ended. The task feeding
  input kept sending chunks and a final request, which re-created request state that nobody cleaned up. With
  several engine replicas behind the load-balancing client, the abort was sent only to the replica the session
  was routed to, although a chunk already in flight could have re-created the session on another replica.
- Check: the PR adds mock-based unit tests in `tests/v1/engine/test_output_processor.py`,
  `tests/v1/streaming_input/test_async_llm_streaming.py` and `tests/v1/engine/test_engine_core_client.py`.
  They build objects without starting an engine. No GPU and no model weights for the new tests.
- Difficulty: hard. Three components must cooperate, the fix depends on an ordering argument, and the root
  cause is not visible from the symptom.
- AI assistance: declared in the PR description ("prepared with AI assistance"); no model trailer on the commit.
- Risks: `test_engine_core_client.py` skips itself on machines without CUDA and loads a gated tokenizer
  (`meta-llama/Llama-3.2-1B-Instruct`) at import, so its new test must be copied to a standalone file. The
  shared `conftest.py` of that test folder loads a small tokenizer. Tests touch private attributes, so the
  instruction has to describe the behaviour carefully without naming the fix.

### 2. PR 56617 — Release cached queries when Flash scoring is cancelled

- Link: https://github.com/vllm-project/vllm/pull/56617
- Merged: 2026-11-19
- Fix commit: `d33bfeef40edb158ddae320038737ee7923ad66f`
- Base commit: `d2da27eb2defb88377636fba83d9a41ad35bf44d`
- Kind: debug. Size class: multi-file. Non-test size: 2 files, +79/−12
  (`vllm/entrypoints/pooling/base/serving.py`, `vllm/entrypoints/pooling/scoring/serving.py`).
- People: author shaohuaxi (contributor); reviewed by taneem-ibrahim (changes requested, later approved);
  merged by yewentao256; 39 discussion comments.
- Problem: one kind of scoring request runs in two stages: first the queries are encoded and kept in a cache
  inside the engine, then the documents are scored against them. If the client disconnected or one
  sub-request failed, the cached queries were not released and engine requests kept running. The cleanup code
  could itself be cancelled, could wait forever, and ran before the tasks producing results had stopped.
- Check: 4 new async unit tests in `tests/entrypoints/pooling/scoring/test_late_interaction_serving.py`, with a
  mocked engine client. CPU only, no weights (imports torch).
- Difficulty: hard. Needs correct handling of asyncio cancellation, repeated cancellation, and the order in
  which tasks are stopped and resources released.
- AI assistance: declared (Codex co-author trailer, checkbox ticked).
- Risks: one test exercises a cleanup timeout, so timing could be flaky on a loaded machine. Tests refer to
  private helper names.

### 3. PR 60723 — Accept each connection on the least loaded API worker

- Link: https://github.com/vllm-project/vllm/pull/60723
- Merged: 2026-10-09
- Fix commit: `fa312090cb1d972aa96f6b0ea174b7a32b4b0548`
- Base commit: `81d9c45e4b87b8abc82fd69f81be306f5ceae49a`
- Kind: implement. Size class: multi-file. Non-test size: 3 files, +147/−4
  (`vllm/entrypoints/launchers/launcher.py`, `launchers/api_server/entry.py`, `vllm/v1/utils.py`).
- People: author hao-aaron (collaborator); approved and merged by njhill.
- Problem: when the server runs several API worker processes on one listening socket, whichever process wakes
  first accepts all waiting connections, so some workers are overloaded while others idle. The feature makes
  each worker publish how many connections it has open in a small shared array and wait briefly before
  accepting when another worker is less loaded. This needs a custom accept loop on top of the web server
  library, must not let a slow TLS handshake block further accepts, and must shut down cleanly.
- Check: new file `tests/entrypoints/launchers/test_balanced_accepts.py` (218 lines): a tiny web app, real
  local sockets, several spawned processes, no engine. CPU only, no weights.
- Difficulty: hard. Requires knowledge of sockets, the event loop and multi-process coordination.
- AI assistance: declared (Claude co-author trailer, checkbox ticked).
- Risks: the balance test is statistical and uses millisecond waits, so it may be flaky under load. The test
  fixes the constructor interface (`NoSignalServer(config, peer_loads=(array, index))`); the instruction must
  state this interface without describing the algorithm.

### 4. PR 62967 — [gRPC] Drain in-flight RPCs and engine work within --shutdown-timeout

- Link: https://github.com/vllm-project/vllm/pull/62967
- Merged: 2026-10-31
- Fix commit: `5a233286c6318c6fa579d3aac02860f64fa28742`
- Base commit: `2b009fc6d1493a9a1ad19f4d0c7230b7e6b7e63a`
- Kind: debug (could also be framed as implement). Size class: single point. Non-test size: 1 file, +117/−4
  (`vllm/entrypoints/launchers/grpc_server.py`).
- People: author mrn3088 (contributor); approved and merged by njhill.
- Problem: when the gRPC server received a stop signal it gave open calls a fixed 5 seconds and then stopped
  the engine, ignoring the configured shutdown timeout. Requests that were still queued or being prepared
  were rejected, and long calls were cut off. The fix counts open calls (not counting long-lived subscription
  streams), keeps the engine serving until nothing is left or the deadline passes, and then stops the engine
  and cancels remaining calls in the right order.
- Check: new file `tests/entrypoints/launchers/test_grpc_shutdown.py` (8 tests) with a fake engine object and
  a real in-process gRPC server. CPU only, no weights.
- Difficulty: hard. Shutdown ordering with several edge cases (zero timeout, second signal, subscription
  streams, a request still in preprocessing).
- AI assistance: declared (Claude co-author trailer; the description says an assistant drafted the patch).
- Risks: the tests are skipped unless the `grpc` and `smg_grpc_servicer` packages are installed, so the image
  must contain them. Tests measure wall-clock time. Tests call a private function `_drain_and_stop`.

### 5. PR 63103 — Stream derender on /inference/v1/generate

- Link: https://github.com/vllm-project/vllm/pull/63103
- Merged: 2026-11-02
- Fix commit: `7ff608a03c8682aac2e2ec393580afeda2af5d38`
- Base commit: `6044ab06099025db08188dc44ffac45268f5b3bd`
- Kind: implement. Size class: multi-file. Non-test size: 3 files, +196/−49
  (`vllm/entrypoints/scale_out/token_in_token_out/serving.py`, `protocol.py`,
  `vllm/renderers/online_derenderer.py`).
- People: author hickeyma (contributor); approved and merged by DarkLight1337.
- Problem: the token-level generate endpoint has an output mode that turns generated tokens back into a chat
  message (reasoning text, tool calls, content). That mode refused streaming. The feature adds streaming for
  it: separate parser state for each of the `n` choices, the role sent once, token ids and log-probabilities
  hidden while reasoning is hidden, empty chunks dropped, and the engine request aborted in the background
  when parsing fails in the middle of a stream.
- Check: about 10 new unit tests in
  `tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py` with a mocked engine. The file uses
  the `openai-community/gpt2` tokenizer (small download). CPU only.
- Difficulty: medium-hard. A streaming state machine with many edge cases; the base commit already contains a
  shared per-chunk processor that can be reused.
- AI assistance: not declared (checkbox left unticked).
- Risks: additional tests in `tests/entrypoints/scale_out/derender/test_derender_parity.py` start a real
  server and must be left out. The PR's documentation changes describe the feature.

### 6. PR 61947 — Preserve Cohere and Anthropic streaming errors

- Link: https://github.com/vllm-project/vllm/pull/61947
- Merged: 2026-10-17
- Fix commit: `5be4266f5c7c10c69e4be5f3ec01d6a1d8bae9a1`
- Base commit: `90d6d871d6700dd229a76b788bf0dca22bab6c70`
- Kind: debug. Size class: multi-file. Non-test size: 3 files, +239/−239
  (`vllm/entrypoints/anthropic/serving.py`, `cohere/serving.py`, `openai/chat_completion/serving.py`).
- People: author KuanJia (contributor); approved and merged by DarkLight1337.
- Problem: the Anthropic-style and Cohere-style endpoints were built by re-reading the text frames of the
  OpenAI-style stream. When an error happened in the middle of a stream, its message was lost, content blocks
  that were open were not closed, and no proper end event was sent. The fix splits the chat stream generator
  into one that yields typed chunk objects and a thin layer that turns them into text frames, and makes both
  converters read the typed chunks.
- Check: new unit tests in `tests/entrypoints/cohere/test_serving_streaming.py` and
  `tests/entrypoints/anthropic/test_anthropic_messages_conversion.py` (fake generators, no server), plus three
  in `tests/entrypoints/openai/chat_completion/test_serving_chat.py`. CPU only for the new tests.
- Difficulty: medium-hard. A refactor across three protocol adapters that must keep the normal output
  unchanged.
- AI assistance: declared (Codex co-author trailer, checkbox ticked).
- Risks: `test_serving_chat.py` also holds tests that start a real server with a 20B model, so the new tests
  must be copied out. Tests call the new method name `chat_completion_stream_generator_raw`, which reveals the
  design; they would need rewriting to check only the emitted events.

### 7. PR 58941 — Preserve streaming chunk boundaries in RequestOutputCollector

- Link: https://github.com/vllm-project/vllm/pull/58941
- Merged: 2026-10-15
- Fix commit: `957d512e96d515241ab01624ca33e1e2989e8988`
- Base commit: `a9e90b9d1df255643fd0e600c8be182052bb6a75`
- Kind: debug. Size class: multi-file. Non-test size: 2 files, +55/−2 (`vllm/v1/engine/async_llm.py`,
  `output_processor.py`).
- People: author sawsa307 (contributor); approved and merged by njhill; 11 review comments.
- Problem: each request has a small buffer between the engine and the code that writes the response. When the
  writer is slower than the engine, waiting outputs are merged into one. For requests with streamed input,
  this merge wiped out the marker that says "this input chunk is finished" (a finish reason on an output that
  is not the last one), so the client never saw the boundary.
- Check: one new async unit test in `tests/v1/engine/test_output_processor.py`. Pure Python, no model for the
  test itself.
- Difficulty: medium. The cause only shows when the consumer is slow; the fix is small.
- AI assistance: declared in the PR description (a coding assistant was used).
- Risks: the test imports the new class name `StreamingInputOutputCollector`, which gives the solution shape
  away; the hidden test must be rewritten to go through the engine front end, or the instruction must name the
  class. This change is one commit away from candidate 1 and edits the same files, so use one of the two, or
  build one on top of the other.

### 8. PR 64674 — Decode streamed custom-tool input incrementally

- Link: https://github.com/vllm-project/vllm/pull/64674
- Merged: 2026-10-31
- Fix commit: `8777b4c86ce89ba21cb8376621ad8a7d7a9a1a59`
- Base commit: `8ecf86ba83c547ea33eb5c75ffa88004c86cab2a`
- Kind: optimize. Size class: multi-file. Non-test size: 2 files, +65/−3
  (`vllm/entrypoints/openai/responses/streaming_events.py`, `responses/utils.py`).
- People: author vMaroon (contributor); approved and merged by sfeng33.
- Problem: while streaming a custom tool call in the Responses API, every new piece of text caused the whole
  accumulated argument string to be decoded again, so the cost grew with the square of the argument length.
  The fix decodes only the new tail and has to handle escape sequences and two-part Unicode characters that
  are split across pieces, falling back to a full decode when it cannot be sure.
- Check: two tests in `tests/entrypoints/openai/responses/test_streaming_events.py`: the streamed result equals
  the full decode for many inputs, and the full decoder is not called once per piece. A timing check on a long
  argument could be added by us. CPU only, no model.
- Difficulty: medium. The difficulty is in the edge cases of escaping.
- AI assistance: declared (description says an assistant did analysis, change and tests).
- Risks: the "not called per piece" test depends on function names; a timing check that compares a short and a
  long input is more neutral.

### 9. PR 52505 — Write run-batch responses incrementally instead of at the end

- Link: https://github.com/vllm-project/vllm/pull/52505
- Merged: 2026-10-20
- Fix commit: `8dfbeeeac999e637252e56d79cf25e781b0b24e2`
- Base commit: `bc01c069221889cdf293b0809371f6402fe46935`
- Kind: implement. Size class: single point (one large file). Non-test size: 1 file, +360/−136
  (`vllm/entrypoints/launchers/run_batch.py`).
- People: author fangchenli (contributor); approved and merged by DarkLight1337; 45 commits.
- Problem: the offline batch runner kept every response in memory and wrote the output file only at the end.
  A crash lost all work and memory grew with the batch. The feature limits how many requests are in flight,
  writes responses in input order as soon as they are ready, cancels running requests when one fails, keeps
  what was already written, and uploads to a URL only once.
- Check: about 20 new unit tests in `tests/entrypoints/launchers/test_run_batch.py` using temporary files and a
  patched dispatch function. It was not confirmed that none of the new tests needs a model.
- Difficulty: hard. Combines backpressure, ordering and failure handling.
- AI assistance: declared (Claude co-author trailer).
- Risks: the test file lists several model names at the top and its older tests need weights, so only the new
  tests should be used. This is a batch front end, not online serving; whether it belongs to this layer is a
  judgement call.

### 10. PR 69500 — Drain the incremental lexer in linear time

- Link: https://github.com/vllm-project/vllm/pull/69500
- Merged: 2026-11-24
- Fix commit: `8d232b04a616acc1e24c4b05da4d50a11d9220eb`
- Base commit: `9bb2b593b92bc309c71b8eb78878b82dd27c1079`
- Kind: optimize. Size class: single point. Non-test size: 1 file, +37/−60
  (`vllm/parser/engine/incremental_lexer.py`).
- People: author vMaroon (contributor); approved and merged by sfeng33.
- Problem: the component that splits streamed model output into markers and plain text (used for tool calls
  and reasoning while streaming) copied its whole buffer and re-added its token counts for every piece it
  produced. Processing a long buffer therefore took time proportional to the square of its length.
- Check: the PR adds no tests. We would write one: existing parser tests must still pass (same output), plus a
  timing test that compares a buffer of size N with one of size 4N. CPU only.
- Difficulty: medium. Behaviour must stay identical, including the rule that waits for more input when the
  buffer could still become a longer marker.
- AI assistance: declared (checkbox ticked).
- Risks: timing checks need a tolerance. Describing the goal ("make it linear") already points at the approach.

### 11. PR 70361 — [Rust Frontend] Support /health_generate

- Link: https://github.com/vllm-project/vllm/pull/70361
- Merged: 2026-12-01
- Fix commit: `811325430da023b4b18761a04c99ad9f9353db7f`
- Base commit: `b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677`
- Kind: port. Size class: multi-file. Non-test size: about 13 files, about +786/−10 (Rust, under `rust/src/`;
  some counted lines are test modules inside source files).
- People: author BugenZhao (member, merged the PR himself); approved by Isotr0py.
- Problem: the Python front end has an endpoint that tells an orchestrator whether the engines can actually
  generate (added in PR 60505, merged 2026-11-26): it answers 200 when ready and 503 with a reason
  (`engine_dead`, `sleeping`, `probe_timeout`, `probe_failed`) otherwise, and takes a `timeout_s` parameter.
  The Rust front end did not have it. The task is to provide the same contract in Rust, across the engine
  client, the model trait, the remote model client and the HTTP route.
- Check: Rust tests in `rust/src/server/src/routes/tests.rs` (+228 lines) run against a mock engine that lives
  in the repository; `cargo test`, CPU only. The Rust workspace was not built here, so build time and image
  size are unknown.
- Difficulty: medium-hard. Several crates are touched and the response must match the Python one.
- AI assistance: declared (Claude co-author trailer; description says it was written with one assistant and
  reviewed by another).
- Risks: needs a second image with a Rust toolchain. The author merged his own PR (another maintainer approved).

### 12. PR 62164 — Fix multimodal sender-cache invalidation race with queued renders

- Link: https://github.com/vllm-project/vllm/pull/62164
- Merged: 2026-10-21
- Fix commit: `70806b6318b9ffce9d11d54dbbd43fa325735bfa`
- Base commit: `6af9fc27fc5fe95c02cadd1735ef84113e07ee34`
- Kind: debug. Size class: multi-file. Non-test size: 2 files, +44/−10 (`vllm/renderers/base.py`,
  `vllm/v1/engine/async_llm.py`).
- People: author YueshenZ (contributor); approved by DarkLight1337; merged through the project's merge account
  (`vllm-bot`); 10 review comments.
- Problem: the API process remembers which images or audio clips the engine already holds, so it does not send
  them again. When the engine reports that it no longer has one, the API process must forget it too, so that
  the client's retry sends the data again. The "forget" step ran after the error had already been delivered to
  waiting requests, and on a different thread than request preparation, so a retry could still see the stale
  record and fail again.
- Check: 3 new async tests in `tests/multimodal/test_cache.py` (the file is marked as CPU tests).
- Difficulty: medium-hard. An ordering problem between a worker thread and the event loop.
- AI assistance: declared (two assistant co-author trailers).
- Risks: the layer is borderline: this is request preparation in the front end, but could also be argued to
  belong to runtime or communication. Tests name the new methods.

### 13. PR 59307 — [Responses API] Build streamed final response from streamed items

- Link: https://github.com/vllm-project/vllm/pull/59307
- Merged: 2026-09-30
- Fix commit: `7ca31ef5993dc4426d912f32b8eb3cd70fb7a078`
- Base commit: `4e0a414c440e489d472a797ff1028cfc41565693`
- Kind: debug. Size class: multi-file. Non-test size: 3 files, +86/−73
  (`vllm/entrypoints/openai/responses/context.py`, `serving.py`, `streaming_events.py`).
- People: author sfeng33 (member, merged the PR herself); approved by yewentao256.
- Problem: when a Responses API request is streamed, the last event repeats the whole response. That final
  response was produced by parsing the full output again from scratch, so its items and identifiers could
  differ from the items the client had already received piece by piece.
- Check: one new mock-based test, `test_stream_completed_response_reuses_streamed_items`, in
  `tests/entrypoints/openai/responses/test_serving_responses.py`. CPU only. It was not confirmed that the test
  module imports without downloading a tokenizer.
- Difficulty: medium. Needs an understanding of the stream event state and of where the final response is put
  together.
- AI assistance: not declared.
- Risks: the base code contains a TODO comment that states the fix; it would have to be removed from the
  starting state or accepted as a hint.

### 14. PR 49445 — Add `max_num_queued_reqs` and `max_num_queued_tokens` for queue size management

- Link: https://github.com/vllm-project/vllm/pull/49445
- Merged: 2026-08-31
- Fix commit: `dafbef15a1c879c64ebb99427917e4ca8d5bca1e`
- Base commit: `76ff0cdff2defded8d912d550299c902ff33cdca`
- Kind: implement. Size class: multi-file. Non-test size: 15 files, +225/−34 (scheduler config, argument
  parsing, engine client interface, `vllm/v1/engine/async_llm.py`, `output_processor.py`, `vllm/exceptions.py`,
  error mapping, and every text-generating endpoint class).
- People: author NickLucche (member, merged the PR himself); approved by chaunceyjiang; 30 comments.
- Problem: the server accepted any number of requests, so under overload everything waited in a queue and
  response times grew without limit. The feature adds two limits: the number of unfinished requests (a request
  asking for `n` results counts `n` times) and the number of prompt tokens still waiting to be processed. A
  request over the limit must be refused with HTTP 503 before the response starts, so that a streaming request
  does not get a success status followed by an error.
- Check: new file `tests/v1/engine/test_admission_control.py` (about 27 tests, including concurrent admission
  and the status code mapping) and one test in `tests/entrypoints/openai/chat_completion/test_serving_chat.py`.
  Mock-based, CPU only.
- Difficulty: medium-hard. Many call sites, and the requirement to check before the stream starts is easy to
  miss.
- AI assistance: not declared.
- Risks: tests fix the exception class names and the method `check_admission`, so the instruction must name
  them. The one test in `test_serving_chat.py` must be copied out because that file also holds GPU tests. The
  PR is labelled "Core", but the logic runs in the API process, not in the engine scheduler.

### 15. PR 54746 — Share max_num_queued_reqs across API server processes

- Link: https://github.com/vllm-project/vllm/pull/54746
- Merged: 2026-09-15
- Fix commit: `f0fbc98c488b40a07d3b269aeba2bda3c4c3b03b`
- Base commit: `0136df94b0d75732be6c66f620f51289c888e41d`
- Kind: implement. Size class: multi-file. Non-test size: 4 files, +95/−6 (new
  `vllm/v1/engine/admission_control.py`; `async_llm.py`, `output_processor.py`, `vllm/v1/utils.py`).
- People: author chaunceyjiang (member, merged the PR himself); approved by NickLucche.
- Problem: with several API server processes, each one applied the request limit from candidate 14 to its own
  count, so the real limit was the configured value times the number of processes. The feature gives the
  processes a shared block of memory with one counter per process (spaced apart so the processes do not slow
  each other down), updates it whenever a request is added, finished or aborted, and uses the sum for the
  decision.
- Check: 2 new tests in `tests/v1/engine/test_admission_control.py` and one in
  `tests/entrypoints/launchers/api_server/test_api_server_process_manager.py`. CPU only, no model.
- Difficulty: medium. Every place where the count changes must be found, and the shared memory must be passed
  to the processes when they are started.
- AI assistance: not declared.
- Risks: builds directly on candidate 14; use one of the two, or make this a follow-up task. Tests name the
  class `SharedAdmissionStats` and the configuration key `mp_admission_counters`.

### 16. PR 51034 — Add SSE keep-alive comments for idle streaming responses

- Link: https://github.com/vllm-project/vllm/pull/51034
- Merged: 2026-08-24
- Fix commit: `585bb07c7001ce52737ff0d18183d7a4b663cce4`
- Base commit: `a7195188a4b45dec40030467ec6b69b4f1283c8e`
- Kind: implement. Size class: multi-file. Non-test size: 4 files, +93/−2 (new
  `vllm/entrypoints/openai/sse_keep_alive.py`; chat and completion routers; command-line arguments).
- People: author fuzzifikation (contributor); approved and merged by njhill.
- Problem: proxies in front of the server close a streaming connection if no bytes arrive for a while, which
  happens while a request waits in the queue, while the prompt is processed, or between slow tokens. The
  feature wraps the stream and sends a harmless comment line after a configurable idle time. It must not lose
  a chunk that arrives just as the timer fires, must pass errors and cancellation through, and must close the
  inner stream when the client disconnects so the engine request is aborted.
- Check: new file `tests/entrypoints/openai/test_sse_keep_alive.py` (11 tests with fake generators and a real
  streaming response object) plus command-line tests in `tests/entrypoints/openai/test_cli_args.py`. CPU only,
  no model.
- Difficulty: medium. The obvious implementation with a timeout around "get next chunk" loses data and leaks
  the inner stream; the tests cover both.
- AI assistance: declared in the PR description (two assistants named); no trailer on the commit.
- Risks: timing-based tests with short sleeps.

### 17. PR 59324 — Make finish_reason and Responses item status truthful

- Link: https://github.com/vllm-project/vllm/pull/59324
- Merged: 2026-10-15
- Fix commit: `80dd705c1d422d04fcbd65d061dfedbf738ff573`
- Base commit: `427915bed2c8abc3cd05112b30d00fd2bc672d4b`
- Kind: debug (with some new behaviour). Size class: multi-file. Non-test size: 8 files, +99/−57 (chat
  serving; Responses serving, context, protocol, streaming events, utils; tool-call utils; derenderer).
- People: author sfeng33 (member); reviewed by hickeyma (changes requested, later approved) and
  chaunceyjiang, who merged.
- Problem: the reason a generation ended was worked out by different rules in streaming and non-streaming chat,
  so the same generation could be reported as "tool calls" in one mode and "stop" or "length" in the other. In
  the Responses API an answer cut off by the token limit was still marked "completed", and the stream ended
  with the "completed" event where the protocol expects the "incomplete" one.
- Check: about 9 new unit tests across `test_serving_chat.py`, `test_parsable_context_unit.py`,
  `test_responses_utils.py`, `test_serving_responses.py`, `test_derender.py` and `test_derender_stream.py`.
  Mock-based; some of these files also hold tests that need a server, so extraction is needed.
- Difficulty: medium. Several code paths must agree; needs knowledge of the two API protocols.
- AI assistance: not declared.
- Risks: one test targets the new helper `resolve_finish_reason` by name; the others check behaviour.

### 18. PR 56249 — Handle aborted requests in beam search

- Link: https://github.com/vllm-project/vllm/pull/56249
- Merged: 2026-09-15
- Fix commit: `ca67438c088d5ada7da901b77f9aeaebc1b9542c`
- Base commit: `2e2fdaa99a512b58e6fa3b9fd24a07f7699d694c`
- Kind: debug. Size class: multi-file. Non-test size: 3 files, +24/−8
  (`vllm/entrypoints/generate/beam_search/online.py`, `offline.py`, `utils.py`).
- People: author shaohuaxi (contributor); approved and merged by DarkLight1337.
- Problem: beam search is done in the front end by sending many one-token requests to the engine at each step.
  If one of them came back as aborted (client disconnect or engine abort), the loop treated it like a finished
  candidate and carried on, or crashed with a division by zero when a candidate held only an end token; other
  prompts in the same offline batch were affected too. The fix stops that search, returns the partial
  candidates marked as aborted, and lets the other prompts continue.
- Check: one new test in `tests/samplers/test_beam_search_online.py` (fake tokenizer and fake engine) and one
  in `tests/samplers/test_beam_search.py`. It was not confirmed whether the second file needs a model or GPU.
- Difficulty: medium. Three small changes that must fit together; finding the cause means reading the search
  loop.
- AI assistance: declared in the PR description (Codex); co-author trailer present.
- Risks: small patch; if the offline test needs a model, only the online test is usable.

### 19. PR 39626 — Fix Responses API streaming for multiple auto tool calls

- Link: https://github.com/vllm-project/vllm/pull/39626
- Merged: 2026-04-14
- Fix commit: `25b3242d8b5c7cf5ddc2c0fe79e02a7ec7ba08c1`
- Base commit: `b075604da10a9e8ff23d23f63d5113d43f0e4208`
- Kind: debug. Size class: single point. Non-test size: 1 file, +83/−5
  (`vllm/entrypoints/openai/responses/serving.py`).
- People: author noobHappylife (contributor); approved by chaunceyjiang and sfeng33; 19 commits, 16 review
  comments.
- Problem: when the model produced two or more tool calls in one streamed Responses turn, the code kept writing
  into the first tool-call item: the arguments of later calls were appended to it, the first item was never
  closed, and no new item was opened. A first piece that carried both the tool name and arguments also created
  the item twice.
- Check: two new tests in `tests/entrypoints/openai/responses/test_serving_responses.py` that feed the
  generator fake pieces. CPU only.
- Difficulty: medium-hard. A long hand-written sequence of events with ordering rules.
- AI assistance: not declared.
- Risks: the oldest candidate; needs its own environment. The function was rewritten later, so the task is
  only meaningful at this commit.

### 20. PR 44303 — Fix http_requests_total metric recording some 4xx errors as 5xx

- Link: https://github.com/vllm-project/vllm/pull/44303
- Merged: 2026-07-08
- Fix commit: `5d5fab0061e2c880035ff479f929710e790fb6cc`
- Base commit: `2afa3f7e950264bb179d030c23a1ed1f46558fd9`
- Kind: debug. Size class: single point. Non-test size: 1 file, +15/−1
  (`vllm/entrypoints/openai/api_server.py`).
- People: author zqzten (contributor); approved by DarkLight1337; merged by noooop; 11 comments.
- Problem: clients got the correct "client error" status for invalid requests, but the server's request
  counter recorded those same requests as "server error". The cause is the order of layers in the web
  framework: errors caught only by the catch-all handler are processed outside the layer that does the
  counting, which therefore sees an unhandled failure.
- Check: new file `tests/entrypoints/serve/instrumentator/test_http_status_metrics.py` (204 lines), which
  builds the app and reads the counter. CPU only; no model was seen in its imports.
- Difficulty: medium. The patch is tiny, but the cause is hard to find from the symptom.
- AI assistance: not declared.
- Risks: only 15 lines of fix; whether that is too small is a judgement call. Older commit, own environment.

### 21. PR 41266 — Abort ASR engine requests on cancellation

- Link: https://github.com/vllm-project/vllm/pull/41266
- Merged: 2026-05-10
- Fix commit: `a5d0a5afba521e875454a9cd920734bef73d404f`
- Base commit: `f2840120f632c55a972dc2ec482241db89b6fc0f`
- Kind: debug. Size class: single point. Non-test size: 1 file, +93/−54
  (`vllm/entrypoints/openai/speech_to_text/speech_to_text.py`).
- People: author abdulrahman-cohere (contributor); approved by NickLucche; merged through the project's merge
  account (`vllm-bot`).
- Problem: a speech-to-text request cuts long audio into pieces and starts one engine request per piece, then
  reads them one after another. When the client disconnected, only the piece being read was stopped; the
  others kept running in the engine. The handler also returned an error body where it should have passed the
  cancellation on, and the separate language-detection request had the same leak.
- Check: new file `tests/entrypoints/openai/speech_to_text/test_speech_to_text_cancellation.py` (3 tests with a
  mocked engine). CPU only, no audio model.
- Difficulty: medium. Cancellation must be handled at three points, and reading the pieces at the same time
  must keep the output order.
- AI assistance: declared (assistant co-author trailer and PR description).
- Risks: older commit, own environment.

### 22. PR 63345 — Apply batch tool_choice rules to streamed tool calls

- Link: https://github.com/vllm-project/vllm/pull/63345
- Merged: 2026-10-24
- Fix commit: `f959137753c4734a6b47b7bed4d99e853e61639b`
- Base commit: `49d634bd6a3dc7433d8fb464821c95c76db85350`
- Kind: debug. Size class: multi-file. Non-test size: 4 files, +76/−18
  (`vllm/entrypoints/openai/chat_completion/message_assembly.py`, `stream_processor.py`, `serving.py`,
  `vllm/renderers/online_derenderer.py`).
- People: author hickeyma (contributor); approved and merged by DarkLight1337.
- Problem: in non-streaming chat, tool calls found in the output were dropped when the request did not allow
  them (tool choice "none" or missing, "auto" without tools, or automatic tool choice switched off on the
  server). The streaming path passed on whatever the parser found, so the same request returned tool calls
  only when streamed.
- Check: new cases in `tests/entrypoints/openai/chat_completion/test_stream_processor.py`,
  `tests/entrypoints/scale_out/derender/test_derender.py` and `test_derender_stream.py`. Unit level, CPU only.
- Difficulty: medium, at the low end. Once the two paths are compared the fix is straightforward.
- AI assistance: not declared (checkbox left unticked).
- Risks: tests pass new constructor arguments (`enable_auto_tools`, `parser_cls`), which fixes the interface.

### 23. PR 56914 — Report time to first content token in per-request metrics

- Link: https://github.com/vllm-project/vllm/pull/56914
- Merged: 2026-11-25
- Fix commit: `b7186d137addf271d4dd24c8d73c9985437baddc`
- Base commit: `83f120dcfcc101360c717bdfd8e40717ae8e7b1f`
- Kind: implement. Size class: multi-file. Non-test size: 26 files, +297/−31. Only the serving, Responses
  context and output-processor parts of the diff were read; the remaining files were not.
- People: author xinnywinne (contributor); reviewed by benchislett (changes requested, later approved) and
  sfeng33, who merged; 25 commits.
- Problem: the timing figures returned with each response included "time to first token". For models that
  think before answering, that first token is hidden reasoning, so the figure says nothing about when the user
  first sees text. The feature adds a second figure for the first token that becomes visible answer text,
  taken from engine timestamps at the moment the stream parser first produces content, for chat, completions
  and the Responses API.
- Check: the PR mostly edits existing tests in about 8 files and adds two new ones; at least one of the new
  ones appears to need a running server. A dedicated hidden test would have to be written by us.
- Difficulty: medium. Wide but repetitive.
- AI assistance: declared in the PR description.
- Risks: a large diff for a modest idea, and the weakest candidate for automatic checking. Include only if a
  metrics task is wanted.

## Looked at and rejected

| PR | Title (short) | Reason |
|---|---|---|
| 73092, 73157 | Fail in-flight requests on engine front-end shutdown | 5–14 line fixes, the second reworks the first two days later; tests need a real engine or server. |
| 63337 | Tell a stopped engine core apart from a dead one | +12/−4, mostly a change in how a log line is classified; test starts a real engine and checks log text. |
| 40986 | Return streaming errors before the first token | Moves one existing check earlier in two files; too easy. |
| 47933 | Preserve abort finish_reason for scale-out token streams | Small simplification of one condition; easy. |
| 52875, 56067 | Stream delta template; defer reasoning recounts | Micro-optimizations; tests only check identical output, timing difference would be noise. |
| 67139 | Refuse new realtime sessions during shutdown | About 12 source lines; most of its test file needs a 4B audio model. |
| 60505 | Python `/health_generate` | 24 files across engine core, executor and GPU worker; mostly runtime; tests touch the GPU worker. |
| 54113 | Port race with inherited listeners | 18 files in Rust and Python; process start-up plumbing, closer to the communication layer. |
| 64862 | Rust front end: beam search | 2,370 lines; too large. Noted in case a very hard port is wanted. |
| 36666 | Re-add shutdown timeout | Good substance (12 files) but all its tests start a real server, and the code was reworked several times later. |
| 67008 | Honour priority header in scale-out generate | A range check and one call-site change; easy. |
| 57024, 55602 | Nested cancellation handlers on score/rerank | Two-line removals, no tests. |
| 37483, 33963 | Realtime websocket fixes | 8–10 source lines each; tests need a 4B audio model. No realtime/websocket PR was found that is both substantial and testable without that model. |
| 56988 | Clean up MCP tool sessions once | 7 lines. |
| 48333 | Media fetch tasks leaking on partial failure | 13 lines in a file that was later moved; usable only as an easy task. |
| 38158 | Shared-object aliasing in n>1 streaming tool calls | 3-line fix; too small. |
| 54537 | Resolve async media concurrently | 23 lines; closer to input preparation than request handling. |
| 51089 | Parse request priority from an HTTP header | Small helper plus call sites, partly Rust. |
| 55812 | Admission rejection metrics | 40 lines of counter plumbing. |

## Observations

- Optimize and port are thin for this layer. The two optimize candidates (8, 10) are algorithmic
  (quadratic to linear), not throughput tuning; no request-level latency change with a CPU-checkable benchmark
  was found. The only ports are Python-to-Rust front-end ports (11), which need a second toolchain.
- Upstream tests often import new private names. For most candidates the hidden test needs light rewriting so
  that it checks behaviour, or the instruction must fix an interface.
- Several upstream test files mix mock-based tests with tests that start a real server. The new tests must be
  copied into standalone files.
- Pairs that overlap and should not both be used as independent tasks: 1 and 7 (same files, one commit apart);
  14 and 15 (15 extends 14).
- AI assistance is declared on 15 of the 23 (not declared: 5, 13, 14, 15, 17, 19, 20, 22).
- All 23 have at least one approving review from a non-bot account on record. Candidates 11, 13, 14 and 15
  were merged by their own author after another maintainer approved; 12 and 21 were merged through the
  project's merge account.
