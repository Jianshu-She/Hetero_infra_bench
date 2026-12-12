# SGLang candidates for the inference-serving layer

Search date: 2026-12-12. Source repository: https://github.com/sgl-project/sglang (local clone at commit
`4472e27a4b2a0d16ac3ac20de92a216a75078258`).

This is a list of merged pull requests that could become benchmark tasks. No task package has been written and
nothing has been built or run: no Python test and no `cargo test` was executed. Every "fails before, passes
after" statement below still has to be validated.

## How to read this list

- **Ranking.** One list, ordered by engineering substance and by how easily the result can be checked
  automatically. Human review is recorded as a fact for each candidate but is not used for ranking.
- **Reading depth.** The non-test diff of every candidate was read in the local clone, with three exceptions
  that are marked in their sections: #39632 and #19524 (only part of the diff was read) and #50518 (its test was
  only skimmed).
- **Size.** Non-test, non-documentation files and lines (+added / -removed). For Rust, test blocks that live
  inside source files are included in the count, so the real logic is smaller than the number suggests.
- **Dates.** The date on the squashed merge commit.
- **AI declared.** "Yes" means the merge commit has a co-author line naming a model. Pull request descriptions
  were not checked for other declarations.
- **Human review on record.** Taken from the public GitHub reviews endpoint, plus the "merged by" field where
  it was fetched. Pull request conversations were not read.
- **GPU and weights.** None of the 25 needs a GPU or model weights. The Python checks are unit tests under
  `test/registered/unit/` that use mocks. The Rust router checks use mock workers started inside the test
  process on local sockets.

## Facts that apply to several candidates

- **Code layout.** The Python front end is `python/sglang/srt/entrypoints/` together with
  `python/sglang/srt/managers/tokenizer_manager.py` and `multi_tokenizer_mixin.py`. The current router is
  `sgl-router/` (Rust). The older router, `sgl-model-gateway/`, exists only at older commits. There is also a
  Rust front end under `rust/sglang-server/`.
- **Self-merged router changes.** Several `sgl-router` pull requests by the maintainer ShangmingCai were
  merged by himself, and the only review on record is from an automatic review app (`claude[bot]`). This is
  noted per candidate.
- **The `metamergebot` account.** About 380 commits since June 2026, including most of the Rust front-end
  work, are authored by an account named `metamergebot`. GitHub reports it as an ordinary user account with
  collaborator rights, not as a bot account. It looks like an automated account that mirrors changes from
  elsewhere. One candidate (#47546) comes from it; that pull request was merged by the maintainer merrymercy.
- **Rust dependencies.** The router depends on packages from crates.io (including pinned `dynamo-*` packages)
  and on sibling directories under `rust/`. Whether `cargo test` can run without network access was not
  tested; an image would need the packages downloaded in advance.
- **Shared environments.** 17 of the 25 candidates were merged between 2026-10-26 and 2026-12-08, so they
  could share one Python environment and one Rust toolchain.
- **Kinds of work.** Debug 17, optimize 4 (#49606, #45143, #50741, #16042), implement 4 (#51147, #19524,
  #33138, and #49823 in part). No clear "port" candidate was found in this layer.

## Summary table

| # | Pull request | Kind | Language | Merged | Non-test size | Difficulty | Needs GPU? | AI declared | Human review on record | Check |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [#46586](https://github.com/sgl-project/sglang/pull/46586) | debug | Python | 2026-11-09 | 2 files, +40/-19 | hard | no | no | approved by BBuf | tests in PR |
| 2 | [#47693](https://github.com/sgl-project/sglang/pull/47693) | debug | Python | 2026-12-06 | 4 files, +81/-1 | hard | no | no | none; merged by maintainer hnyls2002 (not the author) | tests in PR |
| 3 | [#56434](https://github.com/sgl-project/sglang/pull/56434) | debug | Rust | 2026-12-08 | 5 files, +387/-38 | hard | no | yes | none; merged by its author | tests in PR |
| 4 | [#54417](https://github.com/sgl-project/sglang/pull/54417) | debug | Rust | 2026-12-07 | 2 files, +99/-34 | hard | no | no | approved by ShangmingCai | tests in PR |
| 5 | [#35255](https://github.com/sgl-project/sglang/pull/35255) | debug | Python | 2026-09-04 | 2 files, +65/-26 | hard | no | no | approved by JustinTong0323 | tests in PR |
| 6 | [#50615](https://github.com/sgl-project/sglang/pull/50615) | debug | Python | 2026-11-25 | 5 files, +185/-152 | medium-hard | no | no | none; merged by maintainer hnyls2002 (also co-author) | tests in PR (should be rewritten against public output) |
| 7 | [#48668](https://github.com/sgl-project/sglang/pull/48668) | debug | Rust | 2026-11-07 | 2 files, +96/-56 | hard | no | no | none; merged by its author | tests in PR |
| 8 | [#47546](https://github.com/sgl-project/sglang/pull/47546) | debug | Python | 2026-10-31 | 1 file, +88/-0 | hard | no | no | none; author is `metamergebot`, merged by merrymercy | tests in PR |
| 9 | [#49606](https://github.com/sgl-project/sglang/pull/49606) | optimize | Rust | 2026-11-10 | 7 files, +288/-30 | medium-hard | no | yes | approved by ShangmingCai | tests in PR (timing based) |
| 10 | [#55844](https://github.com/sgl-project/sglang/pull/55844) | debug | Rust | 2026-12-06 | 1 file, +88/-9 | hard | no | yes | none; merged by its author | tests in PR |
| 11 | [#34458](https://github.com/sgl-project/sglang/pull/34458) | debug | Python | 2026-08-11 | 2 files, +77/-36 | medium-hard | no | no | none; merged by its author | tests in PR |
| 12 | [#50518](https://github.com/sgl-project/sglang/pull/50518) | debug | Python | 2026-11-19 | 3 files, +68/-14 | medium-hard | no | yes | approved by BBuf and ispobock | tests in PR (starts a process) |
| 13 | [#49397](https://github.com/sgl-project/sglang/pull/49397) | debug | Python | 2026-11-10 | 3 files, +63/-9 | medium-hard | no | yes | approved by JustinTong0323 | tests in PR |
| 14 | [#49622](https://github.com/sgl-project/sglang/pull/49622) | debug | Rust | 2026-11-10 | 2 files, +116/-2 | medium | no | yes | approved by ShangmingCai | tests in PR |
| 15 | [#45143](https://github.com/sgl-project/sglang/pull/45143) | optimize | Python | 2026-10-26 | 2 files, +61/-15 | medium | no | no | approved by JustinTong0323 | must be written by us (PR test is tied to the implementation) |
| 16 | [#51147](https://github.com/sgl-project/sglang/pull/51147) | implement | Rust | 2026-11-18 | 6 files, +360/-14 | medium-hard | no | yes | none; merged by its author | tests in PR |
| 17 | [#39632](https://github.com/sgl-project/sglang/pull/39632) | debug | Python | 2026-09-22 | 4 files, +235/-158 | medium-hard | no | no | approved by JustinTong0323 | tests in PR |
| 18 | [#51973](https://github.com/sgl-project/sglang/pull/51973) | debug | Rust | 2026-11-21 | 4 files, +53/-7 | medium-hard | no | yes | none; merged by its author | tests in PR |
| 19 | [#49823](https://github.com/sgl-project/sglang/pull/49823) | implement / debug | Python | 2026-11-16 | 2 files, +169/-84 | medium | no | no | approved by BBuf | tests in PR |
| 20 | [#19524](https://github.com/sgl-project/sglang/pull/19524) | implement | Rust (old router) | 2026-05-18 | 9 files, +841/-189 | hard | no | yes | approved by alexnails | tests in PR |
| 21 | [#27205](https://github.com/sgl-project/sglang/pull/27205) | debug | Python | 2026-06-05 | 1 file, +35/-9 | medium | no | no | approved by ispobock | tests in PR |
| 22 | [#32225](https://github.com/sgl-project/sglang/pull/32225) | debug | Python | 2026-07-31 | 1 file, +38/-13 | medium-easy | no | no | approved by b8zhong | tests in PR |
| 23 | [#50741](https://github.com/sgl-project/sglang/pull/50741) | optimize | Python | 2026-11-17 | 1 file, +14/-7 | easy-medium | no | yes | approved by BBuf | tests in PR |
| 24 | [#33138](https://github.com/sgl-project/sglang/pull/33138) | implement | Rust (old router) | 2026-08-06 | 1 file, +139/-9 | easy-medium | no | no | comments only (ShangmingCai, dreamer-89), no approval | tests in PR |
| 25 | [#16042](https://github.com/sgl-project/sglang/pull/16042) | optimize | Rust (old router) | 2026-01-05 | 2 files, +49/-31 | medium-easy | no | no | approved by slin1237 after requesting changes | must be written by us |

## Candidates

### 1. #46586 — Promptly abort running requests on client disconnect

- Link: https://github.com/sgl-project/sglang/pull/46586
- Merged: 2026-11-09
- Fix commit: `c81230bffe32a0ddb7d4b601d301af3a314ce9bf`
- Base commit: `6ec54519545f3255e2678c47464906f241da4ad7`
- Kind: debug. Language: Python. Size: 2 files, +40/-19 (`entrypoints/openai/serving_chat.py`,
  `managers/tokenizer_manager.py`).
- Problem: when a client of a streaming chat request disconnects, the engine keeps generating. The web
  framework leaves the response generator suspended after a failed send and also skips the background task that
  would abort the request, so nothing aborts it until garbage collection. The check for a disconnected client
  also ran only for non-streaming requests.
- Check: the pull request adds two test classes (`TestChatDisconnectAbort`, `TestChatStreamDisconnect`) to
  `test/registered/unit/managers/test_tokenizer_manager_rid_cleanup.py`. They use mocks and run on CPU.
- Difficulty: hard. The root cause lies in how the web framework and async generators end a response, and the
  fix must not abort a finished request whose identifier has been reused.
- AI declared: no.
- Human review on record: approved by BBuf.
- Risk: the instruction must describe only the symptom (generation continues after the client leaves).

### 2. #47693 — Replay an abort that reaches the router before its generate

- Link: https://github.com/sgl-project/sglang/pull/47693
- Merged: 2026-12-06
- Fix commit: `855a77cb3e41181f4a2c348c25ebe9a86e2d4bc2`
- Base commit: `1348f0c239ea7c03af9e96e4184f3dbbfbf044d5`
- Kind: debug. Language: Python. Size: 4 files, +81/-1 (new `managers/pending_abort_table.py`,
  `managers/multi_tokenizer_mixin.py`, `managers/tokenizer_manager.py`, `managers/io_struct.py`).
- Problem: with several front-end worker processes, a request to abort can overtake the request it names. The
  scheduler drops an abort for an identifier it has not seen, so the request later runs to completion. The fix
  remembers early aborts for a limited time and sends them again, on the same channel, right after the request
  passes.
- Check: 136 lines of new unit tests in `test_tokenizer_manager_rid_cleanup.py` (CPU, mocks).
- Difficulty: hard. It is an ordering problem across processes and needs a one-shot table with expiry in two
  places.
- AI declared: no.
- Human review on record: none. The author is an outside contributor; the pull request was merged by the
  maintainer hnyls2002. The automatic review app left comments.
- Risk: the 30-second expiry is a design choice; hidden tests should not depend on the exact value.

### 3. #56434 — sgl-router: Do not resend a PD leg as is on a closed connection

- Link: https://github.com/sgl-project/sglang/pull/56434
- Merged: 2026-12-08
- Fix commit: `d1d867169ce5a7ccd8598e78306b33a2d8d161bd`
- Base commit: `8c191bdd1bd60c30d8aabaeb89595d35b036fb04`
- Kind: debug. Language: Rust. Size: 5 files, +387/-38 (`sgl-router/src/proxy/mod.rs`,
  `server/routes/chat/forward.rs`, `server/error.rs`, `server/metrics.rs`, `server/app_context.rs`).
- Problem: the router sent a request a second time when a worker closed a kept-open connection before
  answering. In the deployment mode where one server does the prompt pass (prefill) and another generates
  (decode), the second copy of one half registers a duplicate receiver and crashes the decode server. The fix
  introduces three behaviours for a closed connection: send again; fail without counting the failure against
  the worker's health so the caller can send a fresh pair; or fail normally. It also adds a counter.
- Check: a table-driven test inside the source file (failure kind by behaviour) and `tests/proxy/retry.rs`
  (+228 lines), both using mock workers.
- Difficulty: hard. It involves retry rules, health accounting and the difference between two HTTP versions.
- AI declared: yes (Claude Fable 5.1).
- Human review on record: none. Merged by its author (a maintainer); the automatic review app left comments.
- Risk: describing the three behaviours precisely gives away part of the design.

### 4. #54417 — sgl-router: Abort prefill on decode failure or expiry in PD mode

- Link: https://github.com/sgl-project/sglang/pull/54417
- Merged: 2026-12-07
- Fix commit: `11249fb587ad0d909e34990020a59767751e98da`
- Base commit: `22a889b3015e5f8399580ed61485b3995e2d90ad`
- Kind: debug. Language: Rust. Size: 2 files, +99/-34 (`sgl-router/src/server/routes/chat/forward.rs`,
  `preparation.rs`).
- Problem: in the prefill/decode deployment mode, the router left the prefill request running when the decode
  side failed or the request expired, which wastes the prefill server. The fix makes the prefill task stop
  automatically unless the decode side has answered successfully, passes the request identifier along so the
  engine-side abort fires, and records a "cancelled" metric.
- Check: tests added in `tests/proxy/pd_bootstrap_injection/reliability.rs` (+168) and
  `tests/proxy/grpc_routing.rs` (+60); run with `cargo test --test proxy`.
- Difficulty: hard. It is about who owns a background task and when it is cancelled, across two request halves
  and two transports.
- AI declared: no.
- Human review on record: approved by ShangmingCai.
- Risk: #55844 (candidate 10) builds directly on this change; do not use both from the same base commit.

### 5. #35255 — Abort handling for dispatched requests after client disconnect

- Link: https://github.com/sgl-project/sglang/pull/35255
- Merged: 2026-09-04
- Fix commit: `f478b2bb2d582c09e7f1b4e49f0c2d039da8747a`
- Base commit: `e787de5478088fdc9d90e82bd25cf009373c5be2`
- Kind: debug. Language: Python. Size: 2 files, +65/-26 (`managers/tokenizer_manager.py`, 5 lines in
  `managers/scheduler.py`).
- Problem: when the code handling a request failed after the request had already been sent to the scheduler,
  the front end threw away its record of the request without sending an abort, so the scheduler kept running a
  request nobody was waiting for. Duplicate aborts were also sent, and an abort that had been postponed was
  lost if the request moved to another queue.
- Check: `test_tokenizer_manager_rid_cleanup.py` (+154) and a new `test_scheduler_chunked_abort_race.py`
  (CPU, mocks).
- Difficulty: hard. The fix has to tell sent from not-yet-sent requests, send each abort once, and undo its
  bookkeeping if sending fails.
- AI declared: no.
- Human review on record: approved by JustinTong0323.
- Risk: about ten weeks older than the main group; a small part of the change is in the Runtime layer.

### 6. #50615 — Process every complete tool call in a streamed chunk

- Link: https://github.com/sgl-project/sglang/pull/50615
- Merged: 2026-11-25
- Fix commit: `5ceb14e1adb8294fcf15cf527338cbeef92acbf4`
- Base commit: `357c4b639db30011bdbbb81969aa81fd3d7d6690`
- Kind: debug. Language: Python. Size: 5 files, +185/-152 (`entrypoints/openai/serving_chat.py`,
  `entrypoints/openai/serving_responses.py`, `function_call/base_format_detector.py`,
  `function_call/function_call_parser.py`, `function_call/json_array_parser.py`).
- Problem: when one streamed piece of model output contains more than one complete tool call, or text between
  calls, later calls were delayed or dropped and the order of text and calls was lost. The fix splits each
  piece into ordered segments and makes both the Chat and the Responses streaming code send them in order.
- Check: the pull request changes `test_serving_chat.py`, `test_serving_responses_stream.py` and
  `test_function_call_parser.py` (CPU).
- Difficulty: medium-hard. Two streaming code paths and the shared parser base class change together.
- AI declared: no.
- Human review on record: none. The author is an outside contributor; merged by the maintainer hnyls2002, who
  is also listed as co-author.
- Risk: the reference solution adds new method names and the pull request's tests call them. Hidden tests
  should drive the public streaming output instead.

### 7. #48668 — sgl-router: Keep a worker's cached chain visible when another worker holds its prefix

- Link: https://github.com/sgl-project/sglang/pull/48668
- Merged: 2026-11-07
- Fix commit: `0afb736d0aab96e3ab80b4c54a376213a1db67a6`
- Base commit: `51d118a722e5f23960991073dd3a23972f6496f9`
- Kind: debug. Language: Rust. Size: 2 files, +96/-56 (`sgl-router/src/state/kv_events/tree.rs`,
  `policies/scoring/prefix_cache.rs`).
- Problem: the router keeps a map of which server already holds which prompt beginnings, so it can send a
  request to the server that can reuse earlier work. The map attached one server's entries under an entry held
  only by a different server, which made them invisible when scoring. A short match from the start also
  stopped the search for a longer one. Requests were sent away from the server that held the reusable work.
- Check: two new tests inside the source file and changed expectations in existing ones.
- Difficulty: hard. The rule that was broken is not obvious and the structure is split into shards.
- AI declared: no.
- Human review on record: none. Merged by its author; the automatic review app left comments.
- Risk: this is the router's routing data structure, close to the boundary with the Runtime layer.

### 8. #47546 — Do not dispatch a request whose abort was already sent

- Link: https://github.com/sgl-project/sglang/pull/47546
- Merged: 2026-10-31
- Fix commit: `005b8e033f38846cb30b7ccc0503e2ecb92900df`
- Base commit: `9767ce3a5a5bbea1ee912e815ce41a1e0695a739`
- Kind: debug. Language: Python. Size: 1 file, +88/-0 (`managers/tokenizer_manager.py`).
- Problem: an abort that arrives while a request is still being prepared in the front end was dropped by the
  scheduler, so the request then ran without being aborted. The fix skips sending such a request, releases the
  image/audio data already handed over for it, and handles "abort everything" correctly for requests held
  while generation is paused.
- Check: +198 lines of tests in `test_tokenizer_manager_rid_cleanup.py`.
- Difficulty: hard.
- AI declared: no.
- Human review on record: none. The author account is `metamergebot` (see the note at the top); merged by the
  maintainer merrymercy; the automatic review app left comments.
- Risk: the author account may be automated. It overlaps in topic with candidates 2 and 5.

### 9. #49606 — sgl-router: Render and tokenize off the async workers

- Link: https://github.com/sgl-project/sglang/pull/49606
- Merged: 2026-11-10
- Fix commit: `4a0351e8495cc952dafce1dc416c1b485ba3c503`
- Base commit: `ba0454f70f3ec47349bb8f3f53ed79c078edbdbe`
- Kind: optimize (latency under load). Language: Rust. Size: 7 files, +288/-30, including tests inside source
  files (new `sgl-router/src/off_worker.rs`, `server/routes/chat.rs`, `messages.rs`, `tokenize.rs`,
  `tokenizer/mod.rs`, `policies/mod.rs`, `lib.rs`).
- Problem: slow preparation of a request (building the prompt text and splitting it into tokens) ran on the
  threads that serve all network activity, so one slow request stalled the whole router: no new connections,
  no streamed bytes. The fix moves CPU-heavy preparation so the other requests keep being served.
- Check: tests inside the source files assert that, with a single serving thread, a 20 ms timer still fires
  while a deliberately slow prompt is being prepared. The slow input calibrates itself to the machine.
- Difficulty: medium-hard. The diagnosis is the hard part, plus choosing a hand-off that works with borrowed
  data and in every runtime configuration.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by ShangmingCai.
- Risk: the check is based on timing and could be unstable on a busy machine. #49646 later adjusted the same
  code path.

### 10. #55844 — sgl-router: Hold PD prefill until decode's stream proves KV transfer

- Link: https://github.com/sgl-project/sglang/pull/55844
- Merged: 2026-12-06
- Fix commit: `40bee9c4cd05c14e082d2e47ca7d3f2904c22170`
- Base commit: `fb0c462316b918babc90688b143ed8536b6246f5`
- Kind: debug. Language: Rust. Size: 1 file, +88/-9 (`sgl-router/src/server/routes/chat/forward.rs`).
- Problem: after #54417, the prefill request was released as soon as the decode side returned a success
  status. A streamed success response can still contain nothing but an error message. The fix keeps hold of
  the prefill request until the first complete non-error line of the decode stream has been seen.
- Check: `tests/proxy/pd_bootstrap_injection/reliability.rs` (+73).
- Difficulty: hard. It needs a custom wrapper around the response stream and correct handling of lines split
  across network chunks.
- AI declared: yes (Claude Fable 5.1).
- Human review on record: none. Merged by its author; the automatic review app left comments.
- Risk: overlaps candidate 4.

### 11. #34458 — Make DeepSeek-V4 reasoning and tool-call streaming parsing chunk-invariant

- Link: https://github.com/sgl-project/sglang/pull/34458
- Merged: 2026-08-11
- Fix commit: `5899674504af7a12109332a0d14a96f1c5d5bb9d`
- Base commit: `2be9773a21e0041515dd0a430b2ed9c84df29872`
- Kind: debug. Language: Python. Size: 2 files, +77/-36 (`parser/reasoning_parser.py`,
  `function_call/deepseekv32_detector.py`).
- Problem: the streamed result depended on where the model output happened to be cut into pieces. A marker
  split across two pieces leaked into the reasoning text, text before the first tool call was lost, and a
  parsing error swallowed the whole reply.
- Check: +129 and +189 lines of tests. A hidden test can also assert that every way of cutting a fixed string
  into pieces gives the same result.
- Difficulty: medium-hard.
- AI declared: no. The commit lists 12 human co-authors.
- Human review on record: none. Merged by its author (a maintainer).
- Risk: specific to one model's output format, although the property being tested is general.

### 12. #50518 — Stop the schedulers only after every tokenizer worker drains

- Link: https://github.com/sgl-project/sglang/pull/50518
- Merged: 2026-11-19
- Fix commit: `eae4bcb70bc20aeb482278a641a0c09ec44f6395`
- Base commit: `5b478f175b188ee0298decdab1df2f2981d7dcc1`
- Kind: debug. Language: Python. Size: 3 files, +68/-14 (`entrypoints/http_server.py`,
  `managers/multi_tokenizer_mixin.py`, `managers/tokenizer_manager.py`).
- Problem: with several front-end worker processes, the first one to finish its in-flight requests after a
  stop signal shut the schedulers down while other workers still had responses streaming, cutting them off.
- Check: new `test_multi_tokenizer_sigterm_drain.py` (131 lines). It starts a process and sends it a stop
  signal. The test was only skimmed; whether it needs a model was not confirmed.
- Difficulty: medium-hard. It is about shutdown order across processes.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by BBuf and ispobock.
- Risk: a test that starts processes and sends signals may be slow or unstable in a container.

### 13. #49397 — Exit when a scheduler dies with multiple tokenizer workers

- Link: https://github.com/sgl-project/sglang/pull/49397
- Merged: 2026-11-10
- Fix commit: `57f688f507e550fd1bd275fa8b95dda0e763c13c`
- Base commit: `22e3f4722ff1279727f25c7227542edfa73c2084`
- Kind: debug. Language: Python. Size: 3 files, +63/-9 (`entrypoints/http_server.py`,
  `managers/scheduler.py`, `rust_server/shutdown.py`).
- Problem: with more than one front-end worker process, a crashed scheduler left the server alive and
  accepting requests it could never answer. The web server library's supervisor replaces the signal handler
  that the scheduler uses to report a crash, so the signal is dropped; the crashed scheduler also exited with
  a success code.
- Check: the pull request touches `test_http_server_reuseport.py`, `test_rust_server_shutdown.py` and
  `test_crash_dump.py` (CPU).
- Difficulty: medium-hard. The root cause is inside a third-party library.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by JustinTong0323.
- Risk: behaviour depends on the version of the web server library, so the environment must fix that version.

### 14. #49622 — sgl-router: Pass a streaming prefill's in-band 4xx through to the client

- Link: https://github.com/sgl-project/sglang/pull/49622
- Merged: 2026-11-10
- Fix commit: `1cfc8128d226c8f2b16d589313d791193b36b917`
- Base commit: `ddd9cc925fabecd8a09f6995d3533739d67abd76`
- Kind: debug. Language: Rust. Size: 2 files, +116/-2, of which about 70 lines are tests inside the source
  file (`sgl-router/src/proxy/sse.rs`, `server/routes/chat/forward.rs`).
- Problem: a streaming prefill request reports "your request is invalid" as a success status carrying an error
  message in the stream. The router turned every such case into a generic "prefill failed" error. It should
  return the engine's client-error status and body, for both the OpenAI-style and the native error shapes, and
  keep server errors and unreadable messages as prefill failures.
- Check: four tests inside the source file plus one in `reliability.rs`.
- Difficulty: medium.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by ShangmingCai.
- Risk: describing the two message shapes precisely gives away much of the solution.

### 15. #45143 — Stop rescanning unclosed GLM tool calls per chunk

- Link: https://github.com/sgl-project/sglang/pull/45143
- Merged: 2026-10-26
- Fix commit: `316ff4dce2f09ba04b09d5a910061ee89243a6d1`
- Base commit: `af21e2b989e482cfdce39689126562f2209d53ac`
- Kind: optimize. Language: Python. Size: 2 files, +61/-15 (`function_call/glm4_moe_detector.py`,
  `function_call/glm47_moe_detector.py`).
- Problem: the streaming tool-call parser searched its whole buffer again on every new piece of output, so a
  long argument cost time proportional to the square of its length. The fix remembers the open call and
  searches only the newly arrived tail, with identical output.
- Check: the pull request's own test counts calls to a private attribute, which ties it to one
  implementation. A hidden check should be written by us: compare the output with the old parser over many
  ways of cutting the input, and time a long argument (tests and timing, CPU).
- Difficulty: medium. The edge cases are a partly arrived end marker and resetting state between calls.
- AI declared: no.
- Human review on record: approved by JustinTong0323 (also comments from another person and an automatic
  reviewer).
- Risk: a time limit has to be chosen. The parser is model-specific, though the work itself is algorithmic.

### 16. #51147 — sgl-router: Add `--dp-rank-policy least_tokens`

- Link: https://github.com/sgl-project/sglang/pull/51147
- Merged: 2026-11-18
- Fix commit: `009b31b0100d45629797261c5b61b3f8eaed5ad0`
- Base commit: `f04d886bf79aa3d6237cbb12a3311838eb9f9bd8`
- Kind: implement. Language: Rust. Size: 6 files, +360/-14 (`sgl-router/src/policies/dp_rank.rs`,
  `state/load_monitor/engine_reported_load.rs`, `server/routes/chat/forward.rs`, `workers/worker.rs`,
  `config/cli.rs`, `config/types.rs`).
- Problem: add a routing rule for servers that run several parallel copies of the model. Of two copies drawn
  at random, pick the one whose engine reports less memory in use. Each reading is adjusted for the requests
  the router has sent since it was taken, and the rule falls back to counting in-flight requests when any
  reading is missing.
- Check: unit tests inside the source file and `tests/proxy/dp_rank_routing.rs` (+123).
- Difficulty: medium-hard.
- AI declared: yes (Claude Fable 5.1).
- Human review on record: none. Merged by its author; the automatic review app left comments.
- Risk: some assertions depend on random draws. #51415 reworked the feature two days later.

### 17. #39632 — Buffer complete DeepSeek DSML invokes

- Link: https://github.com/sgl-project/sglang/pull/39632
- Merged: 2026-09-22
- Fix commit: `19ee4b566b142aee0299417f50cc65e80293bd39`
- Base commit: `b77833c5046238f4aae8074e006c4fdd19016c9d`
- Kind: debug. Language: Python. Size: 4 files, +235/-158 (`function_call/deepseekv32_detector.py`,
  `parser/reasoning_parser.py`, `function_call/utils.py`, `entrypoints/openai/serving_chat.py`).
- Problem: streaming tool-call parsing for one model's markup sent out incomplete calls and conflicted with
  the reasoning parser and with the rule that restricts what the model may generate.
- Check: large test additions in `test_deepseekv4_detector.py` (+325), `test_reasoning_parser.py`, and a new
  `test_structural_tag_excludes.py` (CPU).
- Difficulty: medium-hard.
- AI declared: no.
- Human review on record: approved by JustinTong0323.
- Risk: only the `serving_chat.py` and `utils.py` parts of this diff were read, not the rewrite of the
  detector. It is specific to one model's format.

### 18. #51973 — sgl-router: Defer discovery restore while an API worker owns the URL

- Link: https://github.com/sgl-project/sglang/pull/51973
- Merged: 2026-11-21
- Fix commit: `46a931ccf99fd4a88ee7ad754c1e073f9a5e22db`
- Base commit: `c95fb12bb8c2dbe318ddba9bbcc80db561798dfa`
- Kind: debug. Language: Rust. Size: 4 files, +53/-7 (`sgl-router/src/workers/manager.rs` and three small
  ones).
- Problem: a queued action to put an automatically discovered server back into the pool could run after an
  operator's retry for the same address had already registered it, leaving one address listed under two
  identifiers.
- Check: `tests/component/workers/manager.rs` (+195).
- Difficulty: medium-hard. It is an ordering problem.
- AI declared: yes (Claude Fable 5.1).
- Human review on record: none. Merged by its author; no comments at all.
- Risk: this is the list of servers, not the path a request takes. The pull request also includes an unrelated
  change to an "unauthorized" response.

### 19. #49823 — Hold the HTTP port across the model load

- Link: https://github.com/sgl-project/sglang/pull/49823
- Merged: 2026-11-16
- Fix commit: `c712459e7f8233302fdf0bdd5d4ddcd22aa4b2ab`
- Base commit: `bb0d416adb42bc0127dd7d3ec18d38a4e3d08a50`
- Kind: implement / debug. Language: Python. Size: 2 files, +169/-84 (`entrypoints/http_server.py`,
  `ray/http_server.py`).
- Problem: the server claimed its network port only after the long model load. Another process, or the load's
  own outgoing connections, could take the port in the meantime and the server then died at the end. The fix
  claims the port first and hands it to whichever server variant is started.
- Check: new `test_http_server_port_reservation.py` (429 lines; the launch is replaced by a stand-in, real
  sockets are used, CPU).
- Difficulty: medium. There are many server variants and an IPv6 detail.
- AI declared: no.
- Human review on record: approved by BBuf.
- Risk: closer to start-up than to request handling, so it is borderline for this layer. The pull request's
  tests refer to private helper names.

### 20. #19524 — model-gateway: Upstream cancel

- Link: https://github.com/sgl-project/sglang/pull/19524
- Merged: 2026-05-18
- Fix commit: `e5589843a3c7a8360f53bb07fcecae6dab92403b`
- Base commit: `54eb2904a46e430e85fca8365b9142292a21c021`
- Kind: implement. Language: Rust (old router, `sgl-model-gateway/`). Size: 9 files, +841/-189.
- Problem: when a client disconnects from the router, the request the router sent on to the model server must
  be cancelled, for the plain streaming path and for the Responses streaming path.
- Check: new `tests/reliability/upstream_cancel_test.rs` (2,714 lines) with an extended mock worker.
- Difficulty: hard.
- AI declared: yes (Claude Opus 4.7).
- Human review on record: approved by alexnails (also comments from an automatic reviewer).
- Risk: only the file list and commit message were read, not the full diff. The old router needs its own
  toolchain and dependency set. The change is large.

### 21. #27205 — Fix customized_info incremental streaming

- Link: https://github.com/sgl-project/sglang/pull/27205
- Merged: 2026-06-05
- Fix commit: `c06802dc168cdea7f69066bf4910034d245c5698`
- Base commit: `faa62869461d257f1ce77bd3d1e4b8e180f4e942`
- Kind: debug. Language: Python. Size: 1 file, +35/-9 (`managers/tokenizer_manager.py`).
- Problem: when the server streams only the new part of the output in each message, extra per-token
  information supplied by the model was not collected, cut and merged the way the other per-token fields are,
  so messages carried wrong or repeated values.
- Check: new `test_customized_info_streaming.py` (172 lines).
- Difficulty: medium.
- AI declared: no.
- Human review on record: approved by ispobock.
- Risk: the oldest Python candidate, so it needs a separate environment.

### 22. #32225 — Flush dropped reasoning at stream end when stream_reasoning=False

- Link: https://github.com/sgl-project/sglang/pull/32225
- Merged: 2026-07-31
- Fix commit: `68d442945f9c5e10eced40a1a3da254efe7e96be`
- Base commit: `48dbc24cbff1caaed646d577f2c7e6fd394b9116`
- Kind: debug. Language: Python. Size: 1 file, +38/-13 (`parser/reasoning_parser.py`).
- Problem: when a stream ends before the marker that closes the model's reasoning (for example because the
  token limit was reached) and reasoning is being held back rather than streamed, the reasoning text was
  silently dropped. One model-specific parser also needed its own end-of-stream handling.
- Check: +86 lines in `test_reasoning_parser.py`.
- Difficulty: medium-easy.
- AI declared: no.
- Human review on record: approved by b8zhong.
- Risk: single-point change; older commit.

### 23. #50741 — Poll client disconnects once per wait timeout, not per streamed chunk

- Link: https://github.com/sgl-project/sglang/pull/50741
- Merged: 2026-11-17
- Fix commit: `837d1cf76e8be89608bef613a3a5de0e3d16d658`
- Base commit: `471ae1b32c44d630d23a984597280e9516866513`
- Kind: optimize. Language: Python. Size: 1 file, +14/-7 (`managers/tokenizer_manager.py`).
- Problem: after #46586 (candidate 1) the front end checked for a disconnected client on every streamed
  message, and each check costs a pass through the event loop. The fix limits how often the check runs while
  still catching a client that left while its request was waiting.
- Check: 67 lines of tests added (number of checks compared with number of messages).
- Difficulty: easy-medium.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by BBuf.
- Risk: small, and a description of the symptom nearly states the fix.

### 24. #33138 — Random tie-breaking for the cache-aware router policy

- Link: https://github.com/sgl-project/sglang/pull/33138
- Merged: 2026-08-06
- Fix commit: `735995e7bd9c6b6705cbcec8c625e76cf2903c9a`
- Base commit: `cf7923615c263480a24a7b45695801d5eea3e5d5`
- Kind: implement. Language: Rust (old router, `sgl-model-gateway/`). Size: 1 file, +139/-9, of which about
  110 lines are tests inside the source file (`src/policies/cache_aware.rs`).
- Problem: when no server had the prompt cached, or load was uneven, the rule always picked the first of the
  least-loaded servers, so with few simultaneous requests all traffic went to one server. The fix picks at
  random among the tied servers, using one snapshot of the loads (the live counter can change between two
  reads).
- Check: two tests inside the source file (spread over 100 picks).
- Difficulty: easy-medium.
- AI declared: no.
- Human review on record: comments from ShangmingCai and dreamer-89; no approval recorded. Who merged it was
  not looked up.
- Risk: the test is statistical. The old router needs its own toolchain.

### 25. #16042 — model-gateway: Concurrent fan-out instead of serial

- Link: https://github.com/sgl-project/sglang/pull/16042
- Merged: 2026-01-05
- Fix commit: `b12258bfaa93bb47ed457e598af75821cd5f48b4`
- Base commit: `012dc5866d523409b8910efc826274579dad316c`
- Kind: optimize. Language: Rust (old router, `sgl-model-gateway/`). Size: 2 files, +49/-31
  (`src/routers/http/router.rs`, one line in `Cargo.toml`).
- Problem: requests that go to every server were sent one after another, so the total time grew with the
  number of servers. The fix sends them at the same time.
- Check: none in the pull request. One must be written by us: mock servers that each wait a fixed time, and an
  assertion that the total is close to one wait, not the sum (tests and timing).
- Difficulty: medium-easy.
- AI declared: no.
- Human review on record: slin1237 requested changes and then approved (also comments from an automatic
  reviewer). Who merged it was not looked up.
- Risk: 11 months old; the check has to be written and validated.

## Looked at and rejected

| Pull request | What it is | Why rejected |
|---|---|---|
| #45696 | Router: forwarded requests aborted after 30 s by a default socket timeout | Good root cause, but the fix is a single call on a builder. |
| #53671 | Router: crash when a server's load changes while the best server is being picked | Real timing bug, 21 lines, but no test in the pull request and it cannot be triggered reliably. |
| #38604 | Recover the bytes of each token for log-probability output | 3 files, +333/-155, but no tests in the pull request; review status not checked. |
| #46166, #53482 | Two small speed-ups in response serialization | Two-line changes. |
| #55696 | Router: retry a failed request once by default | Changes a default value only. |
| #55699 | Router: skip the wait before a retry when no untried server is left | About 20 lines. |
| #50242 | Router: interface to add and remove servers at run time | About 2,800 lines; too large to describe without dictating the design. |
| #33026 | Rust front end: delays before the first token caused by socket settings | Socket options; checking it needs network-level timing. |
| #28694 | Clean up front-end state when sending a request fails | A wrapper that catches the failure and cleans up; replaced later by #35255. |
| #29017 | Old router: cancel the decode half when the prefill half fails | No tests; old router code. |
| #53321 | Router: answer a one-token request on the prefill server alone | Mostly passing a setting and a capability flag through. |
| #43544, #41039 | Two streaming tool-call fixes | A one-line pattern change and a five-line end-of-stream flush. |
| #46505 | Router: a larger feature for routing prompts not seen before | The full diff was not read, so it is not proposed. |

## Not verified

- Nothing was built or run. No Python test and no `cargo test` was executed for any candidate.
- Whether the Rust router tests can run without network access was not tested.
- The environment approach used for the existing SGLang tasks was not re-checked at these commits.
- Human review status comes from the public reviews endpoint only; pull request conversations were not read.
  The "merged by" field was fetched for #47693, #50615, #34458, #47546, #56434, #55844, #51147, #48668 and
  #51973, and not for the others.
- "AI declared" covers co-author lines on the merge commit only; pull request descriptions were not checked.
- Parts of the diff not read: the detector rewrite in #39632, and everything beyond the file list and commit
  message in #19524. The test of #50518 was only skimmed.
