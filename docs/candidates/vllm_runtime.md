# Runtime-layer task candidates from vllm-project/vllm

Status: search result, 2026-12-12. Nothing here is a finished task. No test was run for any candidate.

Source repository: https://github.com/vllm-project/vllm (local clone at commit `c6a0f5563f33f071335ab1956f5b27dbfa4b9102`, 2026-12-12).

## How the list was made

- `git log` over the runtime paths of the repository for the last 12 months: `vllm/v1/core` (scheduler, KV cache
  manager, block pool, encoder cache), `vllm/v1/engine` (engine core loop, output processor, detokenizer),
  `vllm/v1/request.py`, `vllm/v1/structured_output`, `vllm/v1/sample`, `vllm/v1/spec_decode`, `vllm/lora`,
  `vllm/v1/worker/gpu_input_batch.py`.
- About 75 commits were shortlisted from titles and file statistics. For every candidate below the source diff
  and the names of the added tests were read in the local clone.
- Review records were read from the public GitHub REST API (27 unauthenticated requests).

## What is verified and what is not

Verified from git: commit hashes, parent hashes, merge dates, sizes, co-author trailers.

Verified from the GitHub API: the review records of all 27 pull requests. Each has at least one approving
review from a person. Review bots (`claude[bot]`, in some cases a Codex or CodeRabbit bot) also commented on
all of them. Under the current policy review status is recorded only; it is not used to rank or exclude.

Not verified:

- No test was run. "Fails before the change, passes after" is unconfirmed for every candidate.
- The account type of each pull request author was not checked through the API. All git authors are personal
  names; none is a bot account.
- Whether dependencies differ between the time clusters (the `requirements/` files were not compared).
- Individual open points are listed under "Risk" in each candidate section.

## Terms used

- **KV cache**: the per-request memory that stores attention keys and values so earlier tokens are not recomputed.
  It is divided into fixed-size **blocks**.
- **Prefix cache**: reuse of KV cache blocks between requests that start with the same tokens. Blocks are found
  by a **block hash**.
- **Prefill / decode**: prefill computes the prompt; decode generates output tokens one step at a time.
  **Chunked prefill** splits a long prompt over several steps.
- **Preemption**: the scheduler takes a running request's blocks away and puts it back in the waiting queue.
- **Async scheduling**: the scheduler plans the next step before the previous step's output has arrived.
  **Output placeholders** are the tokens it assumes will arrive.
- **Speculative decoding / draft tokens**: a small draft model proposes several tokens; the main model
  accepts or rejects them, so one step can yield several tokens.
- **Encoder cache**: stores the encoder output of images and other multimodal inputs.
- **Mamba / state-space layers**: layers that keep one running state per request, not per-token keys and
  values. Their cached states are also stored in blocks.
- **HiSparse**: a vLLM feature that keeps most KV pages in host memory and only some on the GPU.
- **Resumable / streaming-input request**: a request that receives more input after it started (a session).
- **Pipeline parallelism (PP)**: the model is split in stages over several devices of one process, with
  several batches in flight at once.
- **Data parallelism (DP)**: several engine copies; coordination between them is the communication layer.
- **Copy-on-write (CoW)**: a shared block is copied before a request writes into it.
- **"AI declared"**: the merged commit has a `Co-authored-by` line naming a model or coding agent.

## Notes that apply to every candidate

- **No GPU and no model weights are needed** for any check listed, as far as the diffs show.
- Scheduler tests build their scheduler through `tests/v1/core/utils.py::create_scheduler`, which creates a
  `ModelConfig(model="facebook/opt-125m")`. This needs the small Hugging Face configuration file (not the
  weights), which should be stored in the task image. Tests that work directly on the KV cache manager, block
  pool or encoder cache manager need no model files.
- Many upstream tests read private attributes or call helpers that the pull request itself introduces. For
  each task the hidden tests must be reduced to those that pass on any correct solution.
- Sizes exclude `tests/`, `docs/` and `examples/`.

## Summary table

| # | PR | Kind | Merged | Non-test size | Difficulty | Needs GPU? | AI declared | Human review on record | Check |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [69899](https://github.com/vllm-project/vllm/pull/69899) | debug | 2026-12-10 | 4 files, +111/-35 | hard | no | yes | approved (contributor) | tests in PR |
| 2 | [65285](https://github.com/vllm-project/vllm/pull/65285) | optimize | 2026-11-05 | 1 file, +31/-6 | medium-hard | no | yes | approved (maintainer) | tests in PR |
| 3 | [59942](https://github.com/vllm-project/vllm/pull/59942) | debug | 2026-10-05 | 1 file, +38/-25 | medium | no | no | approved (maintainer) | tests in PR |
| 4 | [67385](https://github.com/vllm-project/vllm/pull/67385) | debug | 2026-11-19 | 1 file, +60/-0 | medium-hard | no | no | approved (maintainer) | tests in PR |
| 5 | [54625](https://github.com/vllm-project/vllm/pull/54625) | implement | 2026-11-04 | 4 files, +113/-0 | medium | no | yes | approved (contributor) | tests in PR |
| 6 | [65466](https://github.com/vllm-project/vllm/pull/65466) | implement | 2026-11-04 | 3 files, +92/-8 | medium-hard | no | yes | approved (contributors) | tests in PR |
| 7 | [58259](https://github.com/vllm-project/vllm/pull/58259) | debug | 2026-09-28 | 1 file, +10/-0 | medium | no | no | approved (maintainer) | tests in PR |
| 8 | [59494](https://github.com/vllm-project/vllm/pull/59494) | debug | 2026-10-01 | 2 files, +46/-28 | hard | no | yes | approved (contributor) | tests in PR |
| 9 | [70242](https://github.com/vllm-project/vllm/pull/70242) | debug | 2026-12-07 | 1 file, +15/-6 | medium | no | yes | approved (maintainer) | tests in PR |
| 10 | [61724](https://github.com/vllm-project/vllm/pull/61724) | optimize | 2026-10-15 | 4 files, +48/-8 | medium | no | yes | approved (maintainer) | tests in PR for correctness; speed check must be written by us |
| 11 | [62850](https://github.com/vllm-project/vllm/pull/62850) | optimize | 2026-10-24 | 1 file, +26/-9 | easy-medium | no | yes | approved (maintainers) | tests in PR for correctness; speed check must be written by us |
| 12 | [59107](https://github.com/vllm-project/vllm/pull/59107) | port (weak) | 2026-09-29 | 4 files, +25/-21 | easy-medium | no | no | approved (contributors) | tests in PR |
| 13 | [57368](https://github.com/vllm-project/vllm/pull/57368) | debug | 2026-10-26 | 4 files, +88/-3 | hard | no | yes | approved (maintainers) | tests in PR |
| 14 | [57696](https://github.com/vllm-project/vllm/pull/57696) | debug | 2026-09-24 | 2 files, +74/-4 | medium | no | no | approved (maintainers) | tests in PR |
| 15 | [54627](https://github.com/vllm-project/vllm/pull/54627) | implement | 2026-10-15 | 2 files, +84/-3 | medium | no | yes | approved (contributor) | tests in PR |
| 16 | [55223](https://github.com/vllm-project/vllm/pull/55223) | optimize | 2026-09-08 | 4 files, +132/-42 | medium-hard | no | no | approved (maintainer) | tests in PR |
| 17 | [62784](https://github.com/vllm-project/vllm/pull/62784) | optimize | 2026-10-22 | 6 files, +105/-2 | medium | no (worker-side tests not confirmed) | yes | approved (maintainer) | tests in PR |
| 18 | [47616](https://github.com/vllm-project/vllm/pull/47616) | debug | 2026-10-10 | 2 files, +49/-9 | medium | no | yes | approved (maintainer) | tests in PR |
| 19 | [58778](https://github.com/vllm-project/vllm/pull/58778) | debug | 2026-10-17 | 2 files, +22/-9 | medium | no | yes | approved (maintainer) | tests in PR |
| 20 | [61976](https://github.com/vllm-project/vllm/pull/61976) | debug | 2026-10-26 | 1 file, +10/-0 | medium | no | yes | approved (maintainer) | must be written by us |
| 21 | [65463](https://github.com/vllm-project/vllm/pull/65463) | debug | 2026-11-06 | 6 files, +111/-18 | medium | no (one speculator test not confirmed) | yes | approved (maintainer) | tests in PR |
| 22 | [49391](https://github.com/vllm-project/vllm/pull/49391) | debug | 2026-07-23 | 1 file, +29/-11 | easy-medium | no | no | approved (maintainer) | tests in PR |
| 23 | [51694](https://github.com/vllm-project/vllm/pull/51694) | debug | 2026-09-25 | 1 file, +10/-6 | medium | no | no | approved (maintainer) | tests in PR |
| 24 | [59175](https://github.com/vllm-project/vllm/pull/59175) | debug | 2026-10-01 | 4 files, +35/-0 | medium-hard | no | no | approved (maintainer) | tests in PR |
| 25 | [58668](https://github.com/vllm-project/vllm/pull/58668) | debug | 2026-10-15 | 2 files, +8/-3 | medium | no | yes | approved (maintainer) | tests in PR |
| 26 | [69626](https://github.com/vllm-project/vllm/pull/69626) | implement | 2026-11-26 | 2 files, +148/-26 | hard | no | yes | approved (contributor) | tests in PR |
| 27 | [68614](https://github.com/vllm-project/vllm/pull/68614) | implement | 2026-11-24 | 7 files, +224/-18 | hard | no | yes | approved (contributor) | tests in PR |

Kinds of work: 16 debug (1, 3, 4, 7, 8, 9, 13, 14, 18–25), 5 optimize (2, 10, 11, 16, 17), 5 implement (5, 6,
15, 26, 27), 1 weak port (12). No stronger port candidate was found in the runtime paths.

Numbers 1–12 were ranked by the selection criteria in the first pass. Numbers 13–23 were found in the second
pass and are ordered by estimated value within that pass. Numbers 24–27 were first-pass reserves.

---

## Candidates

### 1. PR 69899 — [Bugfix][Core] Track unmaterialized blocks in BlockPool to prevent same-step CoW hazards

- URL: https://github.com/vllm-project/vllm/pull/69899
- Merged: 2026-12-10
- Fix commit: `fa947c1c8b03e7d182e608f6bd21179052520fa3`
- Base commit (parent): `7d183981fead779192df8adab38af2e967500be4`
- Kind / size class: debug, multi-file
- Size: 4 files, +111/-35 (`vllm/v1/core/block_pool.py`, `kv_cache_coordinator.py`, `kv_cache_manager.py`,
  `single_type_kv_cache_manager.py`)
- Problem: a block that enters the prefix cache during the current scheduling step has no contents on the
  device until the forward pass of that step runs. If a second request in the same step gets a partial-block
  cache hit on it, the engine makes a copy-on-write copy before the forward pass, from a block that is still
  empty. The old protection existed only for Mamba layers and was keyed on hashes. The fix tracks such blocks
  per block pool, defers the hit or redirects it to an already filled block, and clears the set at each step.
- Check: 4 new unit tests in `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`, for example
  `test_partial_hit_defers_when_only_unmaterialized_full_attention_block_exists` and
  `test_dcp_truncated_partial_hit_reuses_materialized_block_without_chained_cow`. CPU, no weights.
- Difficulty: hard. One invariant spans the pool, the coordinator and three manager types, and full-attention
  and Mamba layers differ on whether a same-step full-block hit is safe.
- AI declared: yes (Antigravity).
- Human review on record: approved by cjackal (contributor).
- Risk: the tests call method names the fix introduces (`new_step_starts` on the pool, a `materialized=`
  argument), so hidden tests must be limited to behaviour through the public allocation calls. The symptom is
  silently wrong KV contents, so the instruction needs care to describe it without describing the fix.

### 2. PR 65285 — [Perf][Core] Cache parked async KV loads' admission reservations

- URL: https://github.com/vllm-project/vllm/pull/65285
- Merged: 2026-11-05
- Fix commit: `14d3ec2b89385a80829b964dec8d387b0448d6f7`
- Base commit (parent): `ef70c6a23fc4875bf014345c264d06e03e174719`
- Kind / size class: optimize, single file
- Size: 1 file, +31/-6 (`vllm/v1/core/sched/scheduler.py`)
- Problem: requests whose KV cache is being loaded from outside the engine wait in a "parked" state, and there
  can be thousands of them. Every admission decision re-summed the block reservation over all parked
  requests, so each scheduling step cost time proportional to the number parked. The fix keeps a running
  total that is updated when a request is parked, promoted, scheduled or finished, and still sums on demand
  for HiSparse.
- Check: a deterministic operation count. The PR's test wraps the existing method
  `_request_remaining_blocks` and asserts it is called only for new requests. A randomised test
  (`test_cached_reservations_admit_like_on_demand_sum`) compares admission decisions with the on-demand sum.
  CPU, mock KV connector, opt-125m configuration file.
- Difficulty: medium-hard. The optimisation is easy to state; keeping the cached total correct across load
  failure, promotion and abort is the real work (`test_failed_load_reservation_keeps_new_async_loads_out`).
- AI declared: yes (Claude Opus 5.5, vllm-agent).
- Human review on record: approved by njhill (maintainer).
- Risk: the upstream tests read private attributes (`_parked_reserved_blocks`). The hidden check should use
  only the call count and the decision equivalence.

### 3. PR 59942 — [Bugfix][Core] Retain encoder cache references for repeated multimodal inputs

- URL: https://github.com/vllm-project/vllm/pull/59942
- Merged: 2026-10-05
- Fix commit: `528772a4bf589fd52eec40bc8ca79c84d99206b5`
- Base commit (parent): `edde9d2ce4b1cb284679fc4cb2500a57bbc5bbe3`
- Kind / size class: debug, single file
- Size: 1 file, +38/-25 (`vllm/v1/core/sched/scheduler.py`)
- Problem: when a request contains the same image twice and both occurrences are scheduled in one step, only
  the first registers a reference in the encoder cache. The entry can then be freed or evicted while the
  request still needs it. The fix returns the duplicate ids from the encoder-scheduling function and
  registers them after allocation, in both the running-request and waiting-request paths.
- Check: `test_same_step_duplicate_encoder_input_stays_cached` in `tests/v1/core/test_scheduler.py`. CPU,
  fake multimodal requests.
- Difficulty: medium. Reference ownership must be traced between the scheduler and the encoder cache manager
  across two code paths.
- AI declared: no.
- Human review on record: approved by Isotr0py (maintainer).
- Risk: only one upstream test, so more hidden cases may be wanted.

### 4. PR 67385 — [Bugfix][Scheduler] Don't let later image requests overtake a request deferred for encoder limits

- URL: https://github.com/vllm-project/vllm/pull/67385
- Merged: 2026-11-19
- Fix commit: `cdb3593068fc338ac0fbe1e96dd4eacafc2eb141`
- Base commit (parent): `fab6445e755c82fce10cba833e372436a7ea3629`
- Kind / size class: debug (starvation), single file
- Size: 1 file, +60/-0 (`vllm/v1/core/sched/scheduler.py`)
- Problem: with chunked prefill switched off and more than one batch in flight, a multimodal request that is
  deferred because of encoder cache or encoder budget limits can wait forever, because later requests keep
  taking the encoder space it needs. The fix holds back later requests that need embeddings in their window,
  but only when the deferred request could ever fit, so the hold always ends.
- Check: about 250 lines of new scheduler tests in `tests/v1/core/test_scheduler.py`. CPU.
- Difficulty: medium-hard. Both starvation and a permanent hold must be avoided, and the draft-model
  lookahead window has to be taken into account.
- AI declared: no (trailers name the author and the merge bot only).
- Human review on record: approved by Isotr0py (maintainer).
- Risk: upstream reworked this area the same day in PR 68799, so several fix designs are acceptable. Hidden
  tests must assert outcomes (which request is scheduled), not the mechanism.

### 5. PR 54625 — [Core] Add cache-aware admission ordering

- URL: https://github.com/vllm-project/vllm/pull/54625
- Merged: 2026-11-04
- Fix commit: `2a777ce26e8315fa503ac5e88b595235d1c2b928`
- Base commit (parent): `586d2f7324bf2d0da2cfd666c7628b6212673b13`
- Kind / size class: implement, multi-file
- Size: 4 files, +113/-0 (`vllm/config/scheduler.py`, `vllm/engine/arg_utils.py`,
  `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/sched/scheduler.py`)
- Problem: add an option that, within the first N waiting requests, admits those whose prefix is already in
  the KV cache first, so that a request with nothing cached does not evict blocks another waiting request
  still needs. It engages only above a cache-usage threshold, never moves blocked or partly computed
  requests, and needs a cache probe that takes no references and allocates nothing.
- Check: 7 tests named `test_cache_aware_admission_*`, including an eviction-protection scenario and a Mamba
  safety case. CPU.
- Difficulty: medium. The reordering rule is fully specified; the work is implementing it against the queue
  types and writing a probe with no side effects.
- AI declared: yes (Cursor Agent, Claude Opus 5, vllm-agent).
- Human review on record: approved by dllehr-amd (contributor, same company as the author). No maintainer
  approval in the review list.
- Risk: the instruction must state the option names and exact semantics, which is normal for an implement task.

### 6. PR 65466 — [Core] Handle new requests and aborts while waiting for model output

- URL: https://github.com/vllm-project/vllm/pull/65466
- Merged: 2026-11-04
- Fix commit: `cbc77173edae0d9e48a5e9f17b8a3f08a3083964`
- Base commit (parent): `56dc7b70ce535c8410b97fa39db3fd5eec379b30`
- Kind / size class: implement, multi-file
- Size: 3 files, +92/-8 (`vllm/v1/engine/core.py`, `vllm/v1/executor/multiproc_executor.py`,
  `vllm/distributed/device_communicators/shm_broadcast.py`)
- Problem: the engine core loop blocks while it waits for the model output of a step, so new requests and
  aborts wait a full step. The change polls for the output while handling "add request", "abort" and
  "executor failed" inputs as they arrive, keeps every other input type back in order until the step
  completes, and returns to a blocking wait after a fixed spin period.
- Check: `tests/v1/engine/test_inputs_during_step.py` (5 tests with a fake pollable future) and
  `tests/v1/executor/test_future_wrapper_poll.py` (4 tests). CPU, no model.
- Difficulty: medium-hard. The ordering guarantees for held-back inputs and for the ordered queue of futures
  are the subtle parts.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by Dao007forever and ivanium (contributors). The author is a maintainer.
- Risk: part of the diff is a `readable()` method on the shared-memory message queue, which borders the
  communication layer. One test depends on the spin duration and should be checked for timing sensitivity.

### 7. PR 58259 — [Bugfix] Fix resumable request + async scheduling handoff race

- URL: https://github.com/vllm-project/vllm/pull/58259
- Merged: 2026-09-28
- Fix commit: `2f4a9759014e9294b4402aeae0fc25c11b47fc7d`
- Base commit (parent): `764413559a1416511002268ac460bbf8e7ddd394`
- Kind / size class: debug, single point
- Size: 1 file, +10/-0 (`vllm/v1/core/sched/scheduler.py`)
- Problem: under async scheduling, a resumable request can finish a turn while a later step for it is still
  in flight. Its computed-token count and output placeholders then include work that has to be thrown away,
  and the next turn resumes from the wrong position. The fix rolls the request back to what has really been
  computed and marks the in-flight output as stale.
- Check: `test_resumable_request_handoff` in `tests/v1/core/test_async_scheduler.py`. CPU.
- Difficulty: medium. The fix is small but needs an understanding of five request counters that interact.
- AI declared: no.
- Human review on record: approved by yewentao256 (maintainer) and sawsa307 (contributor).
- Risk: one upstream test only.

### 8. PR 59494 — [Bugfix][HiSparse] Fix a chunked-prefill preemption livelock

- URL: https://github.com/vllm-project/vllm/pull/59494
- Merged: 2026-10-01
- Fix commit: `3a6963664537ed21172e2ec12e96e3a2dcd3718c`
- Base commit (parent): `26bfdfb6bc5ef85e2128b9ddcf27c369356edd3b`
- Kind / size class: debug (the engine keeps working but makes no progress), multi-file
- Size: 2 files, +46/-28 (`vllm/v1/hisparse/coordinator.py`, `vllm/v1/core/single_type_kv_cache_manager.py`)
- Problem: with HiSparse, a long chunked prefill keeps GPU pages pinned beyond what admission reserved for
  it, is preempted, and then starts again from zero, because the host-side hashes are published only when the
  whole prefix has been written to host memory. This repeats forever. The fix releases pages once the
  request holds as many as admission reserved, and publishes the already written part of the prefix step by step.
- Check: 2 tests in `tests/v1/core/test_prefix_caching.py`
  (`test_hisparse_prefill_reads_host_once_it_fills_admission_window`,
  `test_hisparse_preempted_prefill_resumes_from_durable_prefix`). CPU.
- Difficulty: hard. Two causes act together inside a state machine that spans GPU and host memory.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by LucasWilkinson (shown as contributor by the API).
- Risk: the tests use HiSparse helper fixtures and internals of the coordinator. The HiSparse code changed
  weekly in this period, so the base commit matters.

### 9. PR 70242 — [Bugfix][Scheduler] Free encoder cache hits on zero-token waiting skip

- URL: https://github.com/vllm-project/vllm/pull/70242
- Merged: 2026-12-07
- Fix commit: `643dfc8a61e2060e9ea1d5d1fb9a7cd5af959fbd`
- Base commit (parent): `2d6691427b32f99c8308463f2593ff19e3591bc1`
- Kind / size class: debug (reference leak and wrong accounting), single file
- Size: 1 file, +15/-6 (`vllm/v1/core/sched/scheduler.py`)
- Problem: a waiting request takes references on cached encoder outputs, then ends up with zero tokens to
  schedule and is skipped without giving the references back, so those entries can never be evicted.
  Separately, for encoder-decoder models the existing release call increased the free-slot count although
  those models never took a reference.
- Check: 5 tests, for example `test_waiting_skip_releases_encoder_cache_hits_on_lookahead_zero`,
  `test_waiting_skip_preserves_shared_encoder_cache_owner`,
  `test_waiting_skip_does_not_inflate_encoder_decoder_free_slots`. CPU.
- Difficulty: medium. Several zero-token paths and three exceptions (entry shared with another request,
  mismatch cleanup, encoder-decoder models) must all be handled.
- AI declared: yes (Antigravity, vllm-agent).
- Human review on record: approved by gty111 (maintainer).
- Risk: the diff is small and could be guessed from the symptom; the exception tests keep it non-trivial.

### 10. PR 61724 — [Perf][Core] Skip the null head of sliding-window block tables

- URL: https://github.com/vllm-project/vllm/pull/61724
- Merged: 2026-10-15
- Fix commit: `19b0efce308acf2db6c8740dae7bdbfcdcce21cb`
- Base commit (parent): `4a89316efaf329d690ae6c5e2d7fd9cb078be44c`
- Kind / size class: optimize, multi-file
- Size: 4 files, +48/-8 (`block_pool.py`, `kv_cache_manager.py`, `kv_cache_utils.py`,
  `single_type_kv_cache_manager.py`)
- Problem: requests on sliding-window attention layers carry a long run of placeholder ("null") blocks at
  the start of their block table, for positions that have left the window. Freeing, touching and listing
  blocks walked over all of them. The fix finds the end of that run by binary search, skips it, and also
  corrects the reference-count handling of the null block.
- Check: correctness tests are in the PR (`test_pop_blocks_for_free_trims_null_head`, null reference count
  unchanged). A speed check must be written by us: either a timing ratio between freeing a request with about
  100,000 leading null blocks and one without, with a wide margin, or a count of reads through an
  instrumented block object.
- Difficulty: medium.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by njhill (maintainer).
- Risk: upstream tests name the new helper `null_head_len`. Any timing check must be designed and calibrated by us.

### 11. PR 62850 — [Perf][Multimodal] Make encoder cache free linear in items per request

- URL: https://github.com/vllm-project/vllm/pull/62850
- Merged: 2026-10-24
- Fix commit: `49d634bd6a3dc7433d8fb464821c95c76db85350`
- Base commit (parent): `a5b71c1eb3b0e4def2f0effd8cc4fd0c5e18cc3b`
- Kind / size class: optimize, single file
- Size: 1 file, +26/-9 (`vllm/v1/core/encoder_cache_manager.py`)
- Problem: freeing one multimodal item scanned all the other cached items of the request to see whether the
  same content is still in use, so freeing a request with n items cost n squared steps. The fix keeps a
  per-request count for each content hash.
- Check: a correctness test is in the PR (`test_many_inputs_release_each_hash_at_its_last_occurrence`). A
  speed check must be written by us: a scaling test (time, or number of item look-ups, for 2,000 against
  4,000 items should about double, not quadruple). CPU, no model configuration needed.
- Difficulty: easy-medium. The easiest optimize candidate, but clean and deterministic.
- AI declared: yes (vllm-agent).
- Human review on record: approved by Isotr0py and gty111 (maintainers).
- Risk: probably too easy alone. It follows PR 59942 (candidate 3) in history and protects the same invariant.

### 12. PR 59107 — [Bugfix][CPU][DiffusionGemma] Support narrower canvas w/ sync scheduling

- URL: https://github.com/vllm-project/vllm/pull/59107
- Merged: 2026-09-29
- Fix commit: `e006d761a526d0a69555a59f7c10c0c889babd98`
- Base commit (parent): `1b77cc3d67eddd98c7ecbad7024213a3eeaf7e93`
- Kind / size class: port (weak), multi-file
- Size: 4 files, +25/-21 (`vllm/v1/core/sched/diffusion_scheduler.py`, `vllm/config/vllm.py`,
  `vllm/utils/diffusion.py`, `vllm/v1/engine/input_processor.py`)
- Problem: for text-diffusion models a request may ask for a narrower "canvas" (the number of positions
  generated per step) than the server default. This worked only with the async scheduler and was rejected
  under synchronous scheduling, which is what the CPU backend uses. The change adds a synchronous scheduler
  class that removes padded draft positions, selects it from configuration, and removes the rejection.
- Check: changed tests in `tests/v1/core/test_scheduler.py` (+57 lines) and `tests/test_sampling_params.py`. CPU.
- Difficulty: easy-medium.
- AI declared: no.
- Human review on record: approved by LucasWilkinson and mmastrac (contributors).
- Risk: weak as a port (same code base, different scheduling mode).

### 13. PR 57368 — [Bugfix][Multimodal] Release consumed MRV2 CPU inputs

- URL: https://github.com/vllm-project/vllm/pull/57368
- Merged: 2026-10-26
- Fix commit: `373614f66dc8dc678faaf33223256f814238b7cb`
- Base commit (parent): `a64fc94081cfa3f0061a87e6c0646ed472552a1b`
- Kind / size class: debug (memory growth), multi-file
- Size: 4 files, +88/-3 (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/output.py`,
  `vllm/v1/worker/gpu/mm/encoder_cache.py`, `vllm/v1/worker/gpu/model_runner.py`)
- Problem: the worker keeps each request's raw multimodal input tensors in CPU memory until the request
  finishes, although they are not needed once the encoder output has been used and is in the KV cache. The
  fix has the scheduler tell the worker which inputs are confirmed used (counting only progress that is not
  still in flight or speculative) and send an input again if the request goes back (preemption, failed KV load).
- Check: 4 scheduler tests (`test_cpu_encoder_input_updates_wait_for_completed_prefill`,
  `..._resume_and_abort`, `..._restore_after_kv_load_failure`, `..._preserve_shm_handles`) and 2 worker-side
  unit tests in `tests/v1/worker/test_encoder_runner.py`. The PR's
  `tests/models/multimodal/generation/test_memory_leak.py` needs a real model and must be left out.
- Difficulty: hard. It needs a new message from scheduler to worker and a rule for "confirmed" progress that
  holds under async scheduling, preemption and replay.
- AI declared: yes (vllm-agent).
- Human review on record: approved by Isotr0py and gty111 (maintainers).
- Risk: the instruction has to name the message field (`encoder_input_updates`) for hidden tests to reach
  it, which reveals part of the design. Not checked: whether `test_encoder_runner.py` imports anything that
  needs a GPU.

### 14. PR 57696 — [Bugfix][V1] Reject encoder-cache hits with mismatched embedding counts

- URL: https://github.com/vllm-project/vllm/pull/57696
- Merged: 2026-09-24
- Fix commit: `bbc4ddeca9ece9851aad26f03afc4bab37c6e8df`
- Base commit (parent): `b44895cf932be890235b700b49b0753261cf5b97`
- Kind / size class: debug, multi-file
- Size: 2 files, +74/-4 (`vllm/v1/core/encoder_cache_manager.py`, `vllm/v1/core/sched/scheduler.py`)
- Problem: the encoder cache is keyed by a content identifier that the client may supply. If the same
  identifier is reused for an input with a different number of embeddings, the scheduler treats it as a
  cache hit and the request reads an entry of the wrong size. The fix records the embedding count for each
  entry, fails only the request that does not match (also when two items of the same step disagree), and
  restores any reference state taken before the mismatch was found.
- Check: 4 scheduler tests (`test_encoder_cache_rejects_mismatched_embed_count`,
  `test_encoder_cache_embed_count_mismatch_restores_prior_hit_state`,
  `test_encoder_cache_rejects_mismatched_embed_count_within_request`,
  `test_encoder_cache_accepts_matching_embed_count`) and 1 encoder-cache-manager test. CPU.
- Difficulty: medium. The error path must not leak references or disturb other requests.
- AI declared: no (the only trailer is the merge bot).
- Human review on record: approved by Isotr0py and gty111 (maintainers).
- Risk: one test asserts on a log message; drop or loosen it.

### 15. PR 54627 — [Core] Apply prefill_schedule_interval outside data parallelism

- URL: https://github.com/vllm-project/vllm/pull/54627
- Merged: 2026-10-15
- Fix commit: `ed3050add4abd770b118ad6fa337bdde0ba2ae08`
- Base commit (parent): `c825e1d235896694ca50160286440859ed46d7d3`
- Kind / size class: implement, multi-file
- Size: 2 files, +84/-3 (`vllm/config/scheduler.py`, `vllm/v1/core/sched/scheduler.py`)
- Problem: the option "admit prefill only every N steps" worked only when a data-parallel coordinator drove
  it. The change makes a single engine apply it itself: hold all prefill (new admissions and further chunks
  of prompts already started) until N executed steps have passed since the last step that carried prefill.
  It must never leave the model idle and must stop holding when the waiting queue cannot drain.
- Check: 7 tests (`test_local_prefill_interval_holds_prefill_between_bursts`,
  `test_empty_schedule_does_not_advance_the_prefill_cadence`,
  `test_prefill_cadence_counts_executed_steps_not_schedule_calls`,
  `test_local_prefill_interval_never_idles_the_model`, and three more). CPU.
- Difficulty: medium. The edge cases are the content: empty steps, requests with one token left after a full
  cache hit, never idling.
- AI declared: yes (Cursor Agent, Claude Opus 5).
- Human review on record: approved by dllehr-amd (contributor, same company as the author). No maintainer
  approval in the review list.
- Risk: PR 66224 later simplified this code, so more than one design is valid. Hidden tests should assert
  step-by-step scheduling outcomes only.

### 16. PR 55223 — [Perf] Eliminate full-history reasoning scans for structured outputs

- URL: https://github.com/vllm-project/vllm/pull/55223
- Merged: 2026-09-08
- Fix commit: `29f46ac475322cfc14ced890825b9a149ada3608`
- Base commit (parent): `73f61d12aa5cfa55092bb45b582475b4e2ba20ff`
- Kind / size class: optimize, multi-file
- Size: 4 files, +132/-42 (`vllm/v1/structured_output/__init__.py` +71/-42; the rest in `vllm/parser/`)
- Problem: when output is constrained by a grammar, the model also has a free "reasoning" phase, and
  speculative decoding is on, the structured-output manager copied the request's whole token history and
  scanned it again for every draft token, to find where reasoning ends. The cost of each step therefore grew
  with the length of the conversation. The fix finds the end-of-reasoning position once per group of draft
  tokens and scans only new tokens.
- Check: deterministic, no timing. The PR's `tests/v1/structured_output/test_reasoning_structured_output.py`
  uses a token-history class (`UntouchableTokenIds`) built to detect access to the full history. Two more
  tests in `tests/v1/spec_decode/test_mtp_structured_output.py` check behaviour. CPU.
- Difficulty: medium-hard. Padding left by rejected draft tokens and older parsers whose check depends on
  token order must keep working.
- AI declared: no.
- Human review on record: approved by yewentao256 (maintainer).
- Risk: about 60 changed lines are in `vllm/parser/`, the reasoning-parser side that borders the serving
  layer. Not checked: whether the tests download a tokenizer (`make_qwen3_reasoner`). The change is two
  months older than the main group of candidates.

### 17. PR 62784 — [Spec Decode][MRV2] Skip drafting in steps where no request can use the drafts

- URL: https://github.com/vllm-project/vllm/pull/62784
- Merged: 2026-10-22
- Fix commit: `856b98415be95893a1b5b26adeb238783bcf91fe`
- Base commit (parent): `f0abb2f828ef7e52c9de18dcf0e90ad1fdb52c87`
- Kind / size class: optimize (skip wasted work), multi-file
- Size: 6 files, +105/-2 (`vllm/v1/core/sched/scheduler.py` +60, `vllm/v1/core/sched/output.py`,
  `vllm/v1/worker/gpu/dp_utils.py`, `vllm/v1/worker/gpu/model_runner.py`, two speculator files)
- Problem: the draft model ran after every step, also after steps where no scheduled request could ever use
  its proposals: prefill chunks that are not the last one, or requests certain to reach their token limit.
  The scheduler now works out for each step whether the drafts are provably unused (allowing for steps still
  in flight under async scheduling), and the worker skips drafting only if every data-parallel copy agrees.
- Check: deterministic. The per-step sequence of the skip flag for a scripted workload
  (`test_skip_drafts_only_when_no_request_can_use_them`, `test_drafts_unused_with_async_placeholders`), plus
  `tests/v1/worker/test_gpu_dp_utils.py` for the all-copies rule. The criterion is "no more draft-model runs
  than the reference solution, outputs unchanged".
- Difficulty: medium. Deciding when drafts are provably unused, also under async scheduling, is the subtle part.
- AI declared: yes (Claude Opus 5.5, vllm-agent).
- Human review on record: approved by TheEpicDolphin (maintainer).
- Risk: hidden tests need the flag name (`skip_drafts` on the scheduler output), so the instruction must
  name it. Not confirmed: that the worker-side tests run without a GPU.

### 18. PR 47616 — [Bugfix][Spec Decode] Trim token_ids/logprobs left past a stop string under speculative decoding

- URL: https://github.com/vllm-project/vllm/pull/47616
- Merged: 2026-10-10
- Fix commit: `51144dd83ec557afa6fc6032bbf03d7f50a55b89`
- Base commit (parent): `35e920d671539d7066b648dc82058f8ef5348b9f`
- Kind / size class: debug, multi-file
- Size: 2 files, +49/-9 (`vllm/v1/engine/detokenizer.py`, `vllm/v1/engine/output_processor.py`)
- Problem: when several tokens are accepted in one step and a stop string is completed in the middle of
  them, the text was cut correctly but the token ids, log-probabilities and sampling masks still contained
  the tokens after the stop. The minimum-token setting was also checked once per step, not per token. The
  fix records the text position at each token boundary and cuts all per-token outputs at the same place.
- Check: `tests/detokenizer/test_stop_string_while_stop_model_terminates.py`
  (`test_stop_string_trims_speculative_overflow`, `test_stop_string_min_tokens_within_step`). CPU.
- Difficulty: medium.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by njhill (maintainer).
- Risk: this is state of the output processor, which runs in the front-end process and borders the serving
  layer. Tests under `tests/detokenizer/` normally load a small tokenizer (files only, no weights); which
  one this file uses was not checked.

### 19. PR 58778 — [Bugfix][Core] Keep resumable sessions that stop while preempted

- URL: https://github.com/vllm-project/vllm/pull/58778
- Merged: 2026-10-17
- Fix commit: `f98ae6a9fd2c73a2f80dd9fe4c534676f689394d`
- Base commit (parent): `2067297b2f15f0776be6d2a7e1b435bd20af60c1`
- Kind / size class: debug, multi-file
- Size: 2 files, +22/-9 (`vllm/v1/core/sched/scheduler.py` +14/-9, `vllm/v1/engine/async_llm.py` +8)
- Problem: when a turn of a resumable session stops while the request is preempted (a late output arrives),
  the session was put back in the waiting queue and then removed again by the cleanup of stopped requests,
  so it could be lost or sit in two queues. On resume, its tokens were also cut at the computed-token count,
  which is wrong after preemption has reset that count. The fix re-queues continuing sessions after the
  removal and cuts at "all tokens except the last sampled one".
- Check: `tests/v1/streaming_input/test_scheduler_streaming.py`
  (`test_session_resumes_after_stop_while_preempted`, run for two cases;
  `test_non_resumable_request_stays_dequeued_after_stop_while_preempted`). CPU.
- Difficulty: medium. It crosses preemption, stop handling and session resume.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by njhill (maintainer), twu3202 and yzong-rh (contributors).
- Risk: the `async_llm.py` part (reject resumable requests for encoder-only and diffusion models) is a
  separate small validation; leave its test out or make it optional.

### 20. PR 61976 — [Bugfix][Core] Keep scheduling running requests after a priority self-preemption

- URL: https://github.com/vllm-project/vllm/pull/61976
- Merged: 2026-10-26
- Fix commit: `ceb01b6ddf6e19510ba138f810d38dd70e665f52`
- Base commit (parent): `636da2476d184b44e670449498ec850fbfaab8d6`
- Kind / size class: debug, single point
- Size: 1 file, +10/-0 (`vllm/v1/core/sched/scheduler.py`)
- Problem: under priority scheduling, when a running request cannot get blocks and is itself the
  lowest-priority one, it preempts itself and the loop over running requests stops there. The
  higher-priority requests after it get no tokens in that step, although the preemption has just freed the
  blocks they need.
- Check: **must be written by us; the PR contains no test.** It can be written with existing helpers:
  `create_scheduler(scheduling_policy="priority", num_blocks=<small number>)` and the existing
  priority-preemption tests in `tests/v1/core/test_scheduler.py` as a model. Fill the cache, schedule one
  step, and assert that the higher-priority requests placed after the self-preempted one are scheduled in
  the same step. CPU.
- Difficulty: medium. The fix is small, but the symptom (lower throughput, no error) is hard to locate.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by yewentao256 (maintainer).
- Risk: the check is unvalidated until we write and run it. The fix is 10 lines, so the instruction must
  describe the symptom only.

### 21. PR 65463 — [Bugfix][KV Cache] Re-fit `--max-model-len auto` after the extensible KV cache shrinks

- URL: https://github.com/vllm-project/vllm/pull/65463
- Merged: 2026-11-06
- Fix commit: `3204273e8d5eacada60976c7a0102c6d95064c44`
- Base commit (parent): `2e4da26899d8404ab24a41bce1ffa71d077029a3`
- Kind / size class: debug (memory accounting), multi-file
- Size: 6 files, +111/-18 (`vllm/v1/core/kv_cache_planning.py` +86/-12, `vllm/v1/engine/core.py`,
  `vllm/v1/worker/gpu/model_runner.py`, three speculator files)
- Problem: with the "extensible KV cache" option, the automatically chosen maximum context length is fitted
  to memory reserved before graph capture and warm-up. Those then take memory and the cache is made smaller,
  but the context length was not fitted again, so the engine announced a length that the final cache cannot
  hold. The fix fits it again from the final block count, passes the new length to workers and draft models,
  and gives a clear error when nothing fits.
- Check: 3 tests in `tests/v1/core/test_kv_cache_planning.py`
  (`test_finalize_extensible_kv_cache_refits_auto_max_model_len`, `..._warns_when_short`, `..._no_room`) and
  1 speculator test. CPU for the planning tests.
- Difficulty: medium. A fair share of the diff is log messages.
- AI declared: yes (Claude Opus 5.5, vllm-agent).
- Human review on record: approved by njhill (maintainer).
- Risk: tests on warning text are brittle; keep the numeric tests. Not confirmed: that the speculator test
  runs without a GPU.

### 22. PR 49391 — [Bugfix][Spec Decode] Select earliest-completing stop string in check_stop_strings

- URL: https://github.com/vllm-project/vllm/pull/49391
- Merged: 2026-07-23
- Fix commit: `1ad84fea866bc478942efa8550036ffa52a51283`
- Base commit (parent): `12213c67951b71cd6d750cc059a87a53641e8730`
- Kind / size class: debug, single point
- Size: 1 file, +29/-11 (`vllm/v1/engine/detokenizer.py`)
- Problem: when several tokens arrive in one step and more than one stop string matches in the new text, the
  function returned the first match in the order of the stop list, not the one completed earliest in the
  text. The output therefore differed from generating one token at a time.
- Check: 6 tests of the function alone in `tests/detokenizer/test_check_stop_strings.py`; no model,
  tokenizer or configuration needed. CPU.
- Difficulty: easy-medium. One function, but with real corner cases (end position against start position,
  ties, keeping the stop string in the output).
- AI declared: no.
- Human review on record: approved by njhill (maintainer).
- Risk: five months old, so it needs its own environment. It may be too easy for the target difficulty.

### 23. PR 51694 — [Bugfix][KV Cache] Fix incremental multimodal block hashing

- URL: https://github.com/vllm-project/vllm/pull/51694
- Merged: 2026-09-25
- Fix commit: `e6c07ea5763bada5da789ed437851ee1526fd5a8`
- Base commit (parent): `36f94d5fe8a3953f1ad340de3c5aaec909765243`
- Kind / size class: debug, single point
- Size: 1 file, +10/-6 (`vllm/v1/core/kv_cache_utils.py`)
- Problem: prefix-cache block hashes are computed step by step as tokens are added to a request. When
  hashing continued part-way through a prompt with several multimodal items, the code assumed that only the
  last item could matter. Blocks that overlap an earlier item got a hash different from the one computed in
  a single pass, so identical prompts missed the cache or produced inconsistent keys.
- Check: `test_request_block_hasher_incremental_append_with_multiple_mm_features` in
  `tests/v1/core/test_kv_cache_utils.py` (the step-by-step result must equal the single-pass result). CPU.
- Difficulty: medium. The diff is small, but the cause is a wrong assumption in hashing state that the
  symptom does not point to.
- AI declared: no.
- Human review on record: approved by njhill (maintainer).
- Risk: one upstream test. A stronger hidden check (step-by-step equals single-pass over random layouts)
  would have to be written by us.

### 24. PR 59175 — [Bugfix][Core] Fix mamba prefill checkpoint block reservation and prompt-end eviction in align mode

- URL: https://github.com/vllm-project/vllm/pull/59175
- Merged: 2026-10-01
- Fix commit: `7e583e615c20ee4ff0cd82aac592c7d6310aa7c3`
- Base commit (parent): `42f0c17ea755a70656f92d278ba086e31fc72086`
- Kind / size class: debug, multi-file
- Size: 4 files, +35/-0 (`kv_cache_coordinator.py`, `kv_cache_manager.py`, `sched/scheduler.py`,
  `single_type_kv_cache_manager.py`)
- Problem: for Mamba layers the engine saves a "checkpoint" of the running state during prefill so later
  requests can reuse it. The code that predicts how many blocks a request needs reserved a checkpoint block
  on every prefill chunk, while the worker writes one only on the chunk that reaches the end of prefill
  (when only some states are kept). Prediction and real allocation drifted apart: too much was reserved and
  the checkpoint at the end of the prompt was evicted.
- Check: 3 tests in `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`
  (`test_prompt_end_checkpoint_survives_block_aligned_cache_count`,
  `test_intermediate_chunk_checkpoint_reserved_only_under_dense_retention`,
  `test_checkpoint_reservation_matches_worker`). CPU.
- Difficulty: medium-hard. One has to find that predictor and worker disagree and pass the end-of-prefill
  position through three layers of code.
- AI declared: no.
- Human review on record: approved by njhill (maintainer).
- Risk: much of the diff adds one parameter to many function signatures. The Mamba code changed heavily
  later (PR 70994), so the base commit matters.

### 25. PR 58668 — [Bugfix][Core] Uncount stop-trimmed spec tokens from num_computed_tokens

- URL: https://github.com/vllm-project/vllm/pull/58668
- Merged: 2026-10-15
- Fix commit: `d486219fc2f27a981d6eda53eb2b95bfde1a1d63`
- Base commit (parent): `49f944be3e9fa12cbff5f30ea5ed8e1efa534e20`
- Kind / size class: debug, two files but small
- Size: 2 files, +8/-3 (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/async_scheduler.py`)
- Problem: when a stop condition falls inside a group of accepted draft tokens, the tokens after the stop
  are removed from the output but stay counted as computed. A resumable request then continues from too far
  ahead, and under async scheduling the placeholder count is reduced by the wrong number of tokens.
- Check: `test_next_chunk_fully_computed_after_stop_on_accepted_draft` (run for sync and async scheduling) in
  `tests/v1/streaming_input/test_scheduler_streaming.py`. CPU.
- Difficulty: medium. A tiny fix, but two counters in two classes must stay consistent.
- AI declared: yes (Claude Opus 5.5).
- Human review on record: approved by njhill (maintainer) and yzong-rh (contributor).
- Risk: close to a one-line change per file; admit only if small but subtle fixes are acceptable.

### 26. PR 69626 — [Core][Perf] Deprioritize superseded Mamba prefix-cache states

- URL: https://github.com/vllm-project/vllm/pull/69626
- Merged: 2026-11-26
- Fix commit: `7d7d8a9097127c08adf3980bcb9b8dd18834ec7a`
- Base commit (parent): `01eb54eeb140cac834bad88a565239081afab00c`
- Kind / size class: implement (cache eviction policy), multi-file
- Size: 2 files, +148/-26 (`single_type_kv_cache_manager.py`, `kv_cache_coordinator.py`)
- Problem: in multi-turn chats on models with Mamba layers, each turn leaves a cached state that the next
  turn replaces, and those old states fill the cache when eviction is simply "least recently used first".
  The change tracks the latest state of each conversation and, when a finished request extends one, moves
  the replaced state to the front of the eviction order. It keeps one previous state for the case that a
  turn is repeated, and never moves states shared by several conversations.
- Check: 5 tests in `tests/v1/core/test_prefix_caching.py` (`test_mamba_deprioritize_superseded_state`,
  `..._keeps_shared_prefix_junction`, `..._skips_referenced_state`,
  `..._preempted_request_keeps_old_state`, `..._preserves_shared_fork_fallback`). CPU.
- Difficulty: hard.
- AI declared: yes (Antigravity).
- Human review on record: approved by aoshen02 (contributor). No maintainer approval in the review list.
- Risk: the policy is so specific that the instruction must spell it out, which turns the task into
  "implement this specification". It uses a pool method (`deprioritize_blocks`); not confirmed that this
  method exists at the base commit.

### 27. PR 68614 — [Core][PP] Admit new requests past idle empty steps, and size prefill microbatches from the backlog

- URL: https://github.com/vllm-project/vllm/pull/68614
- Merged: 2026-11-24
- Fix commit: `249e652909228b61bba2c409ca5ae6c84d236783`
- Base commit (parent): `3b0c94e6355458142d481d4a68a56461b00bf1ce`
- Kind / size class: implement, multi-file
- Size: 7 files, +224/-18 (new `vllm/v1/core/sched/pp_utils.py` +87, `sched/scheduler.py`,
  `sched/interface.py`, `vllm/v1/engine/core.py`, `kv_cache_manager.py`, `vllm/config/scheduler.py`,
  `vllm/engine/arg_utils.py`)
- Problem: with pipeline parallelism two things were wasteful. New requests waited behind in-flight steps
  that were empty, and a light prefill load was sent as one large batch that left the other stages idle. The
  change admits new requests past idle empty steps, and limits the tokens of each step to (prefill work not
  yet cached, divided by the number of stages) with a lower bound, using a cache look-up whose result is
  remembered per request.
- Check: about 10 tests: `test_pp_microbatch_cap*` and `test_should_schedule_skips_idle_steps` in
  `tests/v1/core/test_async_scheduler.py`, `test_extend_cached_prefix` in `tests/v1/core/test_prefix_caching.py`,
  and `tests/v1/engine/test_batch_queue_pp_admission.py`. All use mocks; several GPUs are not needed.
- Difficulty: hard.
- AI declared: yes (Claude Opus 5.5, vllm-agent).
- Human review on record: approved by gau-nernst (contributor). The author is a maintainer.
- Risk: two features in one PR, so the instruction is long, and the tests name the new class
  `PPMicrobatchCap`. The task could be narrowed to the batch-size half only.

---

## Time clusters

Tasks at nearby commits may be able to share one dependency environment. This was not verified.

| Cluster | Dates | Candidates (PR numbers) |
|---|---|---|
| A | 2026-07-23 | 22 (49391) — alone, needs its own environment |
| B | 2026-09-08 | 16 (55223) — alone, or possibly with C |
| C | 2026-09-24 to 2026-10-05 | 14 (57696), 23 (51694), 7 (58259), 12 (59107), 8 (59494), 24 (59175), 3 (59942) |
| D | 2026-10-10 to 2026-10-26 | 18 (47616), 10 (61724), 15 (54627), 25 (58668), 19 (58778), 17 (62784), 11 (62850), 13 (57368), 20 (61976) |
| E | 2026-11-04 to 2026-11-06 | 5 (54625), 6 (65466), 2 (65285), 21 (65463) |
| F | 2026-11-19 to 2026-12-10 | 4 (67385), 27 (68614), 26 (69626), 9 (70242), 1 (69899) |

"Model Runner V1" (the older of two worker implementations) was removed on 2026-11-07 in commit `aac1b2a4f`,
between clusters E and F. Dependencies may differ across that date.

## Other notes for selection

- AI assistance is declared on 18 of the 27. The nine without a declaration are candidates 3, 4, 7, 12, 14,
  16, 22, 23, 24 (PRs 59942, 67385, 58259, 59107, 57696, 55223, 49391, 51694, 59175).
- No maintainer approval in the review list (recorded only, not a criterion): candidates 1, 5, 15, 26 have
  contributor approvals only; candidates 6, 8, 12, 27 have contributor approvals and, for 6 and 27, a
  maintainer as author. The "maintainer / contributor" labels are the `author_association` values returned
  by the API (`MEMBER` / `CONTRIBUTOR`) and may understate a reviewer's role in the project.
- Multi-device placement inside one process: only candidate 27 touches it (pipeline parallelism, testable
  with mocks). Other multi-device changes in the window were between processes and belong to the
  communication layer.
- Candidates that touch the same code and should not both be chosen without checking overlap: 3 and 11
  (encoder cache references), 4 and 9 (encoder deferral in the waiting loop), 7, 19 and 25 (resumable
  sessions), 18 and 22 (stop strings with several tokens per step).

## Looked at and rejected

Basis is given for each: "diff read" or "statistics only".

| PR | Title (short) | Commit | Reason | Basis |
|---|---|---|---|---|
| 60269 | Reduce free KV cache queue overhead | `e161a0798` | Local-variable micro-optimisation; no difference that can be measured deterministically. | diff read |
| 65831 | Reduce per-block CPU cost of block allocation | `518c624a1` | A bundle of micro-optimisations; the gain is a constant factor in timing, which would be unstable to measure. | diff read |
| 65300 | Keep token and block id lists out of the cyclic garbage collector | `0f01fd2b0` | 11 source files reaching into `entrypoints/`; narrow idea, wide spread across layers. | statistics, part of diff |
| 61589 | Lookahead block hashes for EAGLE prefix caching | `2fb320d83` | 13 source files and 14 test files, touching configuration, KV events and Mamba checkpoints; too large and design-specific. | statistics only |
| 68866 | Admit external encoder cache hits after local compute is exhausted | `f6731bff0` | Half the diff is in `vllm/distributed/ec_transfer`, the communication layer. | statistics only |
| 60553 | Encoder cache deadlock with drafter look-ahead | `1641765ff` | The fix mostly removes an earlier deferral; the instruction would give the solution away. | diff read |
| 59383 | Return lazily offloaded GPU blocks to the eviction end | `a92efadb3` | One boolean flag passed through; too small. | diff read |
| 68799 | Free consumed encoder inputs at schedule time | `12924016e` | Crosses the Rust front end and the input processor. | statistics only |
| 58947 | Rework scheduler `skipped_waiting` queue | `42dbe4578` | A refactor; no single failing behaviour to test. | statistics only |
| 64616 | LoRA KeyError when a name is reloaded with requests in flight | `eecf8dbb2` | The fix only changes equality and hash of `LoRARequest`; the instruction would give it away. | diff read |
| 61618 | Keep failed LoRA activations retryable | `83db1ab49` | +2/-2 lines, no test. | statistics only |
| 71201 | LoRA CPU cache pin leak when the GPU pin fails | `be920925d` | +3/-1 lines. | statistics only |
| 47725 | Refresh LoRA slot metadata when slots are reassigned | `392d1b4d2` | +7/-1 lines. A real bug, but small. | statistics only |
| 55931 | Non-blocking structured-output grammar poll | `9815732c1` | 8 source lines. | statistics only |
| 61047 | Drain grammar compilation tasks before releasing the backend | `314ab8cff` | 9 source lines. | diff read |
| 43931 | Clear stale allowed-token mask in `InputBatch.condense` | `fba47397f` | 1 source line. | statistics only |
| 48419 | Allowed-token mask aliasing in `InputBatch.swap_states` | `974cb6515` | 8 source lines. | statistics only |
| 49613 | Thinking-budget asymmetric swap | `c94cdd0ae` | 4 source lines. | statistics only |
| 60306 | Count unscheduled running requests toward `max_loras` | `3e58641d1` | +3/-2 source lines. | statistics only |
| 59029 | Schedule encoder-only prompts larger than one step | `2e52a558f` | 1 source line. | statistics only |
| 59103 | Drop stale block hashes when a session truncates tokens | `2b32d9ac6` | 1 source line. | statistics only |
| 60960 | Bound prefix cache reuse by the first requested prompt score | `e1e77a279` | 24 files across the Rust front end, connectors, sampling parameters and the worker. | statistics only |
| 51488 | Reject new requests while generation is paused | `d5b36699b` | 34 files, mostly Rust front end and entrypoints; serving-layer work. | statistics only |
| 51899 | Tag prefix-cache extra keys by source | `765872e7e` | Changes the hash-key format across KV events and the offload connector; crosses layers. | statistics only |
| 66720 | Sibling cache hits in n>1 prefill statistics | `e66bede56` | Statistics-only fix; its only test is in `tests/v1/engine/test_llm_engine.py`, which is believed to run a real model (not verified). | statistics only |
