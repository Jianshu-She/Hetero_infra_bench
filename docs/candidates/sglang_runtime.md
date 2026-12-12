# SGLang candidates for the Runtime layer

Source repository: https://github.com/sgl-project/sglang. Searched on 2026-12-12 in a local clone at commit `4472e27a4b2a0d16ac3ac20de92a216a75078258`, plus one unauthenticated GitHub API call per pull request (PR) for its review records.

27 candidates are listed: 24 ranked, then 3 lower-value extras (#25–27). A list of rejected PRs and notes on overlap follow.

## How to read this file

- **Fix / base**: the merge commit of the PR and its parent. The task starts from the base.
- **Size**: files / changed lines (added + deleted), not counting tests and docs. Rust files are counted separately where present.
- **Needs GPU**: whether the tests in the PR need one NVIDIA GPU. "No" means the tests are registered in the project's CPU test suite and use fake requests and pools. No candidate needs model weights or a running server, unless stated.
- **AI declared**: whether the squash commit message has a co-author line naming a model.
- **Human review on record**: what the GitHub review records show. This is recorded as a fact only; it is not an admission requirement, and the ranking does not use it.
- **Check**: "tests in PR" means the PR adds or changes unit tests that can serve as the hidden check. "Must be written by us" means the PR has no usable test.

## What was not verified

- No test was run. "Fails before the fix, passes after" is inferred from reading the diffs.
- The source diff of every candidate was read. For #39294, #48409, #46500, #45951 and #50122 the first 70–110 changed lines and the file list were read, not every hunk.
- Who pressed merge, and the account type of each PR author, were not checked. Authors are taken from the commit; none is a `[bot]` account.
- "AI declared" covers the commit message only. PR descriptions were not searched for an AI-assistance checkbox.
- An automatic reviewer (`claude[bot]`) comments on many PRs. It is a reviewer, not an author, and is not counted as human review.
- Review records were not fetched for #41872 and #44351.
- For the optimize candidates that need a timing check, the size of the speedup was not measured.

## Summary table

| # | PR | Kind | Merged | Size (non-test) | Difficulty | Needs GPU? | AI declared | Human review on record | Check |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [#39294](https://github.com/sgl-project/sglang/pull/39294) | debug | 2026-10-17 | 5 files / 415 lines | hard | no | no | comments from a collaborator, no approval | tests in PR |
| 2 | [#36713](https://github.com/sgl-project/sglang/pull/36713) | debug | 2026-09-10 | 5 files / 224 lines | hard | no for the main test file; one other file yes | no | approved | tests in PR |
| 3 | [#39982](https://github.com/sgl-project/sglang/pull/39982) | debug | 2026-10-04 | 1 file / 119 lines | hard | no | no | comments from a collaborator, no approval | tests in PR |
| 4 | [#51682](https://github.com/sgl-project/sglang/pull/51682) | debug | 2026-12-06 | 3 files / 98 lines | hard | no | no | comments from two collaborators, no approval | tests in PR |
| 5 | [#38480](https://github.com/sgl-project/sglang/pull/38480) | debug | 2026-10-04 | 3 files / 64 lines Python + 6 files / 189 lines Rust | hard | yes | no | approved (two collaborators) | tests in PR |
| 6 | [#43170](https://github.com/sgl-project/sglang/pull/43170) | optimize | 2026-10-18 | 2 files / 112 lines | hard | yes | no | comments from a collaborator, no approval | tests in PR (operation count) |
| 7 | [#48409](https://github.com/sgl-project/sglang/pull/48409) | implement | 2026-11-16 | 4 files / 302 lines | hard | no | no | approved | tests in PR |
| 8 | [#46606](https://github.com/sgl-project/sglang/pull/46606) | debug | 2026-11-02 | 2 files / 109 lines | medium | no | no | approved | tests in PR |
| 9 | [#35957](https://github.com/sgl-project/sglang/pull/35957) | debug | 2026-08-25 | 4 files / 62 lines | medium | no | no | none | tests in PR |
| 10 | [#46022](https://github.com/sgl-project/sglang/pull/46022) | debug | 2026-11-16 | 1 file / 75 lines | medium | no | no | comments from a collaborator, no approval | tests in PR (one test; add more) |
| 11 | [#34012](https://github.com/sgl-project/sglang/pull/34012) | implement | 2026-09-17 | 7 files / 128 lines | medium–hard | no | no | approved (two collaborators) | tests in PR |
| 12 | [#46500](https://github.com/sgl-project/sglang/pull/46500) | implement | 2026-10-29 | 3 files / 261 lines | medium–hard | no | no | approved | tests in PR |
| 13 | [#47578](https://github.com/sgl-project/sglang/pull/47578) | optimize | 2026-11-25 | 1 file / 227 lines | medium–hard | no | no | approved | tests in PR cover correctness; speed check must be written by us |
| 14 | [#44401](https://github.com/sgl-project/sglang/pull/44401) | debug | 2026-10-14 | 2 files / 25 lines | medium | no | no | none | tests in PR |
| 15 | [#51229](https://github.com/sgl-project/sglang/pull/51229) | implement | 2026-12-07 | 3 files / 55 lines | medium | no | no | approved | tests in PR |
| 16 | [#44823](https://github.com/sgl-project/sglang/pull/44823) | debug | 2026-11-12 | 4 files / 34 lines | medium | no | yes | approved | tests in PR |
| 17 | [#50955](https://github.com/sgl-project/sglang/pull/50955) | debug | 2026-11-20 | 2 files / 35 lines | medium | no | yes | comments from two collaborators, no approval | tests in PR |
| 18 | [#41593](https://github.com/sgl-project/sglang/pull/41593) | implement | 2026-10-08 | 6 files / 103 lines | medium | no | yes | comments from a collaborator, no approval | tests in PR |
| 19 | [#35204](https://github.com/sgl-project/sglang/pull/35204) | debug | 2026-09-17 | 1 file / 74 lines | medium | no | no | approved | tests in PR (small) |
| 20 | [#51644](https://github.com/sgl-project/sglang/pull/51644) | optimize | 2026-12-08 | 1 file / 99 lines | medium | no | no | approved | tests in PR cover correctness; speed check must be written by us |
| 21 | [#37324](https://github.com/sgl-project/sglang/pull/37324) | optimize | 2026-09-02 | 2 files / 50 lines | medium | no | yes | approved | must be written by us |
| 22 | [#50122](https://github.com/sgl-project/sglang/pull/50122) | implement | 2026-11-15 | 9 files / 245 lines Python + 5 files / 339 lines Rust | hard | yes | no | approved | tests in PR |
| 23 | [#45951](https://github.com/sgl-project/sglang/pull/45951) | optimize | 2026-10-29 | 7 files / 168 lines | medium–hard | no | no | approved | tests in PR (allocation and eviction counts) |
| 24 | [#43298](https://github.com/sgl-project/sglang/pull/43298) | debug | 2026-10-10 | 1 file / 4 lines | medium to find, trivial to fix | PR test yes; our check no | no | none | must be written by us |
| 25 | [#48117](https://github.com/sgl-project/sglang/pull/48117) | debug | 2026-11-11 | 1 file / 43 lines | easy–medium | no | no | comments only, no approval | tests in PR |
| 26 | [#48592](https://github.com/sgl-project/sglang/pull/48592) | implement | 2026-11-21 | 1 file / 29 lines | easy | no | no | approved | tests in PR |
| 27 | [#41872](https://github.com/sgl-project/sglang/pull/41872) | debug | 2026-10-12 | 1 file / 19 lines | easy | no | no | not checked | tests in PR |

Spread over kinds of work: 15 debug, 7 implement, 5 optimize, 0 port. No good port candidate was found in this layer; the only real one (#32710, a Rust port of the prefix tree) is about 40,000 lines.

Spread over time: 25 of the 27 were merged between 2026-09-10 and 2026-12-08. The other two are #37324 (2026-09-02) and #35957 (2026-08-25). The densest group is 2026-10-04 to 2026-12-08.

## Candidates

### 1. #39294 — [Fix] unified-memory: Bound joint reclaim and preserve cached prefixes

- URL: https://github.com/sgl-project/sglang/pull/39294
- Merged: 2026-10-17. Author: SuperSong.
- Fix commit: `ee30dc4d40993045273f0a90260db7efa302c214`
- Base commit: `ae28306a74fc9ba56daab9ccb06dcf45659f58af`
- Kind: debug. Size: multi-file, 5 files / 415 lines (`mem_cache/allocator/unified_hybrid_swa.py` 320, `mem_cache/unified_radix_cache.py`, `mem_cache/base_prefix_cache.py`, `mem_cache/allocation.py`, `mem_cache/allocator/base.py`).
- Problem: three memory pools (full-attention KV, sliding-window KV, recurrent state) share one block of GPU memory. When an allocation needs space, eviction from the prefix cache asks for too much (a cautious per-request page pad) and keeps evicting after the allocation would already fit. Cached prefixes are thrown away for no reason, and frees that are queued but not yet applied are not counted before deciding.
- Check: tests in PR. `test_unified_joint_allocation_eviction.py` (545 lines) and `test_unified_tri_joint_reclaim.py` (1158 lines), both in the CPU suite. They use a fixtures module, `python/sglang/test/unified_allocator_fixtures.py`, that the PR itself changes.
- Needs GPU: no. Needs weights: no.
- Difficulty: hard. The rules to keep span three sub-allocators and the prefix tree, with a stop condition that is evaluated during eviction.
- AI declared: no.
- Human review on record: comments from a collaborator (ch-wan); no approval.
- Risk: the fixtures module must ship with the hidden tests. The tests may be tied to new method names (`evict_for_alloc`, `get_extend_allocation_demand`), so the instruction might have to name them.

### 2. #36713 — fix(unified-memory): evict Full KV for Mamba byte shortfalls

- URL: https://github.com/sgl-project/sglang/pull/36713
- Merged: 2026-09-10. Author: SuperSong.
- Fix commit: `bede776c2af38d6fb84d6fa365bba8cc033af6fd`
- Base commit: `6c1d0b1b2987bfe3a620dc2f330ba4507d355488`
- Kind: debug. Size: multi-file, 5 files / 224 lines (`mem_cache/unified_radix_cache.py` 112, four allocator files).
- Problem: recurrent-state slots and attention KV share the same bytes. When slot numbers are free but bytes are short, eviction only tried to evict other states, so the allocation failed while evictable attention KV sat in the prefix tree. The fix evicts attention KV as a donor, and first applies queued frees without ending the caller's group of frees.
- Check: tests in PR. `test_unified_radix_allocation_eviction.py` (+434 lines, CPU suite) and `test_unified_tri_pool.py`. A third file, `test_multi_ended_allocator.py`, has cases that create tensors on `cuda`.
- Needs GPU: no for the main file; the third file needs one GPU or can be left out. Needs weights: no.
- Difficulty: hard. The root cause is that "a slot number is free" and "bytes are free" are two different capacities.
- AI declared: no.
- Human review on record: approved by a collaborator (YAMY1234); comments from ch-wan.
- Risk: none beyond overlap with #1 and #3 (see overlap notes).

### 3. #39982 — [Bugfix] Fix unified-memory compaction gates and pending page reuse

- URL: https://github.com/sgl-project/sglang/pull/39982
- Merged: 2026-10-04. Author: SuperSong, co-author Cheng Wan.
- Fix commit: `6cec8f98cef8849e0ed810a78f1244b71f222811`
- Base commit: `1d02a36bb7ecd8ea112fc132aeaee4e0d23dc274`
- Kind: debug. Size: single file, 1 file / 119 lines (`mem_cache/allocator/unified_sub_pool.py`).
- Problem: three linked faults in one allocator. (a) Free capacity was credited for holes in a neighbouring pool even when that neighbour was not allowed to move pages, so the credit could never be collected. (b) A cached capacity value was not refreshed when that permission changed. (c) Two batches of freed pages waiting on the same GPU event overwrote each other in a dictionary, so pages were lost.
- Check: tests in PR. Four CPU test files (about 870 lines): `test_unified_dynamic_gate_capacity.py`, `test_unified_float_move_gate.py`, `test_unified_pending_event_batches.py`, `test_unified_tri_pool.py`, plus the fixtures module.
- Needs GPU: no. Needs weights: no.
- Difficulty: hard. Three separate rules in one large allocator class.
- AI declared: no.
- Human review on record: comments from a collaborator (ch-wan); no approval.
- Risk: the fixtures module is created or changed by the PR and must ship with the tests.

### 4. #51682 — [Fix] mem_cache: Carry running requests' window growth across admission passes

- URL: https://github.com/sgl-project/sglang/pull/51682
- Merged: 2026-12-06. Author: Yonghao Zhuang.
- Fix commit: `3c273067904b46626aad4284ce52f59c2948812f`
- Base commit: `58859cd81a40909faa7fdf85aa1ac00dbbb32d3b`
- Kind: debug. Size: multi-file, 3 files / 98 lines (`mem_cache/prefill_budget.py` 48, `mem_cache/kv/alloc/demand.py` 38, `managers/schedule_policy.py` 12).
- Problem: when the scheduler decides which waiting requests to admit, it charges the tokens that running requests will still generate to the main pool only. The rows those running requests will still add to the sliding-window pool were not reserved, so new requests were admitted into space the running ones later needed.
- Check: tests in PR. `test_prefill_memory_budget.py` (+192 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: hard. Needs the model of how a request's memory demand is priced and how the sliding window retires old rows.
- AI declared: no.
- Human review on record: comments from two collaborators (ch-wan, ZYHowell); no approval.
- Risk: the tests probably call the new method `reserve_running_windows`, so the instruction would have to name that interface.

### 5. #38480 — [HiCache] Fix host lock ownership across radix splits

- URL: https://github.com/sgl-project/sglang/pull/38480
- Merged: 2026-10-04. Author: Lukas Humbel.
- Fix commit: `4611ea365e1a10125f1882ae67b46d6832b4408a`
- Base commit: `ff219e159e65f009641251fd50df6268554945b8`
- Kind: debug. Size: multi-file, 3 Python files / 64 lines (`mem_cache/unified_cache/components/full.py`, `base.py`, `swa.py`) plus 6 Rust files / 189 lines.
- Problem: a lock on KV held in host memory is taken on one node of the prefix tree. If that node is later split into two, the new upper node did not inherit the lock count, and releasing the lock only decremented the original node. Lock counts then leaked or went wrong. The fix gives each lock a boundary id that moves to the new node on a split and that release walks up to.
- Check: tests in PR. `test_unified_radix_cache_unittest.py` (+126 lines) and `test_component_uuid_counter.py`.
- Needs GPU: yes, one. The main test file skips itself without CUDA. Needs weights: no.
- Difficulty: hard.
- AI declared: no.
- Human review on record: approved by two collaborators (Jialin, alphabetc1).
- Risk: the same fix is made twice, in Python and in the Rust version of the tree, and the Rust version was the default by this date. The task must either pin the Python version or include a Rust toolchain in the image.

### 6. #43170 — [Perf] unified-memory: Free SWA segments without a host sync

- URL: https://github.com/sgl-project/sglang/pull/43170
- Merged: 2026-10-18. Author: caihuali95.
- Fix commit: `ba50ea3d77eb1762b41e00185a2cb127f88d7cc2`
- Base commit: `47eeddcd180e2b5228ea35dae7a0ff327c5d07ab`
- Kind: optimize. Size: multi-file, 2 files / 112 lines (`mem_cache/allocator/unified_hybrid_swa.py` 105, `mem_cache/allocator/swa.py` 7).
- Problem: freeing a request's KV rows used a true/false mask to pick pages. The size of that result depends on the data, which forces the program to wait for the GPU on every free. The change makes the frees work with fixed-size results so no wait is needed.
- Check: tests in PR. `test_unified_free_no_host_sync.py` contains a recorder that lists every operation that makes the host wait for the GPU, and asserts the list is empty. This is a count of operations, not a timing, so it is deterministic.
- Needs GPU: yes, one (the test creates tensors on `cuda`). Needs weights: no.
- Difficulty: hard.
- AI declared: no.
- Human review on record: comments from a collaborator (ch-wan); no approval.
- Risk: the tests also check two new error reports (freeing the wrong kind of segment), which the instruction must describe.

### 7. #48409 — [Feat] scheduler: add fixed-batch bounded LPM policy

- URL: https://github.com/sgl-project/sglang/pull/48409
- Merged: 2026-11-16. Author: Wenzhi Feng.
- Fix commit: `f76ac26543deb2149c2da9173b59b3adce16df0f`
- Base commit: `5a31013d6b305dd356500d3fbe9ba2434733d7b8`
- Kind: implement. Size: multi-file, 4 files / 302 lines (new `managers/lpm_opportunity.py` 101, `managers/schedule_policy.py` 167, `managers/scheduler.py` 26, `managers/scheduler_components/request_list.py` 8).
- Problem: the "longest prefix match" policy orders waiting requests by how much of their prompt is already cached, but on long queues it falls back to plain arrival order. This PR adds a version that looks at a bounded window of 64 requests, with a test that decides whether cached prefixes are at risk of being evicted before they are reused (when the requests in between need more memory than the cache holds).
- Check: tests in PR. `test_bounded_lpm.py`, `test_bounded_lpm_v2.py`, `test_lpm_opportunity.py`, `test_lpm_opportunity_equivalence.py` (about 760 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: hard, because of size and the number of behaviours that are specified.
- AI declared: no.
- Human review on record: approved by a collaborator (BBuf); comments from xiezhq-hermann.
- Risk: the instruction must state the constants (window 64, ratio 1.5, 4096-token prefix), which comes close to giving the design.

### 8. #46606 — [Fix] cache: Roll back host slots when allocation raises

- URL: https://github.com/sgl-project/sglang/pull/46606
- Merged: 2026-11-02. Author: wuyaole.
- Fix commit: `3d33971dea1762fe2cc6dc8ec8172eecf3d6a3a4`
- Base commit: `806d8634a30d4dab286d51da9530ff991b219584`
- Kind: debug. Size: multi-file, 2 files / 109 lines (`mem_cache/pool_host/group.py` 90, `mem_cache/hybrid_cache/hybrid_cache_controller.py` 19).
- Problem: copying KV to host memory allocates slots in several host pools one after another. If one allocation returned "no space", the earlier ones were undone. If instead an allocation or an eviction callback raised an error, the earlier slots were never given back. And if a free raised an error during the undo, the remaining frees were skipped.
- Check: tests in PR. `test_mem_pool_host.py` (+135 lines, four tests using mocks).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: approved by a collaborator (BBuf).
- Risk: the tests assert the exact order of frees and how the two errors are chained; the instruction must state both.

### 9. #35957 — Fix recurrent state loss on decode retraction

- URL: https://github.com/sgl-project/sglang/pull/35957
- Merged: 2026-08-25. Author: Ke Bao.
- Fix commit: `54ec2c4699ca29aacb1916e218cad2c78f8ee37b`
- Base commit: `30f9ed09d1c84f0fcbeabdb897fb2b027d90af0b`
- Kind: debug. Size: multi-file, 4 files / 62 lines (`managers/schedule_batch.py`, `mem_cache/common.py`, `mem_cache/kv_cache_builder.py`, `mem_cache/memory_pool.py`).
- Problem: when memory is short, the engine can pause a request that is generating, copy its KV to host memory, and resume it later ("retraction"). For models that also keep a recurrent state next to attention KV, that state was not copied, so the resumed request continued from wrong state.
- Check: tests in PR. `test_retraction_mamba_backup.py` (79 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: none (the author is a maintainer).
- Risk: the oldest candidate, so it probably needs its own dependency environment.

### 10. #46022 — [Fix] scheduler: Dedupe shared prefixes in shortest-first order under SPF

- URL: https://github.com/sgl-project/sglang/pull/46022
- Merged: 2026-11-16. Author: akhilg-nv.
- Fix commit: `0e8c25511701f7303e8d9a29c2d4d5a35a5ab7cc`
- Base commit: `0bf51f9d0b49c0f1e6e4e0e08ff770cc88f7a50b`
- Kind: debug. Size: single file, 1 file / 75 lines (`managers/schedule_policy.py`).
- Problem: when several waiting requests share a prompt prefix that is not cached yet, the scheduler runs only one and holds the others so the prefix is computed once. It kept the first to arrive. Under the "shortest prefill first" policy this could hold a short request behind a long one that the policy itself runs late. It also compared whole prompts instead of the first 32 tokens that decide a match.
- Check: tests in PR. `test_schedule_policy.py` (+12 lines, one ordering test).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: comments from a collaborator (nvpohanh); no approval.
- Risk: only one new test; we should add two or three more cases.

### 11. #34012 — Add Agentic-Aware Tail-Optimized LRU eviction to the unified radix cache

- URL: https://github.com/sgl-project/sglang/pull/34012
- Merged: 2026-09-17. Author: yl3469.
- Fix commit: `1a90ae6727014089e4e90ab81773429e3df08032`
- Base commit: `575759d90af942eeff89f1c8c33a1fcdb2da4181`
- Kind: implement. Size: multi-file, 7 files / 128 lines (`mem_cache/evict_policy.py` 35, `mem_cache/unified_cache/unified_tree_core.py` 41, argument and registry files).
- Problem: add a new rule for choosing what to evict from the prefix cache. For each conversation it works out how much of the cached prefix must stay so that the next turn still starts fast enough; anything beyond that is evicted first, and after that the cache falls back to least-recently-used order. Each tree node must carry two lengths that stay correct when nodes are split.
- Check: tests in PR. `test_tlru_eviction_policy.py` (208 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium to hard.
- AI declared: no.
- Human review on record: approved by two collaborators (ispobock, alphabetc1).
- Risk: the tests may read private node fields whose names start with `_tlru_`.

### 12. #46500 — [Feat] LoRA: revamp LoRADrainer for better performance

- URL: https://github.com/sgl-project/sglang/pull/46500
- Merged: 2026-10-29. Author: Glen Liu.
- Fix commit: `259f0131c926c31a82afa165e2079e37e8f1f998`
- Base commit: `3a3a8611a45f5a81fd07ffa6b0ed3ba33e7a4db9`
- Kind: implement (a rewrite of one component). Size: multi-file, 3 files / 261 lines (`lora/lora_drainer.py` 247, `managers/scheduler.py` 12, one argument file).
- Problem: a batch can hold only a fixed number of different LoRA adapters. When all places are taken, requests for other adapters wait without limit. The component that fixes this is rewritten: each adapter that has waited too long is paired with the running adapter that will leave the batch soonest, pinned adapters are never drained, and a drain ends as soon as it is no longer needed.
- Check: tests in PR. `test/registered/unit/lora/test_lora_drainer.py` (172 lines, CPU suite). A second test under `test/registered/lora/` starts a server with a model on a GPU; leave it out.
- Needs GPU: no. Needs weights: no.
- Difficulty: medium to hard.
- AI declared: no.
- Human review on record: approved by a collaborator (jybsuper).
- Risk: none specific.

### 13. #47578 — [Perf] kv-shard: Batch PageInterleave allocator pops and frees per batch

- URL: https://github.com/sgl-project/sglang/pull/47578
- Merged: 2026-11-25. Author: garry569.
- Fix commit: `970b3650939e35d019cef4bf482de3fb39e22410`
- Base commit: `2070487eccdda795a6a4a00ecb0b9b560612cfee`
- Kind: optimize. Size: single file, 1 file / 227 lines (`mem_cache/allocator/page_interleave.py`).
- Problem: this allocator hands out KV pages from several owner classes in rotation. It ran several tensor operations per request and per class on every allocation and free. The change takes each class's pages once for the whole batch, using a plan computed on the host, and releases grouped frees together.
- Check: the PR adds two tests to `test_page_interleave_shard.py` (batched result equals request-by-request result; grouped frees release each page once). They mostly test correctness and may already pass on the base. The speed check must be written by us: either count tensor operations with a profiler or a patch, or compare timing on CPU at a large batch with a wide margin.
- Needs GPU: no. Needs weights: no.
- Difficulty: medium to hard.
- AI declared: no.
- Human review on record: approved by a collaborator (Fridge003).
- Risk: the timing ratio has not been measured.

### 14. #44401 — [Fix] scheduler: Count a request's held req_to_token row once at admission

- URL: https://github.com/sgl-project/sglang/pull/44401
- Merged: 2026-10-14. Author: Liangsheng Yin.
- Fix commit: `f9bdb74a5ae9e0ae6cf37237d54af0086c2d55c9`
- Base commit: `93842f52fee72a47bd430e8f6480bb274a101ddd`
- Kind: debug. Size: multi-file, 2 files / 25 lines (`managers/scheduler.py` 20, `dllm/mixin/scheduler.py` 5).
- Problem: every running request owns one row in a table that maps the request to its KV slots. A request that already owns its row (one continuing a prompt processed in pieces, or one borrowing a session's row) was counted as needing a new row, so the scheduler declared the batch full one request too early.
- Check: tests in PR. `test_scheduler_held_row_admission.py` (136 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: none (the author is a maintainer).
- Alternative from the same day and author: #44351, fix `3b5ae4ea86f6f791e018919b27f1008e470e85e1`, base `2528cd2b910a8cf64a179d2c8dc36d5a23152d4b`, 1 file / 15 lines. Finished requests stayed in the running batch when a prefill batch was merged before its result was processed. CPU test of 104 lines. Easy to medium. Review records not fetched.

### 15. #51229 — [Feat] scheduler: Allow lpm with priority scheduling

- URL: https://github.com/sgl-project/sglang/pull/51229
- Merged: 2026-12-07. Author: Phạm Phú Lợi.
- Fix commit: `d071667f69c097dcec4b86e86ca00158841a6c4c`
- Base commit: `62d836e131d9ddea920c1e07ac5dd8d872f02834`
- Kind: implement. Size: multi-file, 3 files / 55 lines (`managers/schedule_policy.py` 50, two argument files).
- Problem: request priorities could not be combined with the "longest prefix match" policy. The PR adds an ordering that sorts by priority first and by cached prefix length within one priority. Only the first 128 requests are matched against the cache; the rest keep priority and arrival order.
- Check: tests in PR. `test_schedule_policy.py` (+103 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: approved by a collaborator (nvpohanh).
- Risk: none specific.

### 16. #44823 — [Fix] scheduler: Park a chunked prefill continuation when its chunk or KV budget is spent

- URL: https://github.com/sgl-project/sglang/pull/44823
- Merged: 2026-11-12. Author: Erik Wijmans.
- Fix commit: `00752f2600b11b78e22aa3153507e0f772c2f27a`
- Base commit: `4f8b6867534c8a6632845353997555fca857dd63`
- Kind: debug. Size: multi-file, 4 files / 34 lines (`managers/scheduler.py`, `managers/schedule_policy.py`, `mem_cache/prefill_budget.py`, `disaggregation/prefill.py`).
- Problem: a long prompt is processed in pieces over several steps. When the budget for the step was already used up, the next piece was still admitted at full size, which took more KV than was available. The piece should wait, and the scheduler must not treat the batch as full because of it.
- Check: tests in PR. `test_prefill_adder.py` (+66 lines), `test_scheduler_held_row_admission.py` (+36 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium. Few lines, but four places that depend on each other.
- AI declared: yes (`Co-authored-by: Claude Opus 5.5`).
- Human review on record: approved by a collaborator (xiezhq-hermann).
- Risk: one of the four changes is in the code path for separate prefill and decode servers, which belongs to another layer.

### 17. #50955 — [Fix] scheduler: Hold a capped chunk's unfinished rest in the prefill budget

- URL: https://github.com/sgl-project/sglang/pull/50955
- Merged: 2026-11-20. Author: YAMY.
- Fix commit: `c7e8a6ea182f3e932d34f557303ffd283d2f7e34`
- Base commit: `5fa316b98f097eb2c15a3fa901b87f0802b48068`
- Kind: debug. Size: multi-file, 2 files / 35 lines (`mem_cache/prefill_budget.py` 30, `managers/schedule_policy.py` 5).
- Problem: when a size limit cuts a request's prompt into a first piece, the part not yet processed and the tokens it will generate were not charged to the admission budget. Later requests in the same pass were then admitted into that space.
- Check: tests in PR. `test_prefill_adder.py` (+34 lines), `test_prefill_memory_budget.py` (+34 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: yes (`Co-authored-by: Claude Opus 5.5`).
- Human review on record: comments from two collaborators (nvpohanh, hnyls2002); no approval.
- Risk: close in time and area to #4 and #16.

### 18. #41593 — [Scheduler] Refresh waiting requests' cached prefixes under FCFS-like policies with LRU eviction

- URL: https://github.com/sgl-project/sglang/pull/41593
- Merged: 2026-10-08. Author: Pei Li.
- Fix commit: `20d1f3f56a4661b49eeec508580012370ca34176`
- Base commit: `2b94cb4eb5fbab75ace8eec410ea9bd45244912f`
- Kind: implement. Size: multi-file, 6 files / 103 lines (`mem_cache/common.py` 44, `managers/schedule_policy.py` 38, three prefix-cache files, one environment file).
- Problem: under arrival-order policies the scheduler never looks up waiting requests in the cache, so their cached prefixes look old and can be evicted just before they are needed. The PR adds a cheap walk that marks those prefixes as recently used, without allocating or loading anything, at most once every 0.5 seconds and for at most 128 requests.
- Check: tests in PR. `test_fcfs_waiting_prefix_refresh.py` (103 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: yes (`Co-authored-by: Claude Opus 5.5`).
- Human review on record: comments from a collaborator (nvpohanh); no approval.
- Risk: the 0.5-second limit reads the clock, so tests must replace the clock to stay deterministic.

### 19. #35204 — [Scheduler] Align `RadixCache` no-insert cleanup with `kv_len_to_handle`

- URL: https://github.com/sgl-project/sglang/pull/35204
- Merged: 2026-09-17. Author: Nan Jiang.
- Fix commit: `20518d8518375f49be0d14ead7ea474dbc2721d0`
- Base commit: `7bc915244742263e831db4e1f725e54edbb3ed5d`
- Kind: debug. Size: single file, 1 file / 74 lines (`mem_cache/radix_cache.py`; much of it is re-indentation, the real change is about 15 lines).
- Problem: when a finished request is not added to the prefix cache, its KV slots must be freed. The range to free was computed from the cache key length rounded to pages, not from the length the request really owns, so slots were freed wrongly or never freed.
- Check: tests in PR. `test_decode_radix_lock_ref.py` (+17 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: approved by a collaborator (guapisolo).
- Risk: the new test is small; we may want to add cases.

### 20. #51644 — [Perf] scheduler: Vectorize the bounded-LPM gate prefix comparison

- URL: https://github.com/sgl-project/sglang/pull/51644
- Merged: 2026-12-08. Author: lkhun9311.
- Fix commit: `9f00f1371846ea687d8e88c9380a9dcd7e9e3fe3`
- Base commit: `12a4308443b7c58fd3eada1fa3dc904b6000091d`
- Kind: optimize. Size: single file, 1 file / 99 lines (`managers/lpm_opportunity.py`).
- Problem: the test added by #7 compares token sequences one element at a time in Python, which is slow when the window holds many long prompts. The change compares in blocks with NumPy, checks the first few tokens separately to stop early, keeps results identical, and falls back to the old path for inputs that are not 64-bit integer buffers.
- Check: the PR adds `test_lpm_opportunity_equivalence.py` cases (+256 lines) that check results are the same. The speed check must be written by us: a timing ratio on CPU for 64 prompts of about 30,000 tokens with a long shared prefix.
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: no.
- Human review on record: approved by a collaborator (xiezhq-hermann) and by the account `sglang-bot`.
- Risk: the expected speedup has not been measured. Some tests assert that "the NumPy path is taken", which ties them to the reference solution.

### 21. #37324 — [Perf] Walk the radix tree by offset instead of re-slicing token storage

- URL: https://github.com/sgl-project/sglang/pull/37324
- Merged: 2026-09-02. Author: Khoa Pham.
- Fix commit: `cf3173aeb92af1885628cd02085e3809e2cfcadf`
- Base commit: `57c26a84e0b23f2694083adb5d1ffa536dbca84b`
- Kind: optimize. Size: multi-file, 2 files / 50 lines (`mem_cache/radix_cache.py` 37, `mem_cache/unified_cache/unified_tree_core.py` 13).
- Problem: matching a prompt against the prefix tree cut off the matched part of the key at every level (`key = key[prefix_len:]`), which copies the remaining tokens each time. On a deep tree the cost grows with the square of the prompt length. The change keeps an offset into the key instead.
- Check: must be written by us; the PR has no test. Build a deep chain of nodes and a long key, then compare timing with a wide margin or count copies on a wrapped key. Runs on CPU.
- Needs GPU: no. Needs weights: no.
- Difficulty: medium.
- AI declared: yes (`Co-authored-by: Claude Opus 5 (1M context)`).
- Human review on record: approved by a collaborator (ispobock).
- Risk: the title says the change is ported from #36507, which was not looked at. The timing margin has not been measured.

### 22. #50122 — [Feat] mem_cache: Add an opt-in state-only, cost-based eviction order for Mamba states (`--radix-eviction-policy state_cost`)

- URL: https://github.com/sgl-project/sglang/pull/50122
- Merged: 2026-11-15. Author: Chen Cheng.
- Fix commit: `883476951c2b252f5f6c2e56c16a9b339e1b150a`
- Base commit: `6cbee669c1720b4ac2d6d6516596a80e0f430624`
- Kind: implement. Size: multi-file, 9 Python files / 245 lines (`mem_cache/unified_cache/components/mamba.py` 159, `mem_cache/evict_policy.py` 37, others) plus 5 Rust files / 339 lines.
- Problem: add a rule for choosing which saved recurrent states to evict. Each saved state gets a score: a running counter value at its last use, plus the time it would cost to recompute it from the nearest earlier saved state. The lowest score is evicted first, using a heap. Attention KV keeps least-recently-used order.
- Check: tests in PR. `test_mamba_state_cost_eviction.py` (175 lines).
- Needs GPU: yes, one (the test skips itself without CUDA). Needs weights: no.
- Difficulty: hard.
- AI declared: no.
- Human review on record: approved by a collaborator (BBuf).
- Risk: the feature is implemented twice, in Python and Rust, as in #5. A related policy (#49430) was merged and reverted three days earlier, so this area was changing fast.

### 23. #45951 — [Perf] LoRA: improve throughput and GPU memory usage for multi-LoRA serving under PP

- URL: https://github.com/sgl-project/sglang/pull/45951
- Merged: 2026-10-29. Author: Glen Liu.
- Fix commit: `901ec9fbf6e0524908d2714158f82d60b3fdecfe`
- Base commit: `2a6c2045705bd2ac46136cece18f0d32c9c13650`
- Kind: optimize. Size: multi-file, 7 files / 168 lines (`lora/mem_pool.py` 107, `managers/scheduler.py` 23, `lora/lora_manager.py` 14, others).
- Problem: when the model's layers are split into stages that run one after another, each stage allocated adapter buffers for all layers, not only its own. Also, when an adapter had to be removed from GPU memory, adapters still in use by batches in other stages could be chosen. The change allocates only the layers a stage owns and removes an idle adapter before a live one.
- Check: tests in PR. `test_lora_pp.py` (+303 lines) asserts which buffers are allocated and which adapter is removed. These are counts, so they are deterministic.
- Needs GPU: no. Needs weights: no.
- Difficulty: medium to hard.
- AI declared: no.
- Human review on record: approved by a collaborator (jybsuper).
- Risk: it was not checked whether the stages are separate processes; if they are, part of the change belongs to another layer.

### 24. #43298 — [Scheduler] Requeue preempted requests when admission admits nothing

- URL: https://github.com/sgl-project/sglang/pull/43298
- Merged: 2026-10-10. Author: Liangsheng Yin.
- Fix commit: `448759b2358eb38e2a244fbe7d5a293a69dd314c`
- Base commit: `047405f5346834b0b5edba91aabcf8a2a2230c7b`
- Kind: debug. Size: single file, 1 file / 4 lines (`managers/scheduler.py`).
- Problem: a high-priority request can push running low-priority requests out of the batch. If a scheduling pass pushed requests out but then admitted nothing, the code returned early and the pushed-out requests were never put back in the waiting queue, so they hang for ever.
- Check: must be written by us. The PR's own test (`test/registered/scheduler/test_priority_scheduling.py`) starts a server with a model on a GPU. Our check would drive the early-return path with a fake scheduler step.
- Needs GPU: the PR test yes; our check no. Needs weights: the PR test yes; our check no.
- Difficulty: medium to find, trivial to fix.
- AI declared: no.
- Human review on record: none (the author is a maintainer).
- Risk: a 4-line fix. Kept because the bug is real and no other candidate covers pushing requests out by priority.

### 25. #48117 — [Fix] spec: Prune the draft branch instead of crashing when the grammar rejects a token

- URL: https://github.com/sgl-project/sglang/pull/48117
- Merged: 2026-11-11. Author: Shangming Cai.
- Fix commit: `3fa710998d175a7ffa11d118f5b58395134755d7`
- Base commit: `214532133bcf8a632cb63ed6b98bc35e871bdfc0`
- Kind: debug. Size: single file, 1 file / 43 lines (`speculative/spec_utils.py`).
- Problem: with speculative decoding, a small draft model proposes a tree of candidate tokens. When output must follow a grammar, the code walks this tree and asks the grammar to accept each token. If the grammar refused a token, the walk crashed. It should drop that branch and clear the token's bit in the parent's allowed-token mask.
- Check: tests in PR. `test_spec_utils_traverse_tree.py` (+52 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: easy to medium.
- AI declared: no.
- Human review on record: comments only (the author and a contributor); no approval.
- Risk: small.

### 26. #48592 — [Feat] speculative: Insert bounded prompt tail on extend in NGRAMWorker

- URL: https://github.com/sgl-project/sglang/pull/48592
- Merged: 2026-11-21. Author: janssen-llm.
- Fix commit: `4d3d7c8b9d380e3eb1434b1738c96bb71b01a862`
- Base commit: `24b4950314f85adc4efa15f484134a9f277b8495`
- Kind: implement. Size: single file, 1 file / 29 lines (`speculative/ngram_worker.py`).
- Problem: one form of speculative decoding guesses the next tokens by looking up recent token sequences in a table. The table was not filled from the prompt after the prompt was processed. The PR inserts the last 1024 tokens of each request's context once its prompt is done, and skips a request whose prompt is still being processed in pieces.
- Check: tests in PR. `test_ngram_worker_prompt.py` (60 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: easy.
- AI declared: no.
- Human review on record: approved by a collaborator (BBuf).
- Risk: probably too easy.

### 27. #41872 — [Fix] scheduler: stop latching batch_is_full when nothing can run

- URL: https://github.com/sgl-project/sglang/pull/41872
- Merged: 2026-10-12. Author: Yufeng He, co-author Liangsheng Yin.
- Fix commit: `a297cd3da1322593e0f02e0cadf3bb94ae4740c9`
- Base commit: `bf703013f2a4d4d4fca619d0d022ba3b323d8d7f`
- Kind: debug. Size: single file, 1 file / 19 lines (`managers/scheduler.py`).
- Problem: the scheduler keeps a flag "the batch is full". When memory ran out while the batch was empty, the flag was set, and the only code that clears it never runs for an empty batch. Admission then stayed closed for ever.
- Check: tests in PR. `test_scheduler_batch_is_full_latch.py` (51 lines).
- Needs GPU: no. Needs weights: no.
- Difficulty: easy.
- AI declared: no.
- Human review on record: not checked.
- Risk: probably too easy.

## Overlap between candidates

- **Shared-memory allocators** (`mem_cache/allocator/unified_hybrid_swa.py`, `unified_sub_pool.py`, `mem_cache/unified_radix_cache.py`): #1, #2, #3, #6. Their base commits are independent, but the instructions would use the same vocabulary and the same test fixtures module. Picking all four would weight the benchmark heavily towards one subsystem. #1 and #2 both change how eviction is driven for an allocation, and #2's helper is reused by #1.
- **Admission budget** (`mem_cache/prefill_budget.py`, the admission part of `managers/schedule_policy.py`): #4, #16, #17. All three are about how much memory is reserved when deciding which requests to admit. Do not pick all three. #16 and #17 also share the test file `test_prefill_adder.py`.
- **Batch-full bookkeeping in `managers/scheduler.py`**: #14, its alternative #44351, #27, and #16 (one hunk). #27's fix is quoted in a comment that #14 later edits, so #27 comes first in history.
- **Ordering of the waiting queue** (`managers/schedule_policy.py`): #7, #10, #15, #18, #20. #20 optimises code that #7 introduces, so #7's instruction and tests reveal part of #20's starting point; #15 switches #7's feature off when priorities are used. #18 adds the walk that #15 reuses.
- **Eviction policies of the prefix cache** (`mem_cache/evict_policy.py`): #11 and #22. #22 is built after #11 and its base already contains #11's class.
- **Prefix tree, Python and Rust versions**: #5 and #22 both change the tree in two languages. #21 changes the key-matching code of the same tree.
- **LoRA adapter management** (`lora/`, same author, same day): #12 and #23. Both also touch a few lines of `managers/scheduler.py`.
- **Speculative decoding**: #25 and #26 are in different files and do not overlap.
- **Retraction and preemption**: #9 (state backup on retraction) and #24 (requests pushed out by priority) are independent.

## Looked at and rejected

- #32710 (Rust version of the prefix tree, the only real port): 72 files, about 40,000 lines.
- #48852 (delay reuse of freed pages in the shared-memory allocator): 24 files, about 1,260 non-test lines across scheduler, allocator and attention code. Too large to describe without giving the design.
- #46930 (wait once per eviction walk when writing back to host memory): 18 files in Python and Rust with about 1,500 lines of tests; same problem. #47126 (reuse the eviction heap) has no tests and needs Rust.
- #53218 (threshold of free slots versus the admission limit): a formula input and a re-initialisation when a setting changes; close to configuration only.
- #42077 (avoid scanning the whole file store for missing cache files): one expression replaced; trivial.
- #32016 (evict only the missing amount of KV): 9 lines, no test.
- #40309 (missing sliding-window eviction when a decode server reserves memory): entirely in the code for separate prefill and decode servers, which is another layer; no test.
- #49430 (another cost-based eviction policy): reverted by #50118 three days later.
- #44970 (reduce allocation and retirement overhead in the shared-memory allocator): a mix of small speedups (dropping a copy, a compiler flag, skipping checks) with no single behaviour to measure.
- #51502 (look up the external KV store once per request when ordering the waiting queue): 44 lines, and tied to an external store. Borderline: the check is a clean call count, so it could be added as an easy optimize task if more are needed. Fix `a75edb3f140162849602fef387507b17949d0264`, base `4b4d14336d27373cf53d85a9abf39d0b99b55481`.
- Every commit whose author is the account `metamergebot` (for example #45238, #45222, #48450, #49906): the commit author is a bot account, so the person who wrote the change cannot be established from the git history.
