# Admission gives away memory that running requests still need for their sliding windows

## Repository

SGLang (Python source under `python/sglang`). The code involved:

- `python/sglang/srt/managers/schedule_policy.py`: `PrefillAdder`, the object
  the scheduler builds once per **admission pass** (one round of deciding which
  waiting requests may start now).
- `python/sglang/srt/mem_cache/prefill_budget.py`: the memory budgets a
  `PrefillAdder` asks. `ChainPrefillBudget` is the one used when the pools
  share one block of memory.
- `python/sglang/srt/mem_cache/kv/alloc/demand.py`: the arithmetic for how much
  memory one request needs.
- `python/sglang/srt/managers/schedule_batch.py` (`ScheduleBatch.maybe_evict_swa`)
  and `python/sglang/srt/mem_cache/kv/advance.py`: how rows are actually freed
  while a request generates.

## Background, in plain words

- The server keeps, for every token of every request, one **row** of cached
  attention data (the "KV cache"). Rows are handed out in **pages** of
  `page_size` rows.
- Some model layers only look at the last N tokens (a **sliding window**).
  Their rows live in a separate **window pool**; a model can have several,
  each with its own name and its own N. Rows that have slid out of the window
  are freed ("retired") while the request generates. Retirement is not
  immediate: it happens in batches and lags a little behind. The rule is
  described by `window_retirement()` in `demand.py`; a `ChainPrefillBudget`
  stores it as `self.retirement`.
- The **main pool** (the layers that look at everything) and the window pools
  of a `ChainPrefillBudget` share memory, so room promised to one is not
  available to the other.
- When a request has finished reading its prompt, the **prefix tree** (the
  cache that lets later requests reuse a common prompt) takes ownership of the
  prompt's rows. The request itself can then no longer free those rows, in
  any pool (`req.kv.cache_protected_len`, `req.kv.window_dead_lo(...)`).
- At the start of each admission pass, `PrefillAdder.__init__` looks at the
  requests that are already **running** (generating output,
  `running_batch.reqs`) and sets aside the rows they are still expected to
  generate, so that newly admitted requests do not take them.
  A budget counts what a pass has set aside or promised so far in
  `total_offset` (main pool) and, for `ChainPrefillBudget`, in
  `window_offsets[<window pool name>]` (one count per window pool).

## The fault

The rows that running requests will still generate are set aside in the main
pool only. Nothing is set aside in the window pools. But a running request
keeps adding rows to every window pool as it generates: its window has to
fill up first, and after that it runs ahead of retirement by the lag and the
batch size.

So a pass can admit a new request into window-pool room that a running
request needs a few steps later. Example (page of 4 rows, window of 8 rows,
main pool and window pool of 72 rows each): request A (12 prompt tokens, up
to 32 output tokens) was admitted in the previous pass, has read its prompt
and produced its first token. An identical request B is admitted next to it
today. It must be refused at this pool size (the result of
`add_one_req` is `AddReqResult.NO_TOKEN`), and admitted once the pool is
large enough for both.

## Required behaviour

For a budget whose pools share memory and that has window pools
(`ChainPrefillBudget` with a non-empty `windows`):

1. Right after `PrefillAdder(...)` has been constructed with a running batch,
   `adder.memory_budget.window_offsets[name]` must, for every window pool
   `name`, include a reservation for every running request, in addition to
   what it holds today (the pass's mixed decode tokens). Admission in the same
   pass must respect it, as it already respects everything else counted in
   `window_offsets`.

2. The reservation for one running request in one window pool is the number
   of rows the request **may still add** to that pool while it generates the
   rest of its output. "The rest of its output" is the same number the pass
   already sets aside for that request in the main pool. Precisely:

   - The rows a request occupies in a window pool at some moment are the rows
     allocated to it (`req.kv.kv_allocated_len`, rounded up to whole pages)
     minus the rows that window has already retired for it.
   - "May still add" is the largest value this count will reach from now
     until the request finishes, minus its value now, when rows are retired
     by the scheduler's own rule (`ScheduleBatch.maybe_evict_swa`, with the
     current retirement settings).
   - The reservation must be **at least** that number (never too small) and
     **at most 4 pages more** than it. This must hold at every step of the
     request's life: just admitted, window still filling, window full and
     cycling through retirement batches, and close to its last token.

   Three facts that the count depends on, all visible in the existing code:

   - Rows the request already occupies in the window count in its favour: a
     request whose window is already full adds far fewer rows than one that
     has just started.
   - Prompt rows owned by the prefix tree are never retired by the request,
     so they are not rows of "its window" and give no such credit.
   - Before a request's first decode step (`req.decode_batch_idx == 0`)
     nothing has been retired for it, and the prefix tree may still be about
     to take over its prompt; none of its current rows may be credited then.

3. A running request's reservation is counted in every pass while it runs
   (each pass builds a new budget), and nothing is reserved for requests that
   are not in the running batch.

4. Budgets without window pools, and pools that do not share memory
   (`PrefillBudget`, `SWAPrefillBudget`), must behave exactly as before, and
   `PrefillAdder` must keep working with them when there is a running batch.

## Interface the hidden tests rely on

Only names that already exist:

- `PrefillAdder(page_size=..., tree_cache=..., token_to_kv_pool_allocator=...,
  running_batch=..., new_token_ratio=..., rem_input_tokens=...,
  rem_chunk_tokens=...[, num_mixed_decode_tokens=...])`, then
  `adder.memory_budget.window_offsets` (read immediately after construction),
  `adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)`
  and `adder.can_run_list`.
- `running_batch` is any object with a `reqs` list. The requests in it are
  real `Req` objects; their memory bookkeeping is in `req.kv` (`ReqKvInfo`),
  their progress in `req.output_ids` and `req.decode_batch_idx`.
- In the tests the tree cache and the allocator are small stand-ins that
  provide only what `PrefillAdder` and `ChainPrefillBudget` already call on
  them today. Work out the reservation from the request's own bookkeeping and
  from what the budget already knows (`windows`, `retirement`, `page_size`,
  `checkpoint_interval`); do not call further methods of the tree cache or the
  allocator for it.
- The tests set the retirement rule by replacing `window_retirement` where it
  is imported today (`sglang.srt.mem_cache.kv.alloc.demand`,
  `sglang.srt.mem_cache.prefill_budget`, `sglang.srt.managers.scheduler`) or
  through the environment setting `SGLANG_SWA_EVICTION_INTERVAL`. Take the
  rule from the budget's `retirement`, as the existing code does.

## Constraints

- Do not fix this by refusing admission whenever something is running, by
  reserving a fixed worst case per request, or by switching window pools or
  retirement off. The tests check both that too little is never reserved and
  that a request which fits is still admitted.
- No new dependencies. CPU is enough; no model or network is needed to work
  on this. The repository's own tests for this area are in
  `test/registered/unit/mem_cache/test_prefill_memory_budget.py` and
  `test/registered/unit/mem_cache/kv/test_request_demand.py`; they must keep
  passing.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
