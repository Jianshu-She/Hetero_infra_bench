# Two requests scheduled in the same step: the second one starts from cache blocks that are still empty

## Where this happens

The repository is vLLM, checked out in `vllm/`. The code is the scheduler-side
bookkeeping of the KV cache in `vllm/v1/core/`: `KVCacheManager`
(`kv_cache_manager.py`), the coordinators (`kv_cache_coordinator.py`), the
per-layer-type managers (`single_type_kv_cache_manager.py`) and `BlockPool`
(`block_pool.py`).

Background, in plain words:

- The engine works in **steps**. In one step the scheduler first admits
  requests and gives them cache blocks, and only then the model's forward pass
  runs and writes data into those blocks. `KVCacheManager.new_step_starts()`
  is called at the start of every step.
- **Prefix cache**: when a request has been given blocks for a token prefix,
  those blocks are registered under a hash of the prefix so that a later
  request with the same prefix can reuse them (a "hit") instead of computing
  them again. The registration happens when the scheduler admits the request,
  that is *before* the forward pass has written anything into the blocks.
- **Hybrid models** have two kinds of layers: full-attention layers and
  recurrent-state ("Mamba") layers. For them a hit may end in the middle of a
  block (a "partial hit"). The request then cannot share the last block,
  because it will write its own, different tokens after the hit. It gets a
  private block instead, and the engine schedules a **copy** from the cached
  block to the private block. These copies are handed out by
  `KVCacheManager.take_kv_cache_block_copies()` and are executed on the device
  *before* the forward pass of the same step.
- A request that cannot be admitted in a step is **deferred**:
  `KVCacheManager.allocate_slots(...)` returns `None`, the request keeps
  nothing, and the scheduler tries it again in the next step (it then calls
  `get_computed_blocks` again).

## What goes wrong

Models with full-attention and Mamba layers, prefix caching on. Seen most
easily with context parallelism (`dcp_world_size > 1`), where one
full-attention block covers many more tokens than one Mamba block, but it
does not depend on it.

1. **Copy from an empty block.** Two new requests A and B with a long common
   prefix are scheduled in the same step, A first. A gets fresh blocks, which
   are registered in the prefix cache at once. B's lookup then hits A's fresh
   full-attention block, and the hit is cut back to an earlier position for
   which a recurrent state from an *earlier* step is cached. That position is
   in the middle of A's block, so the engine schedules a copy from A's block
   into B's private block. The copy runs before the forward pass, so it copies
   a block that A has not filled yet. B then runs on garbage for those tokens.
   Nothing fails; the output is simply wrong.

2. **Chained copies.** The same situation, but an older, already filled block
   for that earlier position is still in the prefix cache. A itself starts
   from it by a copy (old block -> A's block). B is given a copy A's block ->
   B's block in the same step. All copies of a step run together, so the
   second one must not read a block that another copy of the same step writes.
   B should have copied from the old block.

3. **Requests held back for no reason.** A prefix was computed in an earlier
   step, so its blocks are filled. In a later step one request computes the
   same prefix again into new blocks (it was scheduled without a cache
   lookup). Another request in that step whose hit is on the *old*, filled
   blocks is deferred to the next step, although nothing it reads is empty.

There is already a protection of this kind for the Mamba layers only (a
request is deferred when the recurrent state it would start from is produced
in the current step). It does not cover the full-attention blocks, and it is
the cause of point 3.

## What should happen

Call a block **not yet filled** in a step if its cached content is produced by
that step: by the forward pass of a request admitted in that step, or by a
copy scheduled in that step. From the next `new_step_starts()` on it is filled.

- No copy returned by `take_kv_cache_block_copies()` in a step may read from a
  block that is not yet filled in that step. In particular the source of one
  copy is never the target of another copy of the same step.
- Recurrent (Mamba) state: a request must not be admitted in a step with a hit
  whose Mamba state is in a block that is not yet filled in that step. This
  holds for hits that end on a block boundary as well as for partial hits.
  (Existing behaviour; keep it.)
- Full attention: sharing a *whole* block that another request fills in the
  same step stays allowed (no copy is involved, the data is written before it
  is read). Only a partial hit, which needs a copy, needs a filled source.
- When a request has a partial hit whose full-attention block is not yet
  filled:
  - if a filled block for the same prefix position is in the prefix cache, the
    request is admitted in this step with the same hit length, and its copy
    reads that filled block (point 2 above);
  - otherwise the request is deferred (`allocate_slots` returns `None`). In
    the next step the same lookup must lead to admission with the hit, and the
    copy then reads the block that has been filled meanwhile (point 1 above).
- A request whose hit is entirely on filled blocks is admitted in the same
  step. Other requests that register new blocks under the same hashes in that
  step, or the owner of a partly filled block continuing to generate, must not
  cause a deferral (point 3 above).
- Everything else about partial hits stays as it is: a partial hit on blocks
  filled in an earlier step is admitted at once and gets private copies of the
  partly filled full-attention and Mamba blocks.

## Constraints

- Fix the cause. Do not switch partial hits off, do not shorten every hit to a
  block boundary, and do not defer every request that has a partial hit.
- The check drives only these existing calls and never looks at how you keep
  track of unfilled blocks:
  `KVCacheManager(...)` built directly from a `KVCacheConfig` with one
  full-attention group and one Mamba group that has prefix caching on (with
  `dcp_world_size` 1, 2, 4 and 8, and with a hash block size smaller than the
  block size), `get_computed_blocks(request)`,
  `allocate_slots(request, num_new_tokens, num_new_computed_tokens, new_computed_blocks)`,
  `allocate_slots(request, num_new_tokens)` for a running request,
  `take_kv_cache_block_copies()`, `take_mamba_prefill_checkpoints()`,
  `new_step_starts()`, `free(request)`, `evict_blocks(block_ids)`,
  `get_blocks(request_id)`, and on the pool `get_cached_block(hash, group_ids)`
  and `free_blocks(blocks)`. Keep their signatures and meaning.
- A step boundary is exactly one call of `KVCacheManager.new_step_starts()`.
- No GPU and no model download are needed. The repository's tests in
  `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py` show how to
  build such a manager and drive it on a CPU
  (`python -m pytest tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`
  from the repository root, about one minute). They pass on the starting code
  and should still pass afterwards; you may update a test that reaches into an
  internal attribute you remove.


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
