# Host memory slots are lost when a multi-pool allocation fails with an error

## Repository

SGLang (Python source under `python/sglang`). The work is in the code that
copies cached model state from the accelerator to host (CPU) memory:

- `python/sglang/srt/mem_cache/pool_host/group.py` (`HostPoolGroup`)
- `python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py`
  (`HybridCacheController`)

## Background

SGLang can keep the cached state of earlier requests in host memory so that it
can be reused later. Host memory is divided into fixed *slots*. There is one
*host pool* per kind of state: the primary pool (`PoolName.KV`) and any number
of side pools (for example `PoolName.MAMBA`, `PoolName.SWA`). A
`HostPoolGroup` holds all of them. Each pool has `alloc(n)`, which returns the
slot numbers it handed out or `None` when it has no space, `free(indices)`,
which takes slots back, and `available_size()`.

Saving one piece of state needs slots in several pools at once, and it is
meant to be all-or-nothing:

- `HostPoolGroup.resolve_host_transfers(transfers, ...)` receives a list of
  `PoolTransfer` descriptors, one per side pool. For every descriptor that
  still has `host_indices = None` it allocates slots in that pool (pools are
  visited in the order of their names) and stores them in
  `transfer.host_indices`. If a pool has no space, the group may first call
  that pool's eviction callback (`PoolEntry.host_evict_fn`) to make room, and
  then tries once more. Its docstring promises: *on failure, every allocation
  made by this call is released and the corresponding transfer is restored to
  its unresolved state.*
- `HybridCacheController.allocate_host_transfers(...)` allocates the primary
  slots first and then calls `resolve_host_transfers` for the side pools.
  `HybridCacheController.write(...)` calls `allocate_host_transfers` and, on
  success, appends one operation to `write_queue`. Until that operation is
  queued, nothing else knows about the slots that were taken.

## The problem

The all-or-nothing promise is kept only when a pool politely reports "no
space" (`alloc` returns `None` even after eviction). It is broken in these
cases:

1. **An allocation or an eviction callback raises an error.** The error
   reaches the caller, but the slots that this call had already taken in other
   side pools stay taken, and their descriptors keep pointing at them. In the
   controller the primary slots stay taken too. Nothing owns these slots, so
   nothing will ever free them: host memory shrinks a little with every such
   failure.
2. **Giving a slot back fails while undoing.** When `free` raises for one pool
   during the undo, the pools that come after it are not freed at all, and the
   descriptors are left in a mixed state.

## Required behaviour

For `HostPoolGroup.resolve_host_transfers`:

- If the call does not succeed, for whatever reason (no space, an error raised
  by a pool's `alloc`, an error raised by an eviction callback), then every
  slot set that **this call** allocated is handed to its pool's `free` exactly
  once, and every descriptor that this call filled in has `host_indices` set
  back to `None`. Slots that a descriptor already carried when the call
  started belong to the caller and are never freed or cleared.
- If the failure was an error, the caller receives that same error object.
- If `free` raises for one pool during the undo, the undo still continues with
  all the other pools. The failing pool is not asked a second time, and its
  descriptor is set back to `None` like the others.
  - When the undo was started by an error, the caller still receives that
    original error, not the error from `free`.
  - When the undo was started by "no space", the caller receives the error
    from `free` (instead of the `None` result).
- The cases that work today keep working: success returns the list with all
  descriptors filled in and frees nothing; "no space" returns `None` with
  everything given back; the order in which pools are visited does not change.

For `HybridCacheController.allocate_host_transfers` and `write` (the path that
allocates the primary slots and then calls `resolve_host_transfers`):

- If resolving the side pools raises an error, the primary slots allocated for
  this call are given back as well, the caller receives that same error
  object, and `write` leaves `write_queue` unchanged.
- If giving the primary slots back raises too, the caller still receives the
  original error.
- Once `write` has queued its operation, the slots belong to that operation
  and must not be freed by this code.

## Constraints

- Do not change the signatures or the normal results of these functions.
- Do not turn errors into a silent "no space" result: an error raised by a
  pool or by an eviction callback must still reach the caller.
- No new dependencies.
- The hidden tests run on CPU in a few seconds with no model. They build a
  `HostPoolGroup` from `PoolEntry` objects whose host pools are small
  in-memory pools (subclasses of `LogicalHostPool` from
  `sglang.srt.mem_cache.memory_pool_host` that can be told to raise from
  `alloc` or `free`), call `resolve_host_transfers` with `PoolTransfer`
  objects, and then look at `available_size()`, at the calls each pool's
  `free` received, at `host_indices` of the descriptors and at the error that
  was raised. For the controller they create a `HybridCacheController` without
  running its constructor and set only `mem_pool_host` and `write_queue` on
  it, so the allocation path must not need any other controller attribute
  that it does not need today.
