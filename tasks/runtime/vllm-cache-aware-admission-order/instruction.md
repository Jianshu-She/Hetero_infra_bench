# Let waiting requests with a cached prompt start first when the cache is under pressure

## Where this happens

The repository is vLLM, checked out in `vllm/`. The scheduler
(`vllm/v1/core/sched/scheduler.py`, class `Scheduler`) decides in every engine
step (`schedule()`) which waiting requests start running. Starting a request
is called *admitting* it. With the default policy (`"fcfs"`, first come first
served) the waiting requests are admitted in arrival order.

The engine keeps computed attention state in fixed-size blocks, the KV cache.
With prefix caching switched on, the blocks of a finished request stay in the
cache, and a later request whose prompt starts with the same tokens reuses
them instead of computing them again. Blocks that no running request holds are
given to new requests when memory is needed, and their old content is then
lost.

## The problem

Operators report this pattern when the cache is nearly full:

- Two requests wait. The first to arrive has a prompt the cache has never seen
  ("cold"). The second has a prompt whose beginning is still in the cache
  ("warm").
- The cold request is admitted first, because it arrived first. It needs new
  blocks and takes the ones that hold the warm request's prefix.
- The warm request, admitted a moment later, finds its prefix gone and
  computes the whole prompt again.

Had the two been admitted the other way round, the warm request would have
reused its prefix and the cold request would have done exactly the same work
as before.

## What to build

Add an optional admission rule to the scheduler, off by default, controlled by
two new scheduler options.

### The options

| `SchedulerConfig` field | Command line | Type and range | Default |
|---|---|---|---|
| `cache_aware_admission_window` | `--cache-aware-admission-window` | integer, 0 or more | `0` (rule off) |
| `cache_aware_admission_threshold` | `--cache-aware-admission-threshold` | number from 0.0 to 1.0 | `0.5` |

- Values outside the range are rejected when the configuration object is
  created, the same way the existing fields reject bad values.
- Both are also fields of `EngineArgs` with the same names and defaults, and a
  value given on the command line reaches the `SchedulerConfig` that
  `EngineArgs.create_engine_config()` builds.

### The rule

Call the window size N (`cache_aware_admission_window`). In a step in which
the scheduler admits waiting requests, and before it admits any of them:

1. **Which requests are looked at.** Only the first N entries of the queue of
   waiting requests. Every entry counts towards N, whether or not it can take
   part (see 2). Entries after the first N are not looked at and keep their
   place.
2. **Which of them take part.** Only requests that are simply waiting to
   start: status `WAITING` and nothing computed yet. A request in any other
   state (for example one waiting for a grammar, for remote data, or for more
   streaming input) does not take part.
3. **How those are ordered.** The requests that take part are rearranged
   among the queue positions that they themselves occupy: the one with the
   most prompt tokens already in the local prefix cache comes first, then the
   next, and so on. "Tokens in the cache" means the number of tokens that the
   scheduler's normal prefix cache lookup would report for that request at
   this moment. Requests with the same number stay in arrival order.
4. **What does not move.** A request that does not take part stays at exactly
   the same position in the queue, and no request is moved across it in a way
   that changes its position. Example: the queue is `cold, blocked, warm,
   tail` with N = 4, where `blocked` is waiting for a grammar. The result is
   `warm, blocked, cold, tail`.
5. **When the rule applies.** Only when the KV cache usage (the fraction of
   blocks in use, `kv_cache_manager.usage`) is at least
   `cache_aware_admission_threshold`. Below the threshold the step admits in
   arrival order as before. A threshold of `0.0` therefore applies the rule in
   every step.
6. **Where the rule does not apply at all.** With the `"priority"` policy, and
   when prefix caching is off, the options are accepted but have no effect;
   admission is exactly as it is today.

After this rearrangement, admission proceeds as it does today, from the front
of the queue, with all existing limits (running slots, token budget, free
blocks, skipping of requests that are not ready).

### Looking must not change anything

Finding out how much of a waiting request is cached must leave no trace. A
request that is looked at but not admitted in that step must not hold any
blocks afterwards, must not have been counted in the prefix cache statistics,
and the cached blocks themselves must be as reusable as before. The lookup
must also not fail for cache types other than ordinary attention (for example
the state cache of Mamba layers).

### Existing behaviour

With `cache_aware_admission_window` left at 0, nothing changes.

## How this is checked

The hidden tests build a `Scheduler` directly (no model weights, no GPU, no
network), with `SchedulerConfig` fields set as above, add requests with
`add_request`, call `schedule()` and `update_from_output()`, and look at the
result: which requests were admitted in a step and in which order
(`scheduled_new_reqs`), how many tokens each has to compute
(`num_scheduled_tokens`), the number of free blocks, and the prefix cache
statistics. They also parse the two command line options through
`EngineArgs`. The tests do not call any new method by name, so you are free in
how you structure the code.

The repository's own scheduler tests are in `tests/v1/core/test_scheduler.py`,
with helpers in `tests/v1/core/utils.py`; they show how to drive a scheduler
on the CPU.
