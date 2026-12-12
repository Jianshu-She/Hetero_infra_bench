# A short request is held behind a long one that starts with the same tokens

## Repository

SGLang (Python source under `python/sglang`). The work is in the request
scheduler, the code that decides in which order waiting requests are started:
`python/sglang/srt/managers/schedule_policy.py`.

## Background

Three things the scheduler already does:

- **Prefix cache.** When a request has been processed, the model state for its
  prompt tokens is kept. A later request that begins with the same tokens
  reuses that state and only has to process the rest. Processing prompt tokens
  is called *prefill*; the tokens of a request that are not covered by the
  cache are its *uncached prefill work*.
- **Holding back requests that share a prefix.** Suppose several *waiting*
  requests begin with the same tokens and those tokens are not in the cache
  yet. If all of them started together, each would compute the shared part
  itself. So the scheduler lets one of them go ahead and moves the others to
  the back of the order for now; once the first has run, the others find the
  shared part in the cache. Two waiting requests count as "sharing a prefix"
  when they have the same `extra_key` and `cache_salt` and agree on at least
  their first `IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD` tokens
  (32 by default). Only requests that have at most
  `IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD` tokens (32 by default) in the cache
  take part; a request that already has a longer cached prefix is never held.
- **The "shortest prefill first" policy** (`schedule_policy =
  "shortest-prefill-first"`). It orders waiting requests by uncached prefill
  work, smallest first, so short requests are not stuck behind long ones.
  Requests that are being held come after all requests that are not held.

## The problem

Under the shortest-prefill-first policy the two mechanisms work against each
other. In a group of waiting requests that share a prefix, the request that is
allowed to go ahead is the one that happens to stand first in the waiting
queue (normally the first to arrive). If that one is long, every other request
of the group, however short, is held and ends up behind all requests that are
not held, including long unrelated ones.

Example (default thresholds, empty cache). The waiting queue holds, in this
order:

| Request | Prompt | Uncached prefill work |
|---|---|---|
| `long` | 32 tokens `S`, then 4000 other tokens | 4032 |
| `other` | 6000 tokens, nothing in common with the rest | 6000 |
| `short` | the same 32 tokens `S`, then 393 other tokens | 425 |

`SchedulePolicy.calc_priority` returns `long, other, short` today. The
shortest request is last, although the policy exists to run it first.

## Required behaviour

1. Under the shortest-prefill-first policy, in every group of waiting requests
   that share a prefix, the request that goes ahead must be the one with the
   **least uncached prefill work** in that group. All others of the group are
   held, as before. In the example the result must be `short, other, long`.
   - This must hold wherever the shortest request stands in the queue, for
     groups of more than two requests, and for several groups in the same
     queue (each group has its own request that goes ahead).
   - If two requests of a group have equal work, the one earlier in the
     waiting queue goes ahead (the hidden tests contain no such tie).
   - The rest of the ordering stays as it is: requests that are not held come
     first, ordered by the policy; held requests follow, ordered among
     themselves by the same rule.
2. What defines a group does not change: same `extra_key` and `cache_salt`,
   at least 32 equal leading tokens (the threshold constant), and only
   requests with at most 32 cached tokens take part. Requests that agree on
   fewer tokens, prompts shorter than the threshold, and requests that already
   have a longer cached prefix are never held.
3. **Other policies must behave exactly as they do now.** For example under
   `"lpm"` the request that goes ahead is still the first of its group in the
   waiting queue.
4. A second, smaller defect in the same place: to find the groups, the
   scheduler stores the *whole* prompt of each waiting request in a scratch
   prefix tree (`SchedulePolicy.waiting_queue_radix_tree`), although only the
   first 32 tokens (the threshold) can decide whether two requests share a
   prefix. With long prompts this is wasted work on every scheduling step.
   After your change, whatever is kept for this comparison must not grow with
   prompt length: after a call to `calc_priority`,
   `policy.waiting_queue_radix_tree.total_size()` must be at most
   `32 × (number of waiting requests)`. The grouping result must be the same
   as before.

## Constraints

- Do not change the public interface of `SchedulePolicy` (constructor
  arguments, `calc_priority`), the threshold constants, or their defaults.
- No new dependencies.
- The hidden tests run on CPU, with no model and no network. They build
  `SchedulePolicy(policy=..., tree_cache=RadixCache.create_simulated(),
  enable_hierarchical_cache=True, enable_priority_scheduling=False,
  schedule_low_priority_values_first=False)`, create `Req` objects with chosen
  token lists (some with an `extra_key`, some with a prefix inserted into the
  cache beforehand), call `calc_priority(queue)` (also several times in a
  row), and compare the order of request ids with the expected order. They use
  the default thresholds and the default aging factor (0).

## Running things

The Python environment is already set up; the repository's Python source is on
`PYTHONPATH`. The existing unit tests of this module are in
`test/registered/unit/managers/test_schedule_policy.py` and can be run with
`python -m pytest test/registered/unit/managers/test_schedule_policy.py`.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
