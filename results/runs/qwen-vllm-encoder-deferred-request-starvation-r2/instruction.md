# A request with large images waits for ever while smaller image requests keep being served

## Where this happens

The repository is vLLM, checked out in `vllm/`. The code in question is the
scheduler, `vllm/v1/core/sched/scheduler.py` (class `Scheduler`, and
`AsyncScheduler` in `async_scheduler.py`, which is built on it). At every step
the engine calls `schedule()`, which decides which waiting requests run in
that step and how many prompt tokens of each are processed. When the step has
run, the engine calls `update_from_output()` with its result.

Some background on the parts involved:

- **Image requests and the encoder cache.** For a model that takes images, the
  prompt has placeholder positions for each image. Before those positions can
  be processed, the image has to go through the model's image encoder, and the
  encoder's output is kept in the *encoder cache* until the request no longer
  needs it. The scheduler tracks this cache. It has a fixed capacity, counted
  in tokens (by default the per-step token limit `max_num_batched_tokens`; the
  option `encoder_cache_size` sets another value). A request can only be
  scheduled over an image if there is room in the cache for that image.
- **Chunked prefill.** Normally a long prompt may be processed in pieces over
  several steps. With `enable_chunked_prefill=False` a prompt must be processed
  whole in one step. So if one of its images does not fit in the encoder cache
  right now, the whole request is left waiting and tried again at the next
  step.
- **Overlapping steps.** With asynchronous scheduling the engine schedules the
  next step before the previous one has finished, so two steps are in flight
  at a time (`vllm_config.max_concurrent_batches` is greater than 1). Encoder
  cache space used by a step is given back only when that step's result has
  been processed.

## What users report

Server started with chunked prefill off and asynchronous scheduling on, model
with image input, steady traffic of requests with one small image each.

A request arrives whose images together need most of the encoder cache (for
example four images of 250 tokens with a cache of 1024, or one image of 800).
At that moment the cache is partly taken by small requests still in flight, so
the big request has to wait. That is expected. But at the next step it still
does not fit, because the small requests that arrived *after* it were
scheduled in the meantime and took the space that had just become free. This
repeats at every step. The big request is never scheduled for as long as
small image requests keep arriving; the client sees a request that hangs,
while requests sent later are answered normally.

With steps that do not overlap, or with chunked prefill on, the problem does
not show.

## What should happen

With chunked prefill off and overlapping steps:

1. **No starvation.** A request that is waiting only because the encoder cache
   (or the per-step encoder limit) has no room for its images must get its
   turn even if later image requests keep arriving at every step. In the
   reported situation it must be scheduled within a few steps of its arrival
   (the check allows 8 steps; the current code never schedules it). When it is
   scheduled, it is scheduled whole: all prompt tokens and all its images in
   one step, as chunked prefill is off.
2. **Later requests are still served.** Requests that arrived after it are
   scheduled once it has had its turn; none is lost.
3. **Requests without images are not held up.** A text-only request that
   arrives behind a waiting image request is still scheduled in the next
   step, as today, if the step's token limit allows it.
4. **A request that can never fit must not block others.** If the images of
   one request need more encoder cache than the cache can ever hold at once
   (for example two images of 400 tokens with `encoder_cache_size=600`), that
   request cannot be scheduled with chunked prefill off. This is the case
   today and you do not have to change it. But such a request must not stop
   later image requests from being scheduled: each of them must still be
   scheduled within three steps of arriving.
5. **Limits stay in force.** One step never gets more prompt tokens than
   `max_num_batched_tokens`, and requests whose images do not fit the encoder
   cache together are not put into the same step. With chunked prefill off, a
   prompt is never cut in front of an image.
6. **The cases that work today keep working:** steps that do not overlap (the
   big request is scheduled in the first step after it arrives), and chunked
   prefill on (the big request starts in the first step after it arrives and
   completes).

## Constraints

- Fix the scheduling behaviour. Do not switch chunked prefill on, do not stop
  enforcing the encoder cache or encoder limits, and do not make every later
  request wait behind a waiting one.
- Keep the public interface of the scheduler: `add_request()`, `schedule()`
  and its `SchedulerOutput` (`num_scheduled_tokens`,
  `scheduled_encoder_inputs`), `update_from_output()`, `has_requests()`.
- The check drives a scheduler object directly through that interface, on a
  CPU, with no model weights. It builds `AsyncScheduler` for the overlapping
  case and `Scheduler` otherwise, the same way `create_scheduler` in the
  repository's `tests/v1/core/utils.py` does. Two details matter:
  - The check runs with the environment variables `VLLM_TARGET_DEVICE=cpu`
    and `CUDA_VISIBLE_DEVICES=""`. For the CPU the configuration code
    switches asynchronous scheduling off. To get overlapping steps, the check sets
    `scheduler_config.async_scheduling = True` again on the finished
    configuration, before it constructs the scheduler (so
    `vllm_config.max_concurrent_batches` is 2), and then calls `schedule()`
    for the next step before it reports the previous step with
    `update_from_output()`.
  - The check replaces the constructor of
    `vllm.multimodal.encoder_budget.MultiModalBudget` with one that needs no
    downloaded files and reports one image as at most 576 tokens. Do not
    change how the scheduler obtains its encoder limits from that class.
- No GPU is needed. The existing tests in `tests/v1/core/test_scheduler.py`
  (for example the ones with "encoder" in their name) show how to build image
  requests and drive the scheduler. On a machine without a GPU run them like
  this (they download a small model configuration the first time):
  `VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES="" python -m pytest tests/v1/core/test_scheduler.py -k encoder`


---
Environment: No GPU is visible in this container; VLLM_TARGET_DEVICE=cpu is already set in the environment so that vLLM runs on CPU (keep it set when you run tests). the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
