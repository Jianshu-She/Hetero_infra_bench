# Rework the LoRA drainer so that waiting adapters get a batch slot

## Repository

SGLang (Python source under `python/sglang`). The work is mainly in
`python/sglang/srt/lora/lora_drainer.py` (class `LoRADrainer`), with a small
change where the scheduler calls it
(`python/sglang/srt/managers/scheduler.py`).

## Background

A LoRA adapter is a small set of extra weights applied on top of the base
model; every request names the adapter it wants (`req.lora_id`, or `None` for
the plain base model). One running batch can hold requests for at most
`max_loras_per_batch` different adapters. Each of them is said to occupy a
**slot**; the base model (`None`) occupies a slot like any adapter. When all
slots are taken, requests for any other adapter stay in the waiting queue, and
if the adapters in the batch keep receiving new requests the others can wait
without limit.

The server option `--lora-drain-wait-threshold` (seconds, 0 = off) turns on
the `LoRADrainer`. An adapter is **starving** when its oldest request in the
waiting queue has waited longer than the threshold. To make room, the drainer
**drains** an adapter that is in the batch: a drained adapter stops accepting
new requests that would keep it in the batch, so that it leaves when its
current requests finish and the starving adapter can take the slot.

The scheduler uses the drainer in two steps on every scheduling pass:

- `update_draining_state(waiting_queue, running_reqs)` once, to bring the
  drainer's state up to date, then
- `can_schedule(req)` for each waiting request; `False` means "this request
  must not join the batch now".

## What is wrong today

1. A drained adapter still accepts requests that need up to 20% more tokens
   than its running requests have left, so a steady stream of requests keeps
   pushing the end of the drain further away.
2. A drain, once started, lasts until the drained adapter has left the batch,
   even when the starving adapter got a slot some other way or no longer has
   anything waiting. The drained adapter is throttled for nothing.
3. An adapter that is already in the batch and has old requests in the queue
   is treated as starving and causes another adapter to be drained, although
   it does not need a slot.
4. When the starving "adapter" is the base model (`lora_id` is `None`), the
   drain has no effect: the adapter chosen for draining keeps accepting every
   request.
5. Requests that have already finished but are still in the running list are
   counted as if their adapter still held a slot.
6. The drainer knows nothing about **pinned** adapters. A pinned adapter keeps
   its slot permanently, whether or not it has running requests. Today an idle
   pinned adapter is not counted as holding a slot, and a running pinned
   adapter can be chosen for draining, which frees nothing.

## Required behaviour

Keep the class name, the constructor
`LoRADrainer(max_loras_per_batch, max_wait_time_secs=0.0)` and the two methods.
`update_draining_state` gets one new optional keyword argument:

```python
def update_draining_state(self, waiting_queue, running_reqs, *, pinned_loras=None) -> None
def can_schedule(self, req) -> bool
```

`pinned_loras` is a set of adapter ids that are pinned (or `None`, meaning
no adapter is pinned).

Definitions used below:

- *Tokens left* of a request: `req.sampling_params.max_new_tokens - len(req.output_ids)`.
- A request for which `req.finished()` is true is ignored wherever
  "running requests" are mentioned. The adapters **in the batch** are the
  adapters of the remaining running requests.
- *Waiting time* of a request: now minus `req.time_stats.wait_queue_entry_time`
  (same clock as `time.monotonic()`), as in the current code.

Rules for `update_draining_state`:

- **Ending drains.** A drain ends when any of these holds: the drained adapter
  is no longer in the batch; the starving adapter it was started for is now in
  the batch; the starving adapter has no request in the waiting queue. Drains
  that end are removed before new ones are started in the same call, so an
  adapter released this way can be picked again at once.
- **When drains may start.** Only when no slot is free: the adapters in the
  batch together with the pinned adapters number at least
  `max_loras_per_batch`.
- **Who gets a drain.** A starving adapter gets a drain only if it is not in
  the batch, is not pinned, and no drain is already running for it. One
  starving adapter has at most one drain.
- **Who is drained.** Only an adapter that is in the batch, is not pinned and
  is not already being drained. If there is none, nothing happens for that
  starving adapter.
- **Pairing.** Starving adapters are served longest wait first. Each one gets,
  among the adapters that may still be drained, the one that will leave the
  batch soonest. An adapter leaves the batch when its running request with the
  most tokens left finishes, so "soonest" means the smallest such value.
  (Ties may be broken any way.)
- The base model (`None`) is handled like any adapter, both as the starving
  side and as the drained side.

Rules for `can_schedule(req)`:

- If the request's adapter is not being drained: `True`.
- If it is being drained: when the drain started, the drained adapter's
  running request with the most tokens left became the drain's **limiting
  request**, and it stays the limiting request for the whole drain. A new
  request is accepted only if its `max_new_tokens` is not larger than the
  tokens the limiting request has left now. There is no tolerance: with 100
  tokens left, a request for 100 is accepted and one for 101 is not.
- If the limiting request has finished, or has been retracted
  (`req.is_retracted` is true), the drained adapter accepts nothing until the
  drain ends, even if other requests of that adapter are still running.

Scheduler side (`get_new_batch_prefill` in `scheduler.py`):

- Pass the ids of the pinned adapters to the drainer. The LoRA manager
  (`self.tp_worker.model_runner.lora_manager`) keeps them in `lora_refs`
  (`ref.pinned`) and counts them in `num_pinned_loras`.
- Requests that were already put into the batch being built in this pass
  (the adder's `can_run_list`, for example a resumed chunked request) occupy
  a slot too and must be given to the drainer as running requests.

## Constraints

- No new dependencies. Do not change the behaviour when the option is 0
  (no drainer is created).
- Update the help text of `lora_drain_wait_threshold`
  (`python/sglang/srt/arg_groups/fields/lora.py`) if it no longer describes
  what happens.
- Hidden tests import `LoRADrainer` from `sglang.srt.lora.lora_drainer` and
  drive only the constructor and the two methods above. They pass real `Req`
  objects (`sglang.srt.managers.schedule_batch.Req`) in plain lists and read
  no attribute of the drainer. `can_schedule` may be called with a request
  that is in neither list. They run on CPU in a few seconds, with no model
  and no server. The scheduler change is not exercised by them but is part of
  the task.
