# Validation record: sglang-abort-before-generate-replay

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three). Observed
on 2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/47693, "[Fix]
  multi-tokenizer: Replay an abort that reaches the router before its
  generate", merged 2026-12-06.
- `fix_commit` 855a77cb3e41181f4a2c348c25ebe9a86e2d4bc2 (squash commit),
  `base_commit` = its only parent 1348f0c239ea7c03af9e96e4184f3dbbfbf044d5.
- The change touches 7 files. The reference patch is the 4 files under
  `python/` (+81 / -1): a new 39-line module `managers/pending_abort_table.py`,
  `managers/multi_tokenizer_mixin.py`, `managers/tokenizer_manager.py`, and
  one new field on `AbortReq` in `managers/io_struct.py`. The 3 test files
  (+140) are left out.
- AI assistance: not declared. The squash commit has one author, no
  co-author trailer, and a pattern search of its message for model or agent
  names (claude, copilot, cursor, codex, gpt, gemini, devin, agent, bot,
  "generated with") found nothing. The pull request description was not read.
- Review: none on record. The author is an outside contributor; the change
  was merged by a maintainer (hnyls2002). This comes from the candidates file
  and was not fetched again.

## Environment actually used

- Linux x86-64. No GPU was used: the check loads no model and creates no
  tensors on a device.
- Python 3.12, `uv pip install "torch==2.14.1" "sglang==1.0.0" numpy pytest`.
  1.0.0 is the nearest earlier PyPI release (2026-12-01, five days before the
  base commit; the base commit pins the same torch version). It is installed
  only for its dependencies; the code under test is the checkout, put first
  on `PYTHONPATH`. This is the same package list as the existing task
  `sglang-logit-bias-stage-speedup`.
- Image built with `harness/build_image.sh`: 10.27 GB (`.sqsh`).

## Commands run and results

In the image, with `harness/score.sh` (run ids `val-base-<task id>` and
`val-ref-<task id>`; the logs of the base run and of the last reference run
are in `results/validation/`):

| Patch | Result | Reward |
|---|---|---|
| empty (starting code) | `12 failed, 9 passed` in 84 s, exit code 1 | 0 |
| `solution/reference.patch`, run 1 | `21 passed` in 37 s | 1 |
| `solution/reference.patch`, run 2 | `21 passed` in 35 s | 1 |
| `solution/reference.patch`, run 3 | `21 passed` in 35 s | 1 |

Outside the image, `environment/setup.sh` was run once into an empty
directory (exit 0, about 1 minute with a warm download cache), then
`tests/run_tests.sh`: `12 failed, 9 passed` before the reference patch,
`21 passed` after. In the first working copy the reference was also run three
more times in a row: `21 passed` each time, about 15 s.

The 12 tests that fail on the starting code fail on an assertion about
behaviour (the abort that should follow the request never arrives within 8
seconds, or the single-worker request waits for a scheduler answer instead of
finishing as aborted). None fails on an import or a missing name. The slower
base run is those waits.

## The hidden tests and how they differ from the tests in the source change

The source change added two test classes (3 tests' worth of assertions in 2
test methods) to an existing 2,000-line unit test file. They were not usable
as they are:

- they import the new module `pending_abort_table` and its class by name;
- they build the router with `__new__` and set `router.pending_aborts` by
  hand, and do the same on the tokenizer manager, so only a solution with
  exactly that attribute name and type can pass;
- they replace `async_sock_send` and `sock_send` inside the router module, so
  a solution that sends with the other helper is seen differently;
- they assert the name of the new message field (`from_non_owner`).

The hidden tests were written new, keeping the two scenarios of the source
change and adding others. They use only names that exist in the starting
code.

`tests/test_router_early_abort.py` (15 tests). Each builds a **real**
`MultiTokenizerRouter` through its constructor on `ipc://` endpoints in a
temporary directory. The test connects real ZeroMQ sockets in place of the
scheduler, the detokenizer and two tokenizer workers. Aborts are produced by
calling the real `abort_request` on `TokenizerManager` objects whose
`send_to_scheduler` is a socket connected to the router; requests are sent
with the manager's `_dispatch_to_scheduler`. The assertions are on the
sequence of messages (type and identifier) the scheduler socket receives.

- Fail on the starting code (9): abort before a generation request is sent
  again after it; same when abort and request come from the same worker; only
  the named request is aborted among others; the early abort is used once;
  two early aborts give one abort; embedding request; members of a generation
  batch; members of an embedding batch; 40 early aborts consumed in reverse
  order.
- Pass on the starting code and guard existing behaviour (6): plain traffic
  is forwarded in order with nothing added; an abort for a running request is
  forwarded at once; an abort by the worker that holds the request does not
  affect a later request reusing the identifier; abort-all is not remembered;
  a later request reusing an identifier is not aborted once an output for the
  aborted request has come back (single message, and output batch).

`tests/test_single_worker_early_abort.py` (6 tests). A `TokenizerManager`
built without `__init__` (as the repository's tests do) plus
`init_running_status()`, with the dispatch recorded.

- Fail on the starting code (3): an abort before the request is accepted
  finishes it as aborted without dispatch; used once; other requests are not
  touched.
- Pass on the starting code (3): a request with no abort is dispatched;
  abort-all and an abort with an empty identifier do not stop later requests.

"Must not arrive" assertions do not rely on a sleep alone: a marker request
is sent on the same worker socket afterwards, everything the scheduler gets
before the marker is compared exactly, and 0.4 s of silence is required after
it. "Must arrive" waits up to 8 s; with the reference the message comes
within milliseconds, so there is no tight timing.

## What the instruction fixes as interface

- The multi-worker behaviour is required **at the router** (the tests watch
  the router's output). A design that repaired the fault somewhere else, for
  example by broadcasting early aborts to all workers, would not pass. The
  instruction says so.
- New `TokenizerManager` state must be created in `init_running_status()`,
  and new router state in the router's constructor.
- The list of cases in which an abort must not be remembered (holding worker,
  abort-all, output came back). The instruction states them as required
  behaviour because they cannot be guessed; it also says that the router
  cannot tell an early abort from today's message, without saying how to mark
  it.

## Checks against other and weakened solutions

All run in the scratch checkout with the same test files.

| Variant | Result observed |
|---|---|
| No change | `12 failed, 9 passed` |
| Reference patch | `21 passed` |
| A second solution written for this check, sharing no names with the reference (plain dictionaries with wall-clock deadlines, a differently named message field with the opposite meaning, no new module) | `21 passed` |
| Reference, but the router remembers every single-identifier abort (no distinction of the holding worker) | `1 failed, 20 passed` |
| Reference, but outputs do not clear a remembered abort | `2 failed, 19 passed` |
| Reference, but a remembered abort is not removed when used | `2 failed, 19 passed` |
| Reference, router part only (single-worker part removed) | `3 failed, 18 passed` |
| Reference, single-worker part only (router never replays) | `9 failed, 12 passed` |
| Reference with the keep time set to 0 (feature effectively off) | `12 failed, 9 passed` |
| Second solution changed to send an abort after every request | `11 failed, 10 passed` |

## Not covered

- **Expiry.** The reference forgets an early abort after 30 seconds. No test
  checks that anything expires, or how long it is kept beyond the fraction of
  a second the tests need: this cannot be checked without replacing the clock
  a particular solution happens to use, or waiting that long. A solution that
  never forgets passes. The instruction asks for a bounded keep time.
- A known gap in the reference itself, not tested either way: an abort for a
  request that has already finished looks like an early abort (no worker
  holds the identifier any more), so a new request reusing that identifier
  within the keep time is aborted.
- The scheduler is a stand-in. That a real scheduler drops the first abort
  and honours the second was not run; it is the premise of the source change.
- A real server with several HTTP processes, and the HTTP endpoints, were not
  started.
- Tracing, data-parallel ranks above 1 and the disaggregated modes are at
  their defaults.
- The single-worker tests depend on about 40 attributes set by hand on a
  `TokenizerManager` built without `__init__` (copied from the repository's
  own test helpers at the base commit). A solution that makes
  `generate_request` or `abort_request` read further existing attributes
  would raise there.
- The constructor of the router starts a thread and binds sockets; each test
  stops the loop and removes its files, but the thread's zmq context is not
  terminated. No hang was seen in any run.
- Exact dependency pins of the base commit other than torch were not checked
  against the 1.0.0 release.
