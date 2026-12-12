# Validation record: sglang-host-slot-alloc-rollback

Result: **validated = yes**. Inside the task image the unchanged starting code
scores 0 and the reference patch scores 1 (three runs out of three). Observed on
2026-12-12.

## Source

- Change: https://github.com/sgl-project/sglang/pull/46606, merged 2026-11-02.
- `fix_commit` 3d33971dea1762fe2cc6dc8ec8172eecf3d6a3a4 (squash commit),
  `base_commit` = its only parent 806d8634a30d4dab286d51da9530ff991b219584.
- The change touches three files: `python/sglang/srt/mem_cache/pool_host/group.py`
  and `python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py`
  (together +68 / -41, the reference patch) and one test file (+135, left out).
- Assistance check: the commit message, read with git, is a subject line and
  one `Signed-off-by` trailer naming the author. A pattern search for
  claude/copilot/cursor/codex/gpt/gemini/devin/agent/bot/"generated with" finds
  nothing. This rules out declared assistance only. The pull request page was
  not opened; "approved by a collaborator" is taken from the candidates file.

## Environment

- Image built by `harness/build_image.sh` from `environment/image.env`:
  Python 3.12, `sglang==0.5.23 blake3 pytest`, the checkout at the base commit
  first on `PYTHONPATH`. PyTorch in the image: 2.14.1+cu130 (the version the
  base commit pins). Image size 10.88 GB (`.sqsh`).
- 0.5.23 is the nearest earlier release (tagged 2026-10-28, five days before
  the base commit). `blake3` is added because the base commit imports it and
  that release does not depend on it.
- CPU only; no GPU, no model weights, no network needed by the check.
- **Answer leak check.** The installed release is older than the fix. In the
  image, a search of `/opt/venv/.../site-packages/sglang` and of the repository's
  `mem_cache` folder for two comment lines that only the fix has ("Drain the
  remaining allocations", "No operation or DMA owns") found nothing. A search
  for the variable name `cleanup_error` matched three unrelated files of the
  installed release (encoder runtime and two CUDA memory utilities), none in
  `mem_cache`. In the same release installed outside the image, the two files
  the fix changes were opened: `resolve_host_transfers` there has the old
  undo loop and no error handling. The image's repository has a single commit
  ("starting state"), so the fix is not in its history.

## Results

Scoring with `harness/score.sh` in the image (records under
`results/validation/val-base-<id>/` and `val-ref-<id>/`):

| Patch | Reward | Tests |
|---|---|---|
| empty (starting code) | 0 | 16 failed, 5 passed |
| `solution/reference.patch`, run 1 | 1 | 21 passed |
| `solution/reference.patch`, run 2 | 1 | 21 passed |
| `solution/reference.patch`, run 3 | 1 | 21 passed |

One check takes about 17 seconds inside the container, nearly all of it
importing the package. Nothing in the tests depends on time, threads or random
numbers.

On the starting code all 16 failures are assertion failures about behaviour
(slots not returned, descriptor not reset, wrong error seen, later pools not
freed); none is an import or collection error. The 5 tests that pass on the
starting code guard behaviour that already works: success, "no space" in the
group and in the controller, a derived descriptor whose source pool is missing,
and a successful `write` that queues its operation and frees nothing.

The same results were seen first outside the container (fresh clone at the
base commit, `uv` environment with the same packages): 16 failed / 5 passed
before, 21 passed after.

## The hidden tests and how they differ from the upstream tests

The source change added four tests to an existing 1,500-line unit test module
that also needs many other pool classes. `tests/test_host_slot_rollback.py` is
a standalone rewrite (21 test cases from 10 test functions) of the same
scenarios. Differences:

- **Observation point.** Upstream patches `group.free` and `pool.alloc` with
  mocks and reads the mock's call list. Here every host pool is a real
  `LogicalHostPool` subclass that records the `free` calls it receives and can
  be told to raise from `alloc` or `free`. A solution may therefore free
  through `HostPoolGroup.free` or through the pool directly.
- **Dropped: the order of frees.** Upstream asserts frees happen in reverse
  allocation order. That is a design choice, so here only "each pool that this
  call allocated from is freed exactly once" is checked.
- **Dropped: how the two errors are linked.** Upstream asserts that the
  original error's `__cause__` is the error from `free`. Here only "the caller
  sees the original error object" is checked.
- **Kept and stated in the instruction:** the failing pool is not asked twice;
  descriptors filled by this call are reset, including the one whose free
  failed; slots the caller passed in are untouched.
- **Added:** the failing pool in each of three positions (upstream: one); the
  failing `free` in each of three positions (upstream: one); "no space"
  followed by a failing `free` (the remaining pools are still freed and the
  caller sees the error from `free`, which is what the reference does);
  the controller reached through both `allocate_host_transfers` and `write`,
  with both an `alloc` error and an eviction-callback error; the controller
  when giving back the primary slots fails too; and a follow-up allocation
  after each failure to show that nothing leaked.
- The controller is built as upstream builds it: `HybridCacheController.__new__`
  with only `mem_pool_host` and `write_queue` set. The instruction says so.
- The tests rely on pools being visited in name order. That is existing,
  documented behaviour of the starting code, and the instruction repeats it.

## Other solutions tried (scored in the image)

| Variant | Reward | Tests |
|---|---|---|
| Independent second solution, written by us: no nested undo function, frees in allocation order, `for/else` with a success flag in the group and `try/finally` in the controller, catches `Exception` rather than `BaseException`, does not link the two errors | 1 | 21 passed |
| Shortcut: wrap the loops in `try/except`, call the old undo loop, re-raise (and the same in the controller) | 0 | 7 failed, 14 passed (all cases where a `free` fails) |
| Shortcut: catch the error, undo, and return `None` as if it were "no space" | 0 | 16 failed, 5 passed |
| Reference patch, group file only | 0 | 5 failed, 16 passed (the controller cases) |
| Reference patch, controller file only | 0 | 16 failed, 5 passed |

## Not covered

- Errors that are not subclasses of `Exception` (for example
  `KeyboardInterrupt`). The reference catches `BaseException`; the tests use
  ordinary exceptions only, so a solution that handles only `Exception` passes.
- Two or more `free` calls failing in the same undo (the reference reports the
  first one).
- An error raised while resolving derived descriptors (those that reuse
  another pool's slots) rather than while allocating.
- The other allocation path of the controller, used when host pools share one
  memory region (`allocate_shared_host_transfers`). The source change does not
  touch it.
- A real controller built by its constructor, real KV host pools with tensors,
  and any GPU behaviour.
- `environment/setup.sh` was not run as a script; the same commands were run
  by hand in the scratch directory.
