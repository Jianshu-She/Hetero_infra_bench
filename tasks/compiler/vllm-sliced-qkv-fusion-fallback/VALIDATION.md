# Validation record: vllm-sliced-qkv-fusion-fallback

Source change: vllm-project/vllm pull request 57299, squash commit `b39f760cc7`
("[torch.compile] Canonicalize functionalized split slices for fusion passes"),
parent (base) `171d1b9ef6`. The non-test part changes one file,
`vllm/compilation/passes/utility/split_coalescing.py`, +183 / -28 lines.

Result: **validated = yes**. The hidden check fails on the base commit
(13 of 42 tests fail) and passes on the reference solution (42 of 42).
Everything below was run on 2026-12-09 on a Linux x86_64 machine with NVIDIA
H200 GPUs, using one GPU (`CUDA_VISIBLE_DEVICES=3`). Docker was not used.

## Environment (what `environment/setup.sh` does)

1. `git clone --filter=blob:none https://github.com/vllm-project/vllm.git`,
   check out the base commit.
2. `uv venv --python 3.12`, then
   `uv pip install vllm==0.30.0 pytest tblib pytest-asyncio pytest-timeout`.
   vllm 0.30.0 is the nearest release before the base commit (711 commits
   earlier) and pins the same PyTorch (2.13.0, CUDA 13 build). `tblib` is
   imported by the repository's `tests/conftest.py`; the two pytest plugins
   were installed as a precaution and may not be needed.
3. The compiled extension modules (`*.so`, 13 files) of the 0.30.0 wheel are
   copied into the checkout's `vllm/` package, and tests run with
   `PYTHONPATH=<checkout>` so the checkout's Python files are used. vLLM was
   **not** built from source. This is sound here because the change is Python
   only, but it means the compiled parts are 711 commits older than the Python
   code; all 42 tests and the repository's related test files ran without any
   sign of a mismatch.

`setup.sh` was run once from an empty directory exactly as shipped: it
finished in 52 s (with a warm `uv` download cache; a cold run will take longer,
not measured) and its smoke test printed `torch 2.13.0+cu130`, vllm imported
from the checkout, `cuda available: True`.

## The check

`tests/run_tests.sh` copies `tests/test_sliced_qkv_partition.py` into the
checkout's `tests/compile/passes/` (it uses the repository's own
`tests/compile/backend.py` helper), runs it with pytest, and removes it again.
It exits 2 if no GPU is visible or if any test was skipped. One run takes
about 65 s wall time (50 s inside pytest).

What the 42 tests are:

| Group | Tests | Kind of check | On base |
|---|---|---|---|
| `test_qk_norm_rope_is_fused` (GPU; 4 ways of cutting qkv x 2 rotary styles x 2 dtypes) | 16 | Compile a tiny synthetic module with the normal pass order. Behaviour: outputs equal to the same module compiled without the optimisation passes (atol = rtol = 2e-3 for float16, 1e-2 for bfloat16, the tolerances of the repository's own test). Property: exactly one fused operation in the final graph and no separate rotary-embedding call. | 8 fail (the two slice forms), 8 pass (the two split forms; these guard existing behaviour) |
| `test_rope_write_back_is_removed` (GPU; re-read as split or as slices x 2 dtypes) | 4 | Behaviour: outputs equal to the uncompiled module (default `assert_close` tolerance). Property: no `slice_scatter` left in the final graph. | 2 fail (slices), 2 pass (split) |
| `test_pass_keeps_results_for_*` (CPU; hand-built graphs) | 21 | Behaviour only: execute the graph, run `SplitCoalescingPass`, execute again, require bit-identical outputs and a graph that passes `lint()`. Covers complete partitions, gaps, overlaps, repeats, step 2, several dimensions, nested slices, and splits along equal/different dimensions. | 3 fail (splits along different dimensions return wrong shapes: the pre-existing bug the PR also fixed), 18 pass |
| `test_repeated_identical_splits_are_still_merged` (CPU) | 1 | Structural: three identical splits become one. This is behaviour the pass already had and documents; it stops "switch the pass off". | passes |

So the check is **behavioural plus a property check, not a comparison with the
reference graph**. It never asks for `split_with_sizes` nodes, a particular
node count or particular metadata after the slice rewrite; it asks that the
downstream optimisation actually fires and that numbers do not change. A
solution that instead taught the two downstream passes to recognise slices
would pass as well (not tried, reasoned from what the tests assert).

### Relation to the pull request's own tests

The PR's test file is shipped unchanged in `tests/pr_tests/test_split_coalescing.py`
and runs only with `STRICT=1`; it is not part of the score. It was not used as
the scoring check because most of its new tests compare the rewritten graph
with the reference solution's output (number of `slice` / `split_with_sizes`
nodes, the split's arguments, object identity of metadata, and "unsafe slice
groups must be left untouched"). The scoring file was written for this task.
It re-uses from the PR and the repository: the synthetic QK-norm/RoPE module
(from the existing `test_qk_norm_rope_fusion.py`), the RoPE-only module (from
the existing `test_scatter_split_replace.py`), the hand-built slice graphs and
their list of unsafe cases, the nested-slice graph and the different-dimension
split graph (all from the PR's tests). Changes: graph-shape assertions were
replaced by "execute before and after, compare", and the two compiled tests
were added because they measure the two symptoms the PR description reports
(fusion count 0 instead of 6; two `slice_scatter` left).

One piece of the scoring file is an emulation and should be reviewed: the
symptom "q, k, v are re-read as slices after the in-place write" only arises
naturally with PyTorch 2.15, but the base commit pins 2.13. The test helper
`reread_parts_as_slices` rewrites the 2.13 graph into that shape (each
`split_with_sizes` + `getitem` that reads from a `slice_scatter` result becomes
one `aten.slice`) before the vLLM passes run. The shape was modelled on the PR
description, not on a real PyTorch 2.15 graph, which was not available here.

## Observed results

Base commit, fresh environment from `setup.sh`:

```
13 failed, 29 passed in 52.00s          (run_tests.sh exit code 1)
```

Failure reasons on base (collected in the development checkout, same commit):

```
8x AssertionError: qkv_form=slices / slices_any_order: the fused QK-norm + RoPE operation is not in the final graph; the slow separate operations are still used
2x AssertionError: re-read as slices: the write-back of q/k into the qkv tensor is still in the final graph
3x AssertionError: output 2: shape torch.Size([8, 4]) != torch.Size([4, 8])   (or the reverse)
```

All 13 are assertion failures of the intended kind; none is an import or
set-up error.

After `git apply solution/reference.patch`:

```
42 passed in 50.30s                     (run_tests.sh exit code 0)
```

The PR's own test file (`STRICT=1`): on base 5 failed (together with two
existing test files: `5 failed, 43 passed`); with the reference patch all of
its tests pass (`55 passed` when run together with the scoring file).
`STRICT=1 bash run_tests.sh` in the fresh environment with the reference patch:
`42 passed` then `13 passed in 11.79s`, exit code 0.

## Checks against trivial or wrong solutions

All run with the scoring file on the base commit plus the stated modification.

| Modification | Scoring file result |
|---|---|
| No change (empty patch) | 13 failed, 29 passed |
| `SplitCoalescingPass.__call__` returns immediately (pass switched off) | 17 failed: all slice cases, plus the guards for repeated splits and for the split-form write-back removal. The 3 different-dimension tests pass, as expected. |
| Reference solution with its "slices must exactly cover the dimension" test removed (an over-eager rewrite) | 5 failed: gap, overlap, missing start, missing end, duplicate slice all change results or break the graph |
| A different, more aggressive but correct solution: any non-overlapping slice group is rewritten, uncovered ranges become extra unused split outputs, no metadata put on the new split node (`alt_solution.diff` in the scratch area, not shipped) | **42 passed**. The PR's own tests reject this solution (3 failures in `test_slice_partition_rejects_unsafe_groups`), which is the concrete reason the scoring file is behavioural. |

Hard-coding: the tests use several sizes (2048/512, 512/256, 4/4, 4/2/2, 1/1),
two dimensions and shuffled slice order, and compare numeric results, so a
constant answer does not pass. Switching a fusion off or changing a default
cannot pass, because the tests construct the passes themselves and require
the fused operation to be present.

## Not verified

- No end-to-end run with a real model (the PR mentions a Qwen3 FP8 fusion
  test); only synthetic modules were used.
- The problem was not reproduced on PyTorch 2.15, where it arises naturally;
  see the note on the emulation helper above.
- The alternative "fix the downstream passes instead" solution was not
  written and tried.
- Cold-cache install time; behaviour on other GPUs or without CUDA 13 drivers.
- The instruction names `SplitCoalescingPass` because the hidden safety tests
  call it directly and one reported problem is a wrong result of that pass.
  This narrows where an agent will look, although it does not say what to
  change. A stricter Debug version could drop problem 3 and the direct pass
  tests and keep only the compiled tests.
- "Written by a person" rests on the public record described in `task.toml`.

## Candidates read and rejected

Read: 26 candidates by `git show --stat`, 7 of them in full diff plus PR page.

| PR | Why not chosen |
|---|---|
| vllm 60318, clone elimination must not alias graph inputs/outputs | Best technical fit (wrong output after a rewrite; fully validated here on CPU and GPU: 4 + 2 tests fail before, pass after). Rejected on rule 1: the PR's checklist box "AI assistance was used" is ticked and its commits carry `Co-Authored-By: Claude Opus 5.5`. |
| vllm 48671, QK fusion with two attention geometries | Commit has `Co-authored-by: OpenAI Codex`. |
| vllm 68717, 65446 (compile wrapper fixes) | "AI assistance" box ticked, Claude co-author; also only 6-17 changed lines. |
| vllm 44574, layout-changing clones | Claude co-author trailer. |
| vllm 42543, skip `x.size(dim)` | 5 changed lines; a Claude co-author string appears on the PR page. |
| vllm 38360, `_decompose_size_nodes` with `getitem` users | Clean human PR and a valid fallback (crash, 33 lines), but the fix is nearly dictated by the error message and its test only inspects node arguments. |
| vllm 36595, empty-only partitions merged into splitting subgraphs | Tests mostly assert partition counts; the user-visible symptom is hard to state without stating the fix. |
| vllm 40726, codegen for unqualified names | Not examined in depth: 4 files, mostly code generation for the compile cache; a Copilot co-author string appears on the PR page but may belong to an unrelated merged-in commit. |
| vllm 39395, empty `sym_shape_indices` | About 15 changed lines; small guard. |
| vllm 33322, sequence-parallel pass | Test is an end-to-end run with a real model on several GPUs. |
| vllm 40627, 47573, 52142, 35921, 38015 (compile cache key, cache relocation) | Cache key / config plumbing, 2-25 lines, closer to runtime configuration than to compilation. |
| vllm 67686, 50444, 59941 | 2-4 changed lines. |
| vllm 64279, 58189, 60873 | Monkey-patches of PyTorch internals in `env_override.py` / depyf glue; reverts or backports rather than a self-contained change. |
| vllm 48757, fuse residual add + RMSNorm | Implement, needs ROCm/AITER kernels. |
| sglang "jit:" / "kernels:" titles in the list (e.g. 46177, 52074, 48773, 45174) | Hand-written kernels compiled at run time or their build cache: Operator or build tooling, not Compiler. Judged from titles and file paths only; diffs not opened. |

Roughly 10 of the 26 vLLM candidates examined change the graph-rewriting code
itself; the rest are compile-cache plumbing, wrapper glue, or operator code.
