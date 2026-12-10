# Validation record: vllm-multi-lora-cpu-backend

Source change: vLLM pull request 11100, "[Hardware][CPU] Multi-LoRA implementation for the CPU backend",
merged 2025-01-12. Base commit `f967e51f38` (parent of the squash commit), fix commit `8bddb73512`.

Result: **validated = yes** for the part of the change the check covers (see "Not verified").
All numbers below were observed on a machine with Intel CPUs (128 cores) and NVIDIA H200 GPUs, 2026-12-09.

## Environment actually used

Docker was not available. `environment/setup.sh` is what was run (it was also re-run from scratch in an empty
directory: 35 s with a warm package cache):

1. `git clone --filter=blob:none https://github.com/vllm-project/vllm.git`, checkout of the base commit.
2. `uv venv --python 3.12`, then
   `uv pip install --exclude-newer 2025-01-13T00:00:00Z "vllm==0.6.6.post1" pytest pytest-asyncio`.
   vLLM was **not** built from source. 0.6.6.post1 is the nearest release (184 commits before the base commit);
   it supplies the dependencies (torch 2.5.1+cu124, transformers 4.48.0) and the two compiled libraries.
   The date limit is needed: without it a current transformers release is installed and refuses torch 2.5.1.
3. The two compiled libraries of the wheel (`_C.abi3.so`, `_moe_C.abi3.so`) are symlinked into the checkout,
   and the checkout is put first on `PYTHONPATH`, so all Python code comes from the checkout.

The target environment is vLLM's CPU backend. A real CPU build of vLLM was not made. Instead the check hides all
GPUs (`CUDA_VISIBLE_DEVICES=""`) and installs vLLM's own `CpuPlatform` object as the current platform before
any test is imported (`tests/force_cpu_platform.py`). This is needed because vLLM decides its platform from the
installed package version and from the NVIDIA management library, not from visible devices.

## The check

`tests/run_tests.sh` copies the hidden test files over `tests/lora/` in the checkout and runs:

- Stage 1, CPU (always): 272 LoRA layer test cases from `test_layers.py` (embedding, embedding with added
  vocabulary, logits, replicated / row-parallel / column-parallel / packed linear layers, prefill and decode
  stage, 1 to 8 adapters, with and without LoRA bias; each compares the layer output with a by-hand
  application of every request's adapter) and 5 LoRA manager tests from `test_lora_manager.py`.
- Stage 2, one GPU (only with `RUN_GPU_REGRESSION=1`): the same selections on `cuda:0`, to confirm the existing
  GPU path was not broken.

Changes made to the upstream test files (all four are the fix-commit versions of `tests/lora/`):

- `test_layers.py`: one edit. The upstream helper required the CPU wrapper to be the class
  `PunicaWrapperCPU` in module `punica_cpu`; it now accepts any `PunicaWrapperBase` subclass that is not the
  GPU wrapper, so the check does not dictate file or class names.
- `conftest.py`, `utils.py`, `test_lora_manager.py`: unchanged.
- Selection by `-k` only: the device-independent arithmetic tests in `test_layers.py` (1025 cases that already
  pass on the base commit) and the GPU-only rotary-embedding test are left out; the four manager tests that
  download adapters or a 7B model are left out.
- Not used: upstream `test_punica_ops_sizes.py` / `test_punica_ops_variation.py` (they import the new operator
  modules by path and would give away the file layout) and the end-to-end tests that need model weights.

## Observed results

Before (base commit), `WORK_DIR=... tests/run_tests.sh`:

```
=== Stage 1: CPU backend ===
272 failed, 1409 deselected in 108.39s (0:01:48)        every failure: NotImplementedError
exit=1
```

Base commit, stage 2 selection run by hand on one GPU (should already pass, and does):

```
272 passed, 1409 deselected, 1 warning in 161.63s (0:02:41)
```

After (base commit + `git apply solution/reference.patch`; the patched tree was confirmed identical to the fix
commit for all non-test files), `RUN_GPU_REGRESSION=1 tests/run_tests.sh`:

```
=== Stage 1: CPU backend ===
272 passed, 1409 deselected in 945.22s (0:15:45)
5 passed, 4 deselected in 2.33s
=== Stage 2: GPU regression (one GPU) ===
272 passed, 1409 deselected, 1 warning in 144.58s (0:02:24)
5 passed, 4 deselected, 1 warning in 2.19s
ALL CHECKS PASSED
exit=0
```

Repeat of the "after" run in a second, empty directory created by `environment/setup.sh`, with nothing else
running and `OMP_NUM_THREADS=16`:

```
=== Stage 1: CPU backend ===
272 passed, 1409 deselected in 816.26s (0:13:36)
5 passed, 4 deselected in 2.04s
=== Stage 2: GPU regression (one GPU) ===
272 passed, 1409 deselected, 1 warning in 129.30s (0:02:09)
5 passed, 4 deselected, 1 warning in 2.33s
ALL CHECKS PASSED
exit=0          (total 16 min 19 s)
```

## Trivial-solution check

- Empty change: this is the "before" run above, 272 failures.
- Feature switched off: a stub was tried in which `get_punica_wrapper` returns, on CPU, a wrapper whose five
  operations do nothing (so no adapter is ever applied). Result:
  `240 failed, 32 passed, 1409 deselected` ("Tensor-likes are not close"), exit 1. The 32 cases that pass with
  the stub are a weakness of the upstream tests for some parameter combinations, but the check as a whole fails.
- Reusing the GPU wrapper on CPU: rejected by the adapted helper (must not be the GPU wrapper), and the Triton
  kernels cannot run on CPU tensors. Not run separately.
- Hard-coding: expected outputs are computed from random weights and random adapter assignments on every run,
  so there is nothing to hard-code.
- No parameter or flag can make the base commit pass: the CPU branch does not exist.

## Time for one check

A passing check takes about 14 minutes for stage 1 (CPU) and about 2.5 more for stage 2 (GPU): 16 to 19
minutes in total. This is slow for a demo; the cost is the upstream tests building large layers (vocabulary up
to 256,512) ten times per case. More threads did not help (8 and 16 threads gave similar times). A failing run
on the base commit takes under 2 minutes; the no-op stub took about 7.

## Not verified

- **The CPU worker part of the change is not exercised.** About 150 of the roughly 630 added lines
  (`cpu_model_runner.py`, `cpu_worker.py`, `cpu_executor.py`) make the CPU worker load and activate adapters.
  Upstream tests this only end to end with a real model on a real CPU build (`tests/lora/test_qwen2vl.py`),
  which needs multi-gigabyte weights and a source build. The instruction asks for this part (item 4) but the
  hidden check cannot tell whether it was done. A solution that only implements the wrapper passes.
- No real CPU build of vLLM was used; the CPU platform is selected by the test harness as described above.
  In a real CPU build Triton is not installed; here it is installed but unused on the CPU path.
- No timing requirement is checked. The spec's Port row says "meets the stated speed requirement"; the source
  change states none.
- Whether the wheel's compiled libraries (0.6.6.post1) match the base commit exactly was not checked; only the
  GPU regression stage loads them and it passes.

## Notes on fit

- Layer: the larger share of the change is execution management (the wrapper that maps a mixed batch of
  requests onto per-adapter operations, and the CPU worker's adapter handling), so the primary layer is Runtime;
  the new CPU compute functions (about 110 lines) are Operator, recorded as the secondary layer.
- Size: about 630 added lines in non-test files, above the 30 to 400 line guideline. About 350 of them are one
  file that mirrors the existing GPU wrapper.

## Rejected candidates

Read: about 45 titles in detail (file lists), 9 full diffs.

| Candidate | Why rejected |
|---|---|
| sglang 26385, CPU platform class | Good fit and unit-tested, but the PR's branch is named `claude/frosty-rubin-fc96f9`, the naming pattern of an AI coding tool, so human authorship is doubtful. The author account itself is a person. |
| vllm 51471, MLA attention prefill on CPU | Commit carries `Co-authored-by: Codex`. Also mostly operator-level code. |
| vllm 66969, HF3FS KV connector on non-CUDA devices | Commit carries `Co-authored-by: vllm-agent`; belongs to communication and storage. |
| sglang 12961, DP attention on CPU | Genuine port, but the only test starts a server with a real DeepSeek model and an AMX CPU build and checks GSM8K accuracy. |
| vllm 61995, model runner v2 on CPU | The ideal runtime port, but about 12,000 lines in 62 files. |
| vllm 16441 (V1 engine on CPU), 10355 (chunked prefill and prefix caching on CPU), 49453 (MLA backend on CPU), 46202 | Need a CPU source build including C++ kernels, and their tests need model weights. |
| sglang 13881, 48545 (CPU graph runner) | Tests need a running server with a model. |
| sglang 27862, speculative decoding on CPU | 36 files, about 850 lines of C++. |
| sglang 35888, CPU offload for MXFP8 KV cache | Not a port (CPU here is a storage tier), and the test covers only a small helper. |
| sglang 32382, 38750, 45918; vllm 62701, 70710 | Device-agnostic fixes of 1 to 25 lines: too small. |
| vllm 37550, 49960, 42468, 52092, 45086 | CPU fixes with no tests in the PR. |
| vllm 21448, 24795, 49919 | Not ports (new feature or refactor). |
| Most `[ROCm]`, `[XPU]`, `[NPU]`, `[MLX]`, `[TPU]` entries in `runtime__port.tsv` | Target hardware not present on this machine. |
