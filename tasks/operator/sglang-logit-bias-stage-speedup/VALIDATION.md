# Validation record: sglang-logit-bias-stage-speedup

Validated: **yes** (the combined check fails on the starting code and passes on
the reference solution; both parts were run on this machine on 2026-12-09).

## Source change

- sgl-project/sglang pull request 54025, "[Perf] sampling: Gather and apply
  logit_bias in one Triton launch each", merged 2026-11-30.
- `fix_commit` 886b79f1b960431721923b9341abb22858c0c3f8 (squash commit, subject
  ends with `(#54025)`), `base_commit` = its parent
  042775c7133e5f0cca76c020e56ae6f10ffbf5bc.
- Non-test change: 3 files, +168 / -3 lines (a new 132-line file with two
  Triton kernels, 16 lines registering them, and the call site).
- What it does: the per-step logit_bias stage was about 17 small PyTorch GPU
  operations (14 in `LogitBiasStore.gather`, 3 in `LogitBiasRows.apply`); the
  change replaces them with one hand-written Triton kernel each, bit-identical.
- Speed-up stated in the PR (measured by its author on a different GPU, a
  B300): host time per call 88 -> 20 microseconds for `gather` and 28 -> 12.7
  for `apply`; GPU time 20.9 -> 1.44 and 4.94 -> 1.25 microseconds at batch 1.
  Those numbers were NOT reproduced here; ours are below.
- Human author: the PR page's embedded author record for `hnyls2002`
  (Liangsheng Yin, project collaborator) has `isAgent: false`; `git show -s
  --format=%B` of the squash commit has no `Co-authored-by` trailer at all.
  Not verified: undeclared use of an assistant. A `claude` GitHub app shows up
  on the PR page (review comments), not as author.

## Environment actually used

- GPU: NVIDIA H200 (one of 8; index 5 via `CUDA_VISIBLE_DEVICES=5`), driver
  595.91.07. `nvidia-smi` showed 0 % utilisation and 0-4 MiB used on it before
  every run; no other process used it. CPU: Intel Xeon Platinum 8468. Linux 5.15.
- No Docker. `environment/setup.sh` was run from scratch in an empty directory
  (46 s with a warm `uv` cache): blobless clone, checkout of `base_commit`,
  `uv venv --python 3.12`, `uv pip install torch==2.14.1 sglang==1.0.0 numpy
  pytest` (this resolved to torch 2.14.1+cu130, triton 3.8.0, numpy 2.3.5,
  pytest 9.2.0, sglang 1.0.0 and 200 other packages).
- The released sglang wheel is only a source of dependencies. The checked-out
  source is first on `PYTHONPATH` and `run_tests.sh` asserts that `sglang` is
  imported from the checkout. Nothing was compiled from source; the changed
  code is PyTorch and Triton only (Triton compiles at first call).
- The reference solution was applied with `git apply solution/reference.patch`
  on the fresh checkout (applies cleanly; `git apply -R` restores the start).

## The check (`tests/run_tests.sh`, about 17 seconds in total)

Part 1, correctness (`tests/test_correctness.py`, 82 tests, about 4 s). The
candidate functions are compared with `tests/baseline_logit_bias.py`, a
verbatim copy of the starting file, run on CPU tensors. Tolerance: zero
(integer tensors equal, floating-point tensors bit-identical). Covered:
- `apply`: 6 shapes x 3 dtypes (float32, bfloat16, float16) x 3 memory layouts
  (contiguous, padded rows, every-other-column view), also checking nothing
  outside the view is written. Shapes (requests, rows per request, vocabulary,
  max entries per request): (37,3,5000,40) from the PR's test, and (1,1,5000,3),
  (2,1,131,100), (64,4,3001,40), (5,2,32000,700), (300,1,777,9).
- `gather`: store sizes / batch sizes (300,300) from the PR's test, and (1,1),
  (17,5), (64,64), (1000,700), (2048,2048); slots rewritten and taken out of
  order; runs of 1500 entries beside empty ones; `None` when no row has a bias;
  empty result when only empty biases.
- stale results: the store, the `offsets` tensor and the logits are changed in
  place between calls and the outputs must follow.
- gather then apply end to end on 5 shapes x 3 dtypes.
- no host/GPU synchronisation (PyTorch's sync debug mode set to "error").
- CPU tensors still give the same results.
The instruction mentions only 1, 16 and 64 requests with 3 entries as typical
cases; all the other shapes above are not mentioned.

Part 2, timing (`tests/bench_timing.py`, about 9 s). In one process on one GPU
it times one step's stage (`gather`, `apply`, `torch.cuda.synchronize()`,
measured with `time.perf_counter`) for the frozen starting code and for the
candidate. Six input shapes; three are the typical ones named in the
instruction, three are not named (8 requests with mixed 0-600 entries, 2 rows
per request, float16, vocabulary 32000; 128 requests mixed, float32, 151936;
256 requests x 20 entries, bfloat16, 50257). Per shape and repetition: 30
warm-up calls of each, then 6 rounds of 50 timed calls of each, alternating
and flipping the order each round; the median of the 300 calls is used. The
whole comparison is repeated 7 times. A repetition's score is the geometric
mean of the six speed-ups; the final score is the median of the 7 scores.
After each repetition the candidate's logits must be bit-identical to the
baseline's, and every call gets freshly allocated `offsets`/`counts` tensors.

Pass = all tests pass AND final score >= 2.4 AND every shape's median speed-up
>= 2.1 AND outputs identical.

## Measurements (NVIDIA H200, all numbers measured here)

Starting code against itself (shows the noise). Five runs of 7 repetitions
(two through `run_tests.sh` on the base checkout, three with
`bench_timing.py --self`): final scores 1.000, 1.002, 1.000, 1.000, 0.997;
all 35 repetition scores between 0.984 and 1.017. Noise is about +-1 %
(worst single repetition 1.7 %).

Reference solution. 12 separate process runs of 7 repetitions each with the
final timing script. Repetition scores of each run:

| run | scores of the 7 repetitions | final (median) |
|---|---|---|
| 1 | 2.872 2.909 2.911 2.898 2.912 2.903 2.917 | 2.909 |
| 2 | 2.792 2.771 2.785 2.791 2.777 2.755 2.752 | 2.777 |
| 3 | 2.885 2.887 2.886 2.884 2.892 2.884 2.901 | 2.886 |
| 4 | 2.813 2.807 2.807 2.790 2.818 2.791 2.789 | 2.807 |
| 5 | 2.858 2.876 2.879 2.933 2.903 2.898 2.905 | 2.898 |
| 6 | 3.077 3.169 3.018 3.019 3.119 2.999 3.005 | 3.019 |
| 7 | 2.901 2.849 2.832 2.843 2.831 2.843 2.850 | 2.843 |
| 8 | 2.928 2.974 2.968 2.999 2.956 2.951 2.951 | 2.956 |
| 9 (run_tests.sh) | 2.847 2.848 2.886 2.852 2.854 2.888 2.863 | 2.854 |
| 10 (run_tests.sh) | 2.842 2.814 2.848 2.842 2.855 2.839 2.906 | 2.842 |
| 11 (run_tests.sh) | 2.764 2.734 2.743 2.739 2.758 2.726 2.739 | 2.739 |
| 12 (run_tests.sh, final thresholds) | 2.756 2.755 2.742 2.743 2.763 2.799 2.754 | 2.755 |

Spread: inside one run the 7 scores stay within about 2 % of each other (run 6
is the widest, 2.999-3.169). Between runs (new process, kernels compiled
again) the final score ranged from 2.739 to 3.019, about +-5 % around 2.85.
The slowest single shape's median speed-up ranged from 2.648 to 2.900.

Absolute times in run 12 (microseconds per call, starting code -> reference):

| shape | start | reference | speed-up |
|---|---|---|---|
| 1 request, 3 entries, float32 | 145.2 | 54.0 | 2.69 |
| 16 requests, 3 entries, float32 | 145.2 | 53.6 | 2.70 |
| 64 requests, 3 entries, 4 rows each, bfloat16 | 156.2 | 53.9 | 2.85 |
| 8 requests, mixed, 2 rows each, float16 | 153.6 | 54.3 | 2.83 |
| 128 requests, mixed, float32 | 148.5 | 55.7 | 2.65 |
| 256 requests, 20 entries, bfloat16 | 154.6 | 55.2 | 2.81 |

Chosen thresholds: final score >= **2.4**, each shape >= **2.1**. Reasoning:
the lowest final score the reference reached in 12 runs was 2.739; the
run-to-run spread is about 10 % from lowest to highest, far larger than the
1 % in-process noise, so the threshold is set about 12 % under the lowest
observed value (2.739 x 0.88 = 2.41). The per-shape floor is the lowest
observed shape value (2.648) less about 20 %, because single shapes vary more.
With these values the reference passed 12 of 12 runs with a margin of at least
0.33, and the starting code (1.00) is nowhere near. The thresholds are tied to
this GPU, CPU and software versions: most of the measured time is host-side
launch cost, so a different CPU will move the ratio; re-measure before using
the task on other hardware.

## Fails before, passes after (admission rule 3)

`run_tests.sh` on the fresh checkout from `setup.sh`:

| state | correctness | final score | slowest shape | exit code |
|---|---|---|---|---|
| starting code (`base_commit`) | 82 passed | 1.000 | 0.997 | 1 (FAIL) |
| reference patch applied | 82 passed | 2.755 | 2.653 | 0 (PASS) |

The correctness part alone passes on the starting code by construction (the
starting code is the reference for the results); the task fails there only on
speed. The PR's own test file (4 tests) was also run unchanged on `fix_commit`:
4 passed. It is not shipped in `tests/` because it imports the new kernel
module by name, which would dictate the solution's structure; its inputs were
adapted to go through the public methods.

## Shortcuts tried (each written as a small patch on the starting code)

| shortcut | correctness | timing | caught by |
|---|---|---|---|
| A. Remember `gather`'s result, keyed by the identity of the input tensors | 1 of 82 fails (in-place change test) | score 3.40 but FAIL: logits differ after the timed calls | both parts. Before the timing script was changed to hand fresh `offsets`/`counts` tensors to every call, this shortcut PASSED the timing part with 3.34 and was caught only by the one correctness test; the fresh-tensor guard was added because of this. |
| B. Lower precision: add the bias directly in the logits' type with one accumulating scatter | 15 of 82 fail (bfloat16 / float16 not bit-identical) | 0.73, slower than the start, and outputs differ | both parts |
| C. Build the row and position indices on the host with NumPy and copy them to the GPU each step (pinned, non-blocking) | 3 of 82 fail (the in-place change test, the long-runs test and the empty-bias test; causes of the last two not investigated) | 1.21, FAIL | both parts; but see the gap below |

Known gaps and the extra guard each would need:
- A non-blocking copy from pinned host memory is NOT flagged by PyTorch's sync
  debug mode (checked directly: `.item()`, `.cpu()`, a pageable copy and
  `nonzero` are flagged; a pinned non-blocking copy is not). Shortcut C is
  caught only because one test changes `offsets` on the GPU without changing
  the host arrays, and because it is too slow anyway. A direct guard would
  count "Memcpy HtoD" events with the PyTorch profiler; not built.
- A cache keyed by tensor *contents* would need a GPU-to-host read, which the
  sync test catches. A cache compared entirely on the GPU was not tried.
- The instruction forbids recompiling when the batch size or entry count
  changes. The check does not measure this directly: the tests would still
  pass, only slower, and the timing part uses a fixed entry count per shape. A
  guard would time a sequence of calls with a different entry count each call
  after warm-up. Not built.
- The timing script lives in the same process as the candidate, so a candidate
  that detects the benchmark (for example by inspecting the call stack) could
  behave differently under timing. Only the bit-identity check after each
  repetition stands in the way. Not tried.
- Special-casing the tested shapes: the three unnamed shapes and the
  bit-identity check make this unattractive, but an agent that guesses a shape
  could still special-case it legitimately fast; there is no guard beyond
  hidden shapes.

## Not verified

- The task on any GPU other than the H200, or under Docker.
- The PR's own speed numbers (B300) and its end-to-end serving measurements
  with a real model; only the two functions were exercised, with synthetic
  tensors.
- Whether a solution other than the reference's approach can reach 2.4 (for
  example fewer PyTorch operations without a custom kernel). Shortcut C, at
  1.21, suggests reducing PyTorch operation count alone falls well short, but
  no serious alternative solution was written.
- The environment section of the instruction names Triton as installed, which
  is a mild hint toward the reference's technique.

## Candidates rejected

Read: about 170 titles (the first 80 lines of `operator__optimize.tsv` plus 90
lines left after filtering out AMD / ROCm / NPU / Blackwell titles and keeping
kernel-like keywords); commit metadata and trailers of 19; full diffs and PR
pages of 2.

- vllm 58737 (fuse the mamba block-table gather into one Triton kernel, "6x"):
  first choice by title, but the commit carries `Co-authored-by: Claude Opus 5`
  and the author is at AMD with AMD-specific notes; breaks rule 1.
- sglang 54696, 48229, 46147, 48367, 43501 and vllm 57534, 61646, 72080, 67725:
  all carry a `Co-authored-by` trailer naming a model or the `vllm-agent`
  account; break rule 1.
- vllm 47463 (`fused_topk_bias`, "1.5~2x"): human author and a stated speed-up,
  but the change is in a `.cu` file and needs the project's C++/CUDA extension
  rebuilt.
- sglang 46111 (vectorise a RMSNorm + RoPE kernel): change is in a `.cuh` CUDA
  source file; same build problem. Trailers not checked.
- sglang 20501 (fuse temperature and softmax): 787 lines over 5 files and
  later reverted by 22046.
- sglang 22386 (LoRA Triton `sgemm` "better grid"): human author, Triton, has
  a test; kept as the runner-up. Not chosen because it spans 6 source files and
  the title suggests part of the gain is launch-grid selection; diff not read.
- sglang 43227 (avoid gate copies in gated RMSNorm, Triton): human author by
  trailers; plausible second runner-up; diff not read.
- sglang 45631, 32109, 30947 and vllm 68097: no model trailer, not examined
  further once 54025 validated.
- Everything with AMD, ROCm, gfx, HIP, NPU, SM100/SM103/SM107/SM120 or B200 in
  the title: wrong hardware for this machine.
