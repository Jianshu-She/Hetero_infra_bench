# Validation record: sglang-nvfp4-packed-token-embedding

Result: **validated = yes**. The check fails on the starting code and passes
with the reference patch. Both results were observed on this machine on
2026-12-09, including one run that started from an empty directory using only
the files in this package.

## Source

- Change: https://github.com/sgl-project/sglang/pull/34222, "Support NVFP4
  token embedding in ModelOpt mixed-precision checkpoints", merged 2026-08-09.
- `fix_commit` d6a066131cad33a7429f6c1f5a6332d44df9e753 (squash commit whose
  subject ends in `(#34222)`), `base_commit` = its only parent
  e226bb711c255ad378ee10ea12772b2ed914de9a.
- The change touches two files: `python/sglang/srt/layers/quantization/modelopt_quant.py`
  (+115 / -1, the reference patch) and one new test file (+124).
- Author check: the pull request page title reads "... by hnyls2002" (a
  personal maintainer account, not a `[bot]` account). The commit message has
  a single trailer, `Co-authored-by: Brayden Zhong`, a person. A pattern
  search of the commit message for model or agent names
  (claude, copilot, cursor, codex, gpt, gemini, devin, agent, bot,
  "generated with") found nothing. This only rules out *declared* model
  authorship.

## Environment actually used

- Linux x86-64, 128 CPU cores; no GPU was used (8 idle NVIDIA H200 present).
- Python 3.12.9, virtual environment made with `uv`.
- `uv pip install "sglang==0.5.17" pytest`. 0.5.17 is the nearest earlier
  PyPI release (published 2026-08-08, one day before the base commit). It is
  installed only for its dependencies. The code under test is the checkout:
  `PYTHONPATH=<repo>/python` is put first, and `setup.sh` asserts that
  `import sglang` resolves to the checkout.
- Why not install the checkout itself: `uv pip install -e python` was tried
  first and failed, because the project builds a Rust extension that needs
  rustc 1.92 and this machine has 1.90. The Rust extension is not used by the
  code this task touches.
- Resulting PyTorch version: 2.11.0+cu130.

## Commands run and results

From-scratch run of the package (fresh directory, warm download cache):

```
WORK_DIR=<scratch>/fresh bash environment/setup.sh      # exit 0, 1 min 26 s
cd <scratch>/fresh/sglang                               # HEAD = e226bb71...
WORK_DIR=<scratch>/fresh bash tests/run_tests.sh        # BEFORE
git apply <package>/solution/reference.patch
WORK_DIR=<scratch>/fresh bash tests/run_tests.sh        # AFTER
```

BEFORE (starting code, nothing changed), exit code 2:

```
E   ImportError: cannot import name 'ModelOptNvFp4EmbeddingMethod' from 'sglang.srt.layers.quantization.modelopt_quant'
ERROR test_nvfp4_embedding.py
ERROR test_nvfp4_embedding_dispatch.py
!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!
14 warnings, 2 errors in 12.86s
```

AFTER (reference patch applied), exit code 0:

```
6 passed, 14 warnings in 13.85s
```

Time for one check: about 16 seconds of wall time, nearly all of it importing
the package. The first setup needs a download of roughly 4.6 GB and about 9 GB
of disk for the environment (PyTorch and GPU libraries come in as
dependencies even though the check runs on CPU).

## The hidden tests and what was changed

- `tests/test_nvfp4_embedding.py`: the test file from the source change,
  **byte-for-byte unchanged**. Two tests: a lookup compared, with zero
  tolerance, against a plain per-element decoding loop; and the error for a
  row length that is not a multiple of the group size.
- `tests/test_nvfp4_embedding_dispatch.py`: **added by us, not part of the
  source change.** Four tests. Reason: the original test only builds the new
  method object directly, so 15 of the 115 changed lines (the part that makes
  the checkpoint description select the method for the embedding layer) were
  not checked at all, and neither was "the table stays packed" after a lookup.
  The added file:
  1. builds a real `VocabParallelEmbedding` from a mixed-precision checkpoint
     description, checks the new method was selected, loads the three tensors
     through the layer's normal weight loaders (including the 0-dimensional
     table scale), and compares a lookup with zero tolerance against an
     independent decode that also decodes the 8-bit scale bytes by hand and
     covers every non-negative 8-bit scale code and all sixteen 4-bit codes;
  2. checks that after the lookup the layer still holds less than 60% of the
     bytes a 16-bit table would need (parameters plus buffers);
  3. checks an unlisted embedding and an excluded embedding still get the
     ordinary full-precision table;
  4. checks the output head is not given the embedding method.
- `tests/run_tests.sh`: sets `PYTHONPATH`, copies the two test files to a
  temporary directory and runs `pytest`. It also unsets `CUDA_VISIBLE_DEVICES`
  when that variable is set to an empty string, because SGLang's own test
  helper module reads its first character and crashes otherwise (seen here
  when trying to force CPU with `CUDA_VISIBLE_DEVICES=""`).

Zero tolerance is fair to other correct solutions: the tests use table scales
that are powers of two (0.125 and 0.03125), block scales with at most 4
significant bits and codes with at most 2, so every exact product has at most
6 significant bits and fits in bfloat16 (8 bits) whatever the order of
multiplication or the working precision.

## Checks against trivial or shortcut solutions

All run in the scratch checkout, same environment, same test files.

| Variant | Result observed |
|---|---|
| No change (empty patch) | Fails: 2 collection errors (import fails), exit code 2. |
| Only the new class, without the selection logic in the config | `1 failed, 5 passed`. The original test file passes; the added end-to-end test fails. So the original test alone would accept a solution that never takes effect for a real checkpoint. |
| Reference patch, modified so the first lookup unpacks the whole table into a full-precision buffer on the layer and later lookups index that | `1 failed, 5 passed`. Caught only by the added "table stays packed after lookup" check. |
| Full reference patch | `6 passed`. |

Reasoned, not run:

- Allocating a full-precision table in `create_weights`: fails the shape and
  type assertions in both files, and the packed bytes could not be copied in.
- Hard-coding outputs: inputs are seeded random tables of two different sizes
  with six different id sets; not practical.
- Hard-coding group size 16: **would pass.** Every test uses 16, as does every
  checkpoint the source change targets. The instruction says to read it from
  the configuration; a test with another group size (for example 32) would be
  needed to enforce that. Not added, because we did not confirm that the
  reference behaviour for other group sizes is intended to be supported.
- Hiding a full-precision copy somewhere the size check does not look (a plain
  Python attribute instead of a parameter or buffer, or a module-level cache):
  **would pass.** Closing this needs a memory measurement around the lookup
  (for example peak allocation on a large table) rather than a count of
  registered tensors.

## Not verified

- GPU behaviour. The check is CPU-only, like the original test. The reference
  keeps its lookup table as a module buffer so that it follows the layer to
  the GPU; nothing here tests that.
- Loading a real checkpoint end to end, or running under more than one
  tensor-parallel rank (the added test uses a single rank, no padding).
- The exact dependency versions of the base commit. Its `pyproject.toml` pins
  `torch==2.13.0`; the 0.5.17 release that supplied the environment resolved
  to torch 2.11.0. Nothing in this change depends on the difference, but it
  was not run under the exact pins.
- Docker: not available on this machine, so no Dockerfile was written.

One observation while writing the added test: with the reference patch,
building an embedding layer from a description that has no
`packed_modules_mapping` raises `TypeError` inside an existing helper
(`is_layer_skipped` is handed `None`). The real model loader always fills that
field in, so the added test passes an empty map. A solution is not required to
handle the missing case.

## Candidates considered and rejected

Candidate lists: `precision__implement.tsv` (607 rows) and
`precision__debug.tsv`. First pass over the newest 150 rows per repository of
the implement list (300 commits) by commit message and file statistics; then
the diffs of about 25 were opened.

Finding that affected selection most: **123 of those 300 commits carry a
co-author trailer naming a model or coding agent** (vLLM 92 of 150, SGLang 31
of 150), for example `Co-authored-by: Claude ...` or `vllm-agent`. These fail
admission rule 1 and were dropped before reading. The candidate lists do not
mark this; the pull request author being a person is not enough.

| Candidate | Why rejected |
|---|---|
| vllm #64767, NVFP4 W4A16 token embeddings (the same feature in vLLM) | Good fit and CPU test, but the commit is co-authored by a model and an agent account. |
| vllm #67267, LUT-B per-channel block scales | Model co-author trailer. |
| vllm #65256, keep E8M0 scale bytes when loading | Model co-author trailer. Also a fix spread over 4 source files, closer to Debug and to weight loading. |
| vllm #61666, MXFP6 format support | Model co-author trailer. Also bumps an external library (compressed-tensors 0.17.0 to 0.20.1) that the feature relies on. |
| vllm #65272 and #66717, ModelOpt per-block INT8 layers / experts | Model co-author trailer. Also 5 to 8 files including kernel-selection code. |
| vllm #61530, MXFP4-packed Engram tables | Model co-author trailer. Also model-specific, with distributed tests. |
| vllm #72763, #67693, #61815, #67006, #62750 (config for unquantized checkpoints, random dummy FP8 weights, lm_head quantization, dense NVFP4, Hadamard rotation) | Model co-author trailer on each. |
| vllm #61620, online NVFP4 to MXFP4 | No model trailer. Mostly configuration plumbing (config and base-config files); the conversion itself is 37 lines. |
| vllm #66342, rewrite compressed-tensors regex targets | No model trailer. Name matching, no numerics. |
| vllm #50814, opt-in load-time MXFP4 dequantization | No model trailer. 26 lines behind an environment flag; flag-style change. |
| vllm #50029, preserve precision in online NVFP4 expert packing | No model trailer. Good numerical Debug candidate (31 lines), but it calls a quantization routine from the project's compiled extension, so it likely needs a GPU build; not tried. Suggested Debug fallback. |
| vllm #52890, AutoRound 2/3/5/6/7-bit | No model trailer. Routes to an existing kernel on CUDA; no numerics in the change. |
| vllm #45187, NVFP4 KV-cache scale search | No model trailer. Main change is CUDA C++; needs a full build of the project. |
| vllm #55684, layer re-quantization through the online API | No model trailer. Belongs to the layer, but 10 source files; too wide for a first demo. |
| sglang #27588, split gate/up global scales for NVFP4 MoE | No model trailer. Belongs to the layer; touches a GPU-only MoE runner, and reads as a fix. |
| sglang #35228, load quantized lm_head | No model trailer. Selection logic only, no numerics. |
| sglang #27867, load-time weight dequantization (DSv4) | No model trailer. Its only test is a full-model run on an H200 with real weights. |
| Many rows by title only (KV cache in FP8/NVFP4, attention backends, MoE backends for a given GPU generation, cache transfer between servers) | Not this layer: they are kernels, backend selection, or data transfer that happen to involve a low-precision format. |
