# Graph optimisations are silently lost when q, k and v are taken as slices

You are working in a checkout of vLLM (`vllm/`). The code concerned is the set
of graph passes under `vllm/compilation/passes/`. These passes run on the graph
that PyTorch's compiler hands to vLLM and replace groups of operations with
faster ones.

## Background

In an attention layer one projection produces a single tensor `qkv`, which is
then cut along its last dimension into three adjacent parts: `q`
(`q_size` wide), `k` (`kv_size` wide) and `v` (`kv_size` wide). In the graph
this cut can appear in two equivalent ways:

```
# form A: one split, three indexed outputs
parts = aten.split_with_sizes(qkv, [q_size, kv_size, kv_size], -1)
q = parts[0]; k = parts[1]; v = parts[2]

# form B: three adjacent slices
q = aten.slice(qkv, 1, 0, q_size)
k = aten.slice(qkv, 1, q_size, q_size + kv_size)
v = aten.slice(qkv, 1, q_size + kv_size, q_size + 2 * kv_size)
```

Form B is what you get when a model writes `qkv[..., a:b]`. Newer PyTorch
releases also produce form B on their own, even for a model that calls
`qkv.split(...)`, whenever the parts are read again after an in-place write
(see problem 2). The two forms compute the same values.

## What is reported

**Problem 1: the fused QK-norm + RoPE operation is not used.**
A module that cuts `qkv`, applies RMS normalisation per head to `q` and `k`,
and then applies the rotary position embedding is compiled with the passes
`NoOpEliminationPass`, `SplitCoalescingPass`, `QKNormRoPEFusionPass`,
`PostCleanupPass`, in that order (the order vLLM uses). With form A the final
graph contains one fused operation (`fused_qk_norm_rope`) in place of the
separate normalisation and rotary-embedding calls. With form B, in any order of
the three slices, the outputs are correct but the final graph still contains
the separate operations and no fused one. Nothing is logged as an error; the
model simply runs on the slower path.

**Problem 2: the write-back after an in-place rotary embedding is not removed.**
A module clones `qkv`, splits it, and applies the in-place rotary embedding to
`q` and `k`. Before vLLM's passes the graph is:

```
parts = split_with_sizes(qkv, [q_size, kv_size, kv_size], -1)
rot   = auto_functionalized(rotary_embedding, query=parts[0], key=parts[1], ...)
t1    = slice_scatter(qkv, rot[1], 1, 0, q_size)
t2    = slice_scatter(t1,  rot[2], 1, q_size, q_size + kv_size)
<q, k and v are read again from t2>
```

When the re-read from `t2` is written as `split_with_sizes` + indexing, the
passes `SplitCoalescingPass`, `ScatterSplitReplacementPass` (in that order)
remove both `slice_scatter` operations and use `rot[1]`, `rot[2]` directly.
When the re-read is written as three adjacent `aten.slice` operations (one for
each of q, k, v, as newer PyTorch produces), both `slice_scatter` operations
stay in the final graph. Again the numbers are right; only the optimisation is
lost.

**Problem 3: wrong results for two splits of the same tensor along different dimensions.**
Take an 8x8 tensor `x` and a graph that returns the parts of
`split_with_sizes(x, [4, 4], 0)` and of `split_with_sizes(x, [4, 4], 1)`.
After `SplitCoalescingPass` has run on this graph, the graph returns parts of
the wrong shape (for example 4x8 where 8x4 is expected). The pass must not
change what the graph computes.

## What is required

1. With the pass orders given above, form B must end up as well optimised as
   form A: the fused QK-norm + RoPE operation is in the final graph and the
   separate rotary-embedding call is gone (problem 1); no `slice_scatter` is
   left (problem 2). The compiled module's outputs must agree with the
   unoptimised module.
2. Everything that works today must keep working: form A, and the case where
   the same split is repeated several times on one tensor (identical splits
   of one tensor along the same dimension are still merged into one).
3. No pass may change what a graph computes. In particular, after
   `SplitCoalescingPass` runs on a graph made of slices or splits of one
   tensor, executing the graph must return exactly the same tensors as before.
   This must hold for any set of slices, including ones that overlap, leave
   part of the dimension uncovered, repeat, use a step other than 1, lie along
   different dimensions, or take another slice as their input.
4. Do not solve this by disabling a pass or a fusion, by changing the tests'
   pass order, or by changing configuration defaults. Keep the public names and
   constructors of the existing passes.

## How your work is checked

Hidden tests build small synthetic modules and graphs (no model weights are
downloaded) and

- compile the modules from problems 1 and 2 on one GPU with the pass orders
  above, compare the outputs with the unoptimised module, and count the
  relevant operations in the final graph;
- apply `SplitCoalescingPass` directly to hand-built `torch.fx` graphs whose
  nodes carry shape information in `node.meta["val"]`, execute each graph
  before and after, and require identical results.

The tests do not look at how the final graph was reached, only at the
properties listed under "What is required".

## Environment

PyTorch is pinned to 2.13.0. This version does not itself produce the
"re-read as slices" graph of problem 2 from a model that calls `split`; to
study it you have to build or rewrite a graph into that shape yourself.
The repository's helper `tests/compile/backend.py` (`TestBackend`) runs a list
of passes inside the compiler and keeps the graphs before and after them;
`tests/compile/passes/` contains examples of its use. Run Python with the
checkout on `PYTHONPATH`.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
