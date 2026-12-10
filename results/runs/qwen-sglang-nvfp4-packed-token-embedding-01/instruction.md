# Serve a 4-bit packed token embedding table without unpacking it

## Repository

SGLang (Python source under `python/sglang`). The work is in the code that
handles checkpoints quantized with NVIDIA ModelOpt:
`python/sglang/srt/layers/quantization/modelopt_quant.py`.

## Background

A ModelOpt "mixed precision" checkpoint stores different layers in different
number formats. Its description lists, per layer name, which format that layer
uses (the `quantized_layers` map; each entry has a `quant_algo` and, for 4-bit
layers, a `group_size`). SGLang reads this into `ModelOptMixedPrecisionConfig`,
and every layer asks that config which "quantization method" object it should
use (`get_quant_method(layer, prefix)`).

Today this works for linear layers and a few others. It does not work when the
checkpoint also stores the **token embedding table** (the
`VocabParallelEmbedding` layer) in the 4-bit format called NVFP4: the config
gives the embedding layer no method, so the layer creates an ordinary
full-precision table and the checkpoint's packed bytes cannot be loaded into it.

## The NVFP4 storage format (for an embedding table)

For a table with `rows` rows and `hidden` values per row, the checkpoint holds
three tensors:

| Name | Type | Shape | Meaning |
|---|---|---|---|
| `weight` | unsigned 8-bit integer | `[rows, hidden / 2]` | Two 4-bit codes per byte. The low 4 bits are the value at the even position, the high 4 bits are the value at the following odd position. |
| `weight_scale` | 8-bit float (`torch.float8_e4m3fn`) | `[rows, hidden / group_size]` | One scale for each run of `group_size` consecutive values in a row. |
| `weight_scale_2` | 32-bit float | a single number (stored in the checkpoint as a 0-dimensional tensor) | One scale for the whole table. |

A 4-bit code is a tiny floating-point number: the top bit is the sign
(1 = negative) and the low 3 bits select a magnitude from
`0, 0.5, 1, 1.5, 2, 3, 4, 6` (in that order, code 0 to 7).

The real value at row `r`, position `c` is

```
code_value(r, c) * weight_scale[r, c // group_size] * weight_scale_2
```

`group_size` is 16 in the checkpoints that exist today, but must be taken from
the configuration, not hard-coded.

## What to build

1. A new quantization method class named **`ModelOptNvFp4EmbeddingMethod`** in
   `modelopt_quant.py`, following the same interface as the other method
   classes in that file.

   - It is constructed with one argument, a `ModelOptFp4Config` (which carries
     `group_size`).
   - `create_weights(layer, input_size_per_partition, output_partition_sizes,
     input_size, output_size, params_dtype, **extra_weight_attrs)` registers
     the three parameters above on `layer`, under exactly the names `weight`,
     `weight_scale` and `weight_scale_2`, with the types and shapes in the
     table (`hidden` is `input_size_per_partition`, `rows` is the sum of
     `output_partition_sizes`; `weight_scale_2` holds exactly one element).
     It must work both when a `weight_loader` is passed in
     `extra_weight_attrs` (as `VocabParallelEmbedding` does) and when none is
     passed. Each parameter must be loadable from the checkpoint tensor
     described above through the parameter's `weight_loader`, including the
     0-dimensional `weight_scale_2`.
   - If `hidden` is not a multiple of the group size, `create_weights` raises
     `ValueError` with a message that contains `divisible by <group size>`
     (for example `divisible by 16`).
   - `embedding(layer, input_)` takes an integer tensor of token ids of any
     shape and returns a tensor of shape `input_.shape + (hidden,)` holding the
     real values of the selected rows, in the `params_dtype` that was given to
     `create_weights` (for example `torch.bfloat16`).
   - `embedding` must work on a layer as soon as `create_weights` has run and
     the three parameters have been filled in. It must not depend on
     `process_weights_after_loading` having been called (that method should
     still exist and be safe to call).

2. Make `ModelOptMixedPrecisionConfig.get_quant_method` return this method for
   a `VocabParallelEmbedding` layer whose name is marked `NVFP4` in
   `quantized_layers`.

   - An embedding layer that is not listed, or that the checkpoint excludes
     from quantization, must keep behaving as it does now (ordinary
     full-precision table).
   - The output head (`ParallelLMHead`, a subclass of
     `VocabParallelEmbedding`) must keep getting the same method it gets now.
     It must never be given the new embedding method.

## Required results

- **Numerical result.** Compute in 32-bit float and convert to the output
  type at the end. The result must equal a straightforward element-by-element
  decode of the format above. The check compares against such a reference
  with zero tolerance; it uses table scales that are powers of two, so the
  exact product always fits in the output type and the order of the two
  multiplications does not matter.
- **The table stays packed.** The whole point of the format is memory: about
  4.5 bits per value instead of 16. The layer must keep the table in the
  packed form (the `weight` parameter stays unsigned 8-bit with shape
  `[rows, hidden / 2]`), and a lookup must decode only the rows that were
  asked for. Converting the whole table to 16-bit or 32-bit floats, at load
  time or on first use, is not acceptable, and neither is keeping any other
  full-size copy on the layer.
- Works on CPU. It should also work unchanged on a GPU (keep any constant
  tensors the lookup needs on the layer so they move with it).

## Constraints

- Do not change the behaviour of other formats or other layer types.
- No new dependencies.
- Hidden tests will import `ModelOptNvFp4EmbeddingMethod`, `ModelOptFp4Config`
  and `ModelOptMixedPrecisionConfig` from
  `sglang.srt.layers.quantization.modelopt_quant` and
  `VocabParallelEmbedding` / `ParallelLMHead` from
  `sglang.srt.layers.vocab_parallel_embedding`. They use small random tables
  and run on CPU in a few seconds; no model download is involved.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
