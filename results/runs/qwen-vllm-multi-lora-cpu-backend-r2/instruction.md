# Make multi-LoRA serving work on vLLM's CPU backend

## Starting situation

You are working in a checkout of vLLM (an inference engine for large language
models) at `$WORK_DIR/vllm`. A Python environment with all dependencies is at
`$WORK_DIR/venv`. Run code from the checkout like this:

```
cd $WORK_DIR/vllm
PYTHONPATH=$PWD $WORK_DIR/venv/bin/python -m pytest tests/lora/test_layers.py -k linear_replicated
```

vLLM can serve several LoRA adapters on top of one base model at the same
time: every request in a batch may use a different adapter (or none), and the
engine applies the right adapter weights to the right tokens of the batch in
one pass. In this version of the code that feature works only on GPU
platforms (and one other accelerator). The batched LoRA arithmetic is written
as Triton GPU kernels under `vllm/lora/ops/`, and the component that maps
"which token uses which adapter" onto those kernels (called the *punica
wrapper*, under `vllm/lora/punica_wrapper/`) only has GPU implementations.

On the CPU backend the feature is missing:

- `vllm.lora.punica_wrapper.get_punica_wrapper(...)` raises
  `NotImplementedError` when the current platform is the CPU platform, so no
  LoRA-enabled layer (`vllm/lora/layers.py`) and no LoRA model manager
  (`vllm/lora/models.py`) can be used;
- the CPU executor, CPU worker and CPU model runner (`vllm/executor/cpu_executor.py`,
  `vllm/worker/cpu_worker.py`, `vllm/worker/cpu_model_runner.py`) refuse or
  ignore LoRA: the executor asserts that no LoRA configuration is set, the
  worker reports adapters as unsupported, and the model runner never loads or
  activates adapters for a batch.

## Target environment

The CPU backend: vLLM's current platform is `vllm.platforms.cpu.CpuPlatform`,
all tensors live on the `cpu` device, and no GPU and no Triton may be used.

The environment on this machine is a CUDA build, and vLLM detects its platform
from what is installed, so by default it will report the CUDA platform even if
you hide the GPUs. To try your work in the target environment, hide the GPUs
and select the CPU platform before any other vLLM code runs:

```python
# run with CUDA_VISIBLE_DEVICES=""
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform
vllm.platforms._current_platform = CpuPlatform()
```

The hidden check does exactly this. A full CPU build of vLLM is not available
here, so you cannot start a complete CPU server on this machine; work at the
level of the LoRA layers, the LoRA manager and the CPU worker code.

## Required behaviour

1. On the CPU platform, `get_punica_wrapper(max_num_batched_tokens,
   max_batches, device)` must return a working wrapper (a subclass of
   `PunicaWrapperBase` that is not the GPU wrapper) instead of raising. It must
   support everything the existing LoRA layers ask of a wrapper, for both the
   prefill and the decode stage of a batch:
   embedding layers with LoRA (including adapters that add new vocabulary
   entries), linear layers with LoRA (replicated, row-parallel,
   column-parallel, and "packed" layers that hold several sub-layers with
   separate output slices, with and without a LoRA bias), and the LoRA
   adjustment of the output logits.
2. For any mix of adapters in a batch, including tokens that use no adapter,
   the result on CPU must be numerically the same as applying each request's
   adapter by hand (base layer output plus the scaled low-rank update), within
   the tolerances the existing tests in `tests/lora/` use. These are the same
   results the GPU implementation produces.
3. The LoRA model managers (`LoRAModelManager`, `LRUCacheLoRAModelManager`)
   must work with `device="cpu"`: adding, activating, deactivating, pinning
   and evicting adapters, and packed adapters.
4. The CPU worker stack must accept LoRA: a LoRA configuration must no longer
   be rejected, the CPU worker must support adding, removing, pinning and
   listing adapters, and the CPU model runner must load the adapters a batch
   needs and activate them for that batch, in the same way the GPU model
   runner does.
5. The GPU path must keep working unchanged.

You may reorganise the files under `vllm/lora/` if that helps. Do not solve the
task by using the GPU kernels on CPU, by skipping the LoRA update, or by
changing tests.

## How your work is checked

Hidden tests exercise the LoRA layers and the LoRA model managers with the CPU
platform selected and all GPUs hidden (items 1 to 3), and, where a GPU is
available, re-run the LoRA layer tests on one GPU (item 5). They use small layers with random weights and
download nothing. Item 4 is part of the task but cannot be executed end to end
on this machine.


---
Environment: the repository is the current directory (/workspace/repo). Use `python` and `pytest` from PATH; the repository source is already first on PYTHONPATH, so your edits take effect immediately. Do not reinstall the project. Where the task text mentions $WORK_DIR, it is /tmp/w ($WORK_DIR/<repository name> is this directory, $WORK_DIR/venv is the Python environment).
