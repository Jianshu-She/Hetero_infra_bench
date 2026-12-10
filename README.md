# Hetero Infra Bench (demo)

Can an AI coding agent do real AI-infrastructure engineering?

This repository is a **working demo** of a benchmark that tests this. It holds six tasks, one for each
layer of an AI serving system. Every task was cut from a change that the vLLM or SGLang project reviewed
and merged. Every task runs in its own container image and is scored by a check the agent cannot see.

The goal is a benchmark that covers heterogeneous hardware (accelerators from several vendors, not one).
This demo settles the task format and the scoring flow first: its six tasks run on CPU or on one NVIDIA GPU.

Status: demo. Six tasks, one agent tried on them, one attempt per task.

## Result at a glance

Agent: [OpenCode](https://github.com/sst/opencode) v2.5.1 driving Qwen3.8-27B (served locally). One attempt per task.

| Layer | Task | Kind of work | Agent result | Wall time |
|---|---|---|---|---|
| Inference serving | [vllm-kimi-k3-streaming-tool-arguments](tasks/serving/vllm-kimi-k3-streaming-tool-arguments) | implement | **solved** (99 of 99 tests) | 53 min |
| Communication and storage | [vllm-rpc-stale-worker-replies](tasks/comm_storage/vllm-rpc-stale-worker-replies) | debug | **not solved** (9 of 11 tests) | 74 min |
| Runtime | [vllm-multi-lora-cpu-backend](tasks/runtime/vllm-multi-lora-cpu-backend) | port | **solved** | 90 min (time limit) |
| Precision and compression | [sglang-nvfp4-packed-token-embedding](tasks/precision/sglang-nvfp4-packed-token-embedding) | implement | **solved** (6 of 6 tests) | 37 min |
| Compiler | [vllm-sliced-qkv-fusion-fallback](tasks/compiler/vllm-sliced-qkv-fusion-fallback) | debug | **solved** (42 of 42 tests) | 90 min (time limit) |
| Operator | [sglang-logit-bias-stage-speedup](tasks/operator/sglang-logit-bias-stage-speedup) | optimize | **solved** (correct, and 2.4x faster as required) | 90 min (time limit) |

5 of 6 solved. Full numbers and all logs: [results/RESULTS.md](results/RESULTS.md).

For every task we also confirmed, inside its image, that the unchanged starting code scores 0 and the
reference patch scores 1.

## How one task runs

```
 task folder                       container A (agent works here)          container B (fresh, scoring only)
 ┌──────────────────────┐          ┌──────────────────────────────┐        ┌──────────────────────────────┐
 │ instruction.md ──────┼────────▶ │ repository at the commit     │        │ same image, untouched copy   │
 │ environment/         │  image   │ just before the real fix     │        │ of the repository            │
 │ tests/     (hidden)  │          │ + Python environment         │ patch  │ + the agent's patch          │
 │ solution/  (hidden)  │          │ agent reads, edits, runs     │ ─────▶ │ + hidden tests               │
 └──────────────────────┘          └──────────────────────────────┘        │ exit code 0 → reward 1       │
                                                                           └──────────────────────────────┘
```

1. **Build the image.** It holds the project source at the commit just before the real fix, and a Python
   environment. The project's git history is removed, so the fix is not inside the image.
2. **The agent works in container A.** It gets `instruction.md` and nothing else from the task folder.
3. **Only the agent's source change is taken out**, as one patch file. Edits under the repository's
   `tests/` folder are dropped.
4. **Scoring happens in container B**, a new container the agent never touched. The patch is applied to a
   clean copy, the hidden tests are mounted, and `tests/run_tests.sh` runs. Exit code 0 gives reward 1,
   anything else gives 0.

For an "optimize" task the hidden check has two parts: the result must still be correct, and the code
must be faster than the starting code by a stated factor, measured on the same machine in the same run.

## What is in a task folder

```
tasks/<layer>/<task_id>/
  task.toml              layer, kind of work, source pull request, base commit, hardware needed
  instruction.md         the only text the agent sees
  environment/
    image.env            what the image builder needs (repository, commit, packages, GPU or not)
    setup.sh             the same environment without a container
  tests/                 hidden check; run_tests.sh exits 0 on success
  solution/
    reference.patch      the change the project merged
  VALIDATION.md          how the task was checked, with pasted output
```

## Run it yourself

Needs: Linux, [Enroot](https://github.com/NVIDIA/enroot) (a container runtime that needs no root
access), network access at image build time, about 10 GB of disk per task image. The compiler and operator
tasks need one NVIDIA GPU.

```bash
# 1. Serve a model with an OpenAI-compatible API on 127.0.0.1:8327 under the name "qwen3.8-27b".
#    What we used: results/model_server/serve.sh. To use another model, edit harness/opencode.json.

# 2. Get the OpenCode binary and point to its folder.
export OPENCODE_BIN_DIR=/path/to/folder/with/opencode

# 3. One task, start to finish: build image, check it, run the agent, score.
bash harness/run_task.sh tasks/precision/sglang-nvfp4-packed-token-embedding my-run-01
```

The same steps one by one:

| Step | Command |
|---|---|
| Build the image | `bash harness/build_image.sh <task_dir>` |
| Check: starting code must score 0 | `bash harness/score.sh <task_dir> check-base /dev/null` |
| Check: reference patch must score 1 | `bash harness/score.sh <task_dir> check-ref <task_dir>/solution/reference.patch` |
| Start the agent's container | `bash harness/start_workspace.sh <task_id> <run_id>` |
| Run the agent | `bash harness/run_opencode.sh <task_dir> <run_id> [time_limit_seconds]` |
| Take out the agent's change | `bash harness/collect_patch.sh <run_id>` |
| Score it | `bash harness/score.sh <task_dir> <run_id>` |

Images, containers and run folders go to `.run/` in this repository, or to `$RUN_ROOT` if you set it.

## Repository layout

| Path | Content |
|---|---|
| `tasks/` | the six task folders |
| `harness/` | scripts that build images, run the agent and score |
| `results/` | everything recorded from our runs: the exact prompt, every agent step, the patch, the scoring log |
| `docs/TASK_SPEC.md` | what the benchmark selects and why, the six layers, the four kinds of work, the rules a task must pass |
| `docs/COMPARISON.md` | comparison with existing infrastructure benchmarks |

## Known limits of this demo

- **One hardware family so far.** No task here targets a non-NVIDIA accelerator yet.
- **Small.** Six tasks, one agent, one attempt each. The numbers show that the flow works; they do not
  rank any model.
- **Too easy so far.** Five of six were solved, so these tasks do not yet separate strong agents from weak ones.
- **One check is incomplete.** The runtime task's tests do not exercise about 150 lines of the reference
  change, so a partial solution can pass.
- **Speed is machine-dependent.** The operator task's speed threshold was set on one machine (NVIDIA H200).
- **No strict isolation.** The agent's container has network access, and GPU tasks can see every GPU.
  This was a deliberate choice for the demo.
- **Answers are in the repository.** `tests/` and `solution/` are stored next to each task so that others
  can study the format. A real release would keep them apart from what the agent can reach.

## Sources and licences

Task content is derived from [vllm-project/vllm](https://github.com/vllm-project/vllm) and
[sgl-project/sglang](https://github.com/sgl-project/sglang), both under the Apache 2.0 licence. Each
`task.toml` links to the pull request the task came from.
