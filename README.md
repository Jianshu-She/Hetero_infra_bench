# Hetero Infra Bench (demo)

Can an AI coding agent do real AI-infrastructure engineering?

This repository is a **working demo** of a benchmark that tests this. It holds six tasks, one for each
layer of an AI serving system. Every task was cut from a change that the vLLM or SGLang project reviewed
and merged. Every task runs in its own container image and is scored by a check the agent cannot see.

The goal is a benchmark that covers heterogeneous hardware (accelerators from several vendors, not one).
This demo settles the task format and the scoring flow first: its six tasks run on CPU or on one NVIDIA GPU.

Status: demo. Six tasks, one agent tried on them.

## Result at a glance

Agent: [OpenCode](https://github.com/sst/opencode) v2.5.1 driving Qwen3.8-27B (served locally). The table shows the first attempt on each task.

| Layer | Task | Kind of work | Agent result | Wall time |
|---|---|---|---|---|
| Inference serving | [vllm-kimi-k3-streaming-tool-arguments](tasks/serving/vllm-kimi-k3-streaming-tool-arguments) | implement | **solved** (99 of 99 tests) | 53 min |
| Communication and storage | [vllm-rpc-stale-worker-replies](tasks/comm_storage/vllm-rpc-stale-worker-replies) | debug | **not solved** (9 of 11 tests) | 74 min |
| Runtime | [vllm-multi-lora-cpu-backend](tasks/runtime/vllm-multi-lora-cpu-backend) | port | **solved** | 90 min (time limit) |
| Precision and compression | [sglang-nvfp4-packed-token-embedding](tasks/precision/sglang-nvfp4-packed-token-embedding) | implement | **solved** (6 of 6 tests) | 37 min |
| Compiler | [vllm-sliced-qkv-fusion-fallback](tasks/compiler/vllm-sliced-qkv-fusion-fallback) | debug | **solved** (42 of 42 tests) | 90 min (time limit) |
| Operator | [sglang-logit-bias-stage-speedup](tasks/operator/sglang-logit-bias-stage-speedup) | optimize | **solved** (correct, and 2.4x faster as required) | 90 min (time limit) |

5 of 6 solved on the first attempt. We then gave every task three more fresh attempts (120-minute limit):
16 of those 18 passed (communication task 2 of 3, compiler task 2 of 3, the other four 3 of 3).
Full numbers and all logs: [results/RESULTS.md](results/RESULTS.md).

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

## Images

Each task image is also packed in the standard Docker image format, so it can be used with Docker or
with Enroot. Such an image is a stack of layers (a layer is one compressed archive of files; a client
downloads each layer once and reuses it for every image that contains it). We use three:

| Layer | Content | Shared between tasks? | Download size |
|---|---|---|---|
| system | Debian, Python 3.12, git, ripgrep, C/C++ compiler | yes, the same file for all six tasks | 0.20 GB |
| env | `/opt/venv`, the Python packages the task needs | only when two tasks have the same package list; today all six differ | 3.5 to 4.2 GB |
| task | `/opt/task`, the repository at the base commit | no, one per task | 0.01 to 0.28 GB |

| Task | Image built here (`.sqsh`) | system | env | task |
|---|---|---|---|---|
| vllm-kimi-k3-streaming-tool-arguments | 9.85 GB | 0.20 GB | 4.20 GB | 0.11 GB |
| vllm-rpc-stale-worker-replies | 9.70 GB | 0.20 GB | 3.92 GB | 0.28 GB |
| vllm-multi-lora-cpu-backend | 7.49 GB | 0.20 GB | 3.46 GB | 0.01 GB |
| sglang-nvfp4-packed-token-embedding | 9.47 GB | 0.20 GB | 4.04 GB | 0.05 GB |
| vllm-sliced-qkv-fusion-fallback | 9.54 GB | 0.20 GB | 3.89 GB | 0.09 GB |
| sglang-logit-bias-stage-speedup | 10.61 GB | 0.20 GB | 4.09 GB | 0.13 GB |
| all six | 56.7 GB | 24.5 GB in total (13 layers: 1 system, 6 env, 6 task) | | |

Most of the saving comes from compression. Sharing saves about 1 GB, because the env layer is nearly all
of each image and every task pins a different version of its project, so no two env layers are equal.

**Status: pushed on 2026-12-12, still private.** All six images are at
`ghcr.io/jianshu-she/hetero-infra-bench/<task_id>:v1`; for each one the digest on ghcr.io equals the
digest in the local registry it was copied from. A new package on ghcr.io is private until its
visibility is set to public on its GitHub settings page, so until that is done the pull commands below
need a login (`docker login ghcr.io`, or for Enroot an entry for ghcr.io in `~/.config/enroot/.credentials`).

What was checked: an earlier packing of the same six images with the same script was imported back
with Enroot from a local registry, and in each the starting code scored 0 and the reference patch
scored 1. The pushed images are a second packing from the same `.sqsh` files; they have not been
imported and scored again.

Pull:

```bash
# Docker: a shell in the repository, with the Python environment first on PATH (add --gpus all for GPU tasks)
docker run --rm -it ghcr.io/jianshu-she/hetero-infra-bench/sglang-nvfp4-packed-token-embedding:v1

# Enroot: put the image where the harness looks for it, then skip the "Build the image" step
enroot import -o .run/images/sglang-nvfp4-packed-token-embedding.sqsh \
  "docker://ghcr.io#jianshu-she/hetero-infra-bench/sglang-nvfp4-packed-token-embedding:v1"
```

Rebuild and publish (needs [crane](https://github.com/google/go-containerregistry), a tool that
uploads image layers without Docker):

```bash
crane registry serve --address 127.0.0.1:5077 --disk .run/registry &      # a local test registry
bash harness/build_image.sh <task_dir>                                    # once per task
bash harness/pack_image.sh  <task_dir> 127.0.0.1:5077/hetero-infra-bench  # once per task
GHCR_TOKEN=<token with write:packages> bash harness/push_images.sh        # local registry -> ghcr.io
```

`pack_image.sh` makes the system layer from the first task it packs and reuses that file for all later
ones, so pack a task whose image has the compiler first (any image built by the current
`build_image.sh`; the script refuses otherwise). Compiled files (`*.so`) in the repository that are
exact copies of files in `/opt/venv` are replaced by links to them, so they are stored once.

## Repository layout

| Path | Content |
|---|---|
| `tasks/` | the six task folders |
| `harness/` | scripts that build images, run the agent and score |
| `results/` | everything recorded from our runs: the exact prompt, every agent step, the patch, the scoring log |
| `docs/TASK_SPEC.md` | what the benchmark selects and why, the six layers, the four kinds of work, the rules a task must pass |
| `docs/COMPARISON.md` | comparison with existing infrastructure benchmarks |
| `docs/candidates/` | 102 candidate source PRs for the inference serving and runtime layers (not yet validated) |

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
