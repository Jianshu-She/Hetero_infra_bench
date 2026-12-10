# Infra benchmark: mission, task definitions, and task package format

Status: draft, 2026-12-09. Hardware-independent on purpose: which chips each task runs on is decided later.

## Mission statement

We test whether an AI coding agent can do real AI-infrastructure engineering across the whole system stack, not
only inside a single compute function, and produce a result that is both correct and fast.

We select tasks from six layers of an AI serving system (operator, compiler, precision and compression, runtime,
communication and storage, inference serving) and four kinds of work (implement, port, optimize, debug). Every task
and its reference solution comes from real engineering history: a change that the project reviewed and merged. Every task has an automatic check that the agent cannot see.

We leave out tasks that can be solved by trying parameter values, tasks that cannot be checked automatically, and
tasks whose reference solution was never reviewed and merged by the project.

Existing benchmarks do not cover this need. Almost all of them measure one layer (the single compute function) on
one chip, so they say little about the rest of the stack, where most engineering work happens; the few that go
above that layer are small, hand-picked, or score mostly configuration tuning; and their scores are tied to the
machine they were calibrated on.

## Layers

A task belongs to the layer where most of its code change lands. A task that crosses layers names one primary
layer and one secondary layer.

| Layer | Definition | In scope | Not in this layer |
|---|---|---|---|
| Operator | The implementation of one compute function that runs on the accelerator. | Writing, fixing or speeding up one function such as matrix multiply, attention, normalization, sampling. | Changing the tool that generates such functions (Compiler). Deciding when and with what inputs the function is called (Runtime). |
| Compiler | The software that turns a model's computation into code the hardware executes. | Supporting a new operation, fixing wrong output after translation, graph rewrites and fusion, reducing compile or dispatch overhead. | Hand-writing one function (Operator). |
| Precision and compression | How weights and intermediate values are represented as numbers. | Supporting a number format (for example 8-bit or 4-bit), quantizing while loading, keeping accuracy after compression. | A speed-only change to a function that happens to use a low-precision format (Operator). |
| Runtime | Execution management inside one process, above single functions. | Memory allocation, batching, caches, scheduling of work inside the engine, placing work on several devices owned by the same process. | Anything between processes or machines (Communication and storage). Request-level behaviour (Inference serving). |
| Communication and storage | Moving data between processes, devices or machines, and reading or writing it. | Synchronizing data across devices, transferring caches between servers, loading and saving model weights. | In-process memory management (Runtime). |
| Inference serving | Request-level behaviour of a model offered as a service. | Request handling and protocol, routing across replicas, streaming, meeting throughput and latency targets. | Per-step execution inside the engine (Runtime). |

Out of scope for now: training systems, cluster scheduling, build and deployment, data pipelines.

## Kinds of work

| Kind | What the agent is given | Passes when |
|---|---|---|
| Implement | A missing capability and a description of how it must behave. | All hidden tests pass; if the task states a speed requirement, it is met. |
| Port | An implementation that works in one environment (platform, backend or device). | It gives the same results in the target environment and meets the stated speed requirement. |
| Optimize | A system that already runs correctly. | Results are unchanged and speed or resource use is at least as good as the reference solution. |
| Debug | A faulty state and a description of the symptom (wrong result, crash, hang, slowdown, or silent use of a slow fallback path). | A hidden test that fails before the fix passes after it, and the fix does not work by switching the feature off. |

## Size

| Size | Meaning |
|---|---|
| Single point | The reference solution changes one function or one file. |
| Multi-file | The reference solution changes one module, several files. |
| End to end | No limit on what may change; scored on the behaviour of the whole system. |

## Admission rules (every task)

1. The reference solution is a change that a person submitted and the project reviewed and merged. Being merged
   is the evidence that it is correct. A change written with AI assistance is accepted; `task.toml` records
   whether assistance was declared (`ai_assisted`: `declared`, `not declared`). A change submitted by a bot
   account with no human review is not accepted.
2. The starting code is the repository just before that change.
3. An automatic check exists that fails on the starting code and passes on the reference solution.
4. The task cannot be solved by trying parameter values or by switching a feature off.
5. The instruction describes the problem and the required behaviour, never the solution, and does not name the
   source change.

## Task package format

```
tasks/<layer>/<task_id>/
  task.toml              facts about the task (see below)
  instruction.md         everything the agent is told; nothing else is shown to it
  environment/           how to recreate the starting state: setup.sh (and a Dockerfile if one was written)
  tests/                 the hidden check: test files and run_tests.sh (exit 0 = pass)
  solution/reference.patch   the human-written change, test files removed
  VALIDATION.md          what was actually run, the result before and after, and what was not verified
```

`task.toml` fields: `id`, `layer`, `secondary_layer` (optional), `kind`, `size`, `source_repo`, `source_change`
(URL), `ai_assisted` (`declared` or `not declared`, and how this was checked), `base_commit`, `fix_commit`, `hardware_required`
(`cpu`, `one accelerator`, `several accelerators`), `check` (`tests`, `tests and timing`), `validated`
(`yes`, `partly`, `no`).
