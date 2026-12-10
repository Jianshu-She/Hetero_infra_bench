# How our benchmark compares with existing work

Status: draft, 2026-12-09. Built from the literature review done for this project; no new research was done for
this page. See "Notes on sources" at the end for what was and was not checked.

## What our benchmark is for

We test whether an AI coding agent can do real AI-infrastructure engineering across the whole system stack, not
only inside a single compute function, and produce a result that is both correct and fast. Tasks come from six
layers (operator, compiler, precision and compression, runtime, communication and storage, inference serving) and
four kinds of work (implement, port, optimize, debug). Every task and its reference solution is a change that a
real project reviewed and merged, and every task has an automatic check the agent cannot see. The columns below
follow those claims: which layers, which kinds of work, where tasks and reference solutions come from, how
correctness is checked, and what hardware the scores depend on.

## Main comparison

"Reference solution" means the answer a task is scored against. "Calibrated on" means the hardware on which the
published scores or pass lines were measured.

| Benchmark | Tasks | Layers covered | Kinds of work | Where tasks come from | Reference solution | How correctness is checked | Calibrated on | Public |
|---|---|---|---|---|---|---|---|---|
| **Ours (planned, in progress)** | 6 demo tasks built, 5 validated so far | All six | Implement, port, optimize, debug | Merged changes in vLLM and SGLang | The merged change itself | Hidden tests that fail before and pass after; cheat attempts tried; timing for optimize tasks | One machine so far (NVIDIA H200); hardware not yet decided | Not released yet |
| KernelBench | 250 | Operator | Optimize | Hand-picked, script- and model-generated | Plain PyTorch code (also the baseline) | 5 random inputs, loose tolerance | NVIDIA L40S | Yes |
| FlashInfer-Bench | 41 function definitions, about 1,600 input sets | Operator | Implement, optimize | Calls recorded from a running SGLang server | Plain PyTorch code; production functions as speed baseline | Tolerance; share-of-elements for low precision; distribution test for sampling | NVIDIA B200 | Yes |
| SOL-ExecBench | 235 | Operator | Optimize | Sub-computations extracted by a model from 124 models | Plain PyTorch code; speed baseline not released | Several seeded trials, tolerance set per number type | NVIDIA B200 | Code yes; data under an NVIDIA licence |
| PTXBench | 5 main tasks | Operator | Implement | Hand-picked | Vendor libraries | Tolerance, plus proof the required instruction ran | NVIDIA H100, B200 | Yes |
| AgentKernelArena | 196 | Operator | Optimize, port | Community functions, vLLM functions, AMD's own set | Existing functions, or model-written and reviewed | Match reference on shown and unseen input sizes | AMD MI300X | Yes |
| KernelGenBench | 210 (110 on six chips) | Operator | Implement | Most-used operations in 2,907 open models, vLLM, vendor library | Each chip's built-in operation | Test suite, all cases must pass | NVIDIA A100 and five other chips | Yes |
| FastKernels | 384 | Operator (checked inside the full model) | Optimize | Broken down from 47 model designs | Functions shipped by vLLM, SGLang, diffusers | Whole model must still be correct | NVIDIA B200 | Yes |
| Atrex-Bench | 30 operations, 440 input sizes | Operator | Implement | Production records from a large fleet | PyTorch code checked against the production function | 5 seeds, tolerance | An unnamed non-NVIDIA chip | Yes |
| InferenceBench | 4 scenarios | Inference serving (whole system) | Optimize | Hand-designed | None; compared with baselines | Accuracy at least 95% of baseline; model-based review | One NVIDIA H100 | Yes |
| VibeServe | 7 scenarios | Inference serving (whole system) | Implement, optimize | Hand-picked | None; best existing engine as baseline | Output match against a slow trusted version | H100, L4, 4x AMD MI300A, Mac | System code yes; scenarios unclear |
| ServerBench | 3 deployments | Inference serving (whole system) | Optimize | Recorded agent sessions as load | None; vLLM and SGLang as baselines | Accuracy checks on held-out seeds | NVIDIA L40S | Yes |
| RSIBench-Infra | 20 | Inference serving (whole system); other: training | Optimize | Official setup recipes | None; baseline plus a computed upper bound | Accuracy on a small question set or reference outputs; model-based review | NVIDIA H20, Huawei Ascend | 5 of 20 |
| AscendInfraBench | 24 | Inference serving (whole system); other: training | Optimize, implement | Hand-written task contracts | Not stated | Output tokens, loss and gradient values against reference runs | Huawei Ascend 910B | Not yet |
| Φ-Bench (StepFun) | 85 | Operator, inference serving; a few in other layers; other: training | Implement, optimize | Rolled-back merged changes, removed code, expert-built | Merged change, removed code, or expert solution | Unit tests; timing against the reference | One NVIDIA H20 | Yes |
| ISO-Bench | 54 | Not established | Optimize | Merged speed-up changes in vLLM and SGLang | The merged change | Not established | Not established | Not established |
| SWE-fficiency | 498 | None (general Python libraries) | Optimize | Merged changes in 9 Python libraries | The merged change | Project tests must still pass | Cloud CPU machine, fixed cores | Yes |
| GSO | 102 | None (general software) | Optimize | Speed-up commits in 10 codebases | The human commit | Correct, and at least 95% of the human speed-up | Cloud CPU machine | Yes |
| MLOps-Bench | 212 | Not established | Implement, debug (no speed) | 31 public ML projects | Not established | Tests that fail before and pass after | Not stated | Not established |

## Layer coverage

Legend: **yes** = the benchmark has a clear set of tasks in this layer; **few** = a small number, or tasks that
touch the layer only as part of something else; **?** = not established in our review; blank = none found.
"Whole system" marks benchmarks whose tasks are scored on the behaviour of an entire serving system, with no
restriction on which layer the agent changes.

| Benchmark | Operator | Compiler | Precision and compression | Runtime | Communication and storage | Inference serving | Whole system |
|---|---|---|---|---|---|---|---|
| **Ours (planned)** | yes | yes | yes | yes | yes | yes | |
| KernelBench | yes | | | | | | |
| FlashInfer-Bench | yes | | | | | | |
| SOL-ExecBench | yes | | | | | | |
| PTXBench | yes | | | | | | |
| AgentKernelArena | yes | | | | | | |
| KernelGenBench | yes | | | | | | |
| FastKernels | yes | | | | | | |
| Atrex-Bench | yes | | | | | | |
| InferenceBench | | | | | | yes | yes |
| VibeServe | | | | | | yes | yes |
| ServerBench | | | | | | yes | yes |
| RSIBench-Infra | | | | | | yes | yes |
| AscendInfraBench | | | | | | yes | yes |
| Φ-Bench (StepFun) | yes | few | few | few | few | yes | few |
| ISO-Bench | ? | ? | ? | ? | ? | ? | |
| SWE-fficiency | | | | | | | |
| GSO | | | | | | | |
| MLOps-Bench | ? | ? | ? | ? | ? | ? | |

For "ours", each "yes" currently stands for one demo task per layer (the runtime one is not yet validated), plus
candidate changes counted in vLLM and SGLang; it is a plan, not a finished set.

## What we do differently

- **We cover the layers between the single function and the whole system.** Eight of the benchmarks above
  (KernelBench through Atrex-Bench) sit entirely in the operator layer. Five (InferenceBench, VibeServe,
  ServerBench, RSIBench-Infra, AscendInfraBench) score a whole serving system. Only Φ-Bench has tasks in the
  compiler, precision, runtime and communication layers, and there they are a minority.
- **Our tasks include implementing, porting and debugging, not only speeding things up.** Most rows list
  "optimize" alone or with one other kind. In the vLLM and SGLang history we counted, changes that add a capability
  or fix a fault far outnumber speed-up changes, so a benchmark of speed-ups alone leaves out most of the real work.
- **Every reference solution is a change the project merged.** KernelBench and SOL-ExecBench score against plain
  PyTorch code, AgentKernelArena partly against model-written code, and the whole-system benchmarks have no
  reference solution at all, only baselines. Like SWE-fficiency, GSO, ISO-Bench and part of Φ-Bench, we use the
  merged change, which gives a known-good answer and a realistic level of difficulty.
- **Configuration tuning is ruled out by the admission rules.** InferenceBench found that 93.9% of runs shipped
  vLLM with changed settings and that plain parameter search beat every agent; RSIBench-Infra reports that many
  gains came from launch settings. Our tasks must not be solvable by trying parameter values.
- **Each task's check is tested against cheating before the task is accepted.** For four of the five validated
  demos we wrote shortcut solutions (switching a feature off, caching results, unpacking a compressed table) and
  confirmed the check rejects them; in two demos the tests that came with the merged change had to be rewritten
  because they would have rejected a different but correct solution. SOL-ExecBench does comparable work for
  operator tasks; most others in the table do not report it.
- **Most of our checks do not depend on a particular chip.** Three of the five validated demos run on CPU only
  and give a pass or fail that does not change with hardware. Only the optimize tasks need a pass line measured on
  a given machine, which is the situation every speed benchmark in the table is in.

## Closest overlaps

- **Φ-Bench (StepFun)** is the nearest. It also turns merged changes into tasks, also draws on vLLM, and its nine
  domains overlap our six layers. What remains different: 55 of its 85 tasks are completions of a single removed
  function; its tasks outside the kernel and training domains are few (for example 6 in compression, 7 in
  input/output); and its speed tasks give no credit for merely matching the reference. What is not different: the
  basic method (roll back a merged change, hide tests, score in a container) is the same, and it is already public
  with 85 tasks while we have 6 demos.
- **ISO-Bench** mines merged speed-up changes from the same two projects we use, vLLM and SGLang. We only know its
  size (54 tasks) and source; it was not read in our review. It is limited to speed-ups as far as we know, but it
  must be read before we claim anything stronger.
- **RSIBench-Infra and AscendInfraBench** are the nearest for work on a whole serving stack. They differ in kind:
  a few large open-ended tasks scored on overall throughput, with no per-layer tasks and no merged reference
  solution. They also cover training, which we have left out for now.
- **MLOps-Bench** uses the same "fails before, passes after" test method on public ML projects, without any speed
  measurement. We know it only from its abstract.

## Open weaknesses of our plan

- **The source changes are public.** Every task comes from a merged change on GitHub, so newer models may have
  seen the answer in training. Running without network access prevents looking it up during a run, but not prior
  exposure. Preferring recent changes helps only partly.
- **Very few tasks exist, and none has yet been solved by an agent end to end.** Six demos are built and five
  are validated in the sense that the check fails on the starting code and passes on the merged change. The full
  run (agent works in one container, its change is scored in another) is being tried on the first task now.
- **The tests that come with a merged change often cannot be used as they are.** In four of the five validated
  demos they had to be rewritten or extended, because they were too strict (tied to the author's exact structure)
  or too loose (a lazy solution passed). This is the main cost per task and it needs human judgement.
- **Everything so far ran on one machine, and only two projects feed the task pool.** Speed pass lines are
  specific to that machine; a claim about other chips has not been tested. The compiler layer is thin in vLLM and
  SGLang (a few hundred candidates, under half of them truly compiler work in the sample read) and will need other
  sources.
- **Layer boundaries are not yet sharp.** Building the demos showed real changes that sit between two layers
  (for example messaging between an engine and its worker processes), so two people could label the same task
  differently until the definitions are tightened.

## Notes on sources

- All figures for other benchmarks come from the research reports written for this project, which read papers and
  repositories through automated tools. They should be spot-checked against the papers before being quoted
  outside the team.
- Read in more depth (paper text, and often the repository): KernelBench, FlashInfer-Bench, SOL-ExecBench,
  PTXBench, InferenceBench, VibeServe, RSIBench-Infra, Φ-Bench, AgentKernelArena, KernelGenBench, Atrex-Bench,
  AscendInfraBench. Long papers were read only in part.
- Known from a summary or abstract page only: ServerBench, FastKernels, MLOps-Bench. ISO-Bench is known only by
  its size and source; its cells say "not established" for that reason.
- "Public" for SWE-fficiency, KernelGenBench, FastKernels, Atrex-Bench and ServerBench means a public repository
  was reported; licences were not checked for all of them.
- For Φ-Bench, the per-layer marks follow the task counts per domain in its paper (kernel 28, training 19,
  inference and serving 11, input/output 7, compression 6, others 14). Its compiler and runtime tasks are topics
  inside other domains and were not counted separately, so "few" there is an inference.
- SOL-ExecBench and Φ-Bench include functions for low-precision number formats. By our definitions a speed-only
  change to such a function belongs to the operator layer, so SOL-ExecBench is not marked under precision.
- AgentKernelArena's repository has changed since its paper (new task folders, including end-to-end workloads,
  and a different chip); the row describes the paper.
- For our own row: the demo counts and validation results are from this project's `tasks/` folder as of
  2026-12-09; the candidate counts in vLLM and SGLang come from automatic sorting by title and file path and are
  rough.
