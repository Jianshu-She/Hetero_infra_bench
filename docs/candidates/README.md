# Candidate source PRs: inference serving and runtime

102 merged pull requests from vLLM and SGLang that could become tasks for two layers. This is a list to
choose from, not a list of accepted tasks.

| | Inference serving | Runtime |
|---|---|---|
| vLLM | [23 candidates](vllm_serving.md) | [27 candidates](vllm_runtime.md) |
| SGLang | [25 candidates](sglang_serving.md) | [27 candidates](sglang_runtime.md) (24 ranked + 3 small extras) |
| Total | 48 | 54 |

Layer definitions used for the search:

- **Inference serving**: request handling and response delivery in a deployed inference service
  (streaming, routing requests across replicas, cancellation and client disconnects, protocol, timeouts, queueing).
- **Runtime**: management of model execution and resources within an inference engine
  (forming batches, scheduling decoding steps, managing the KV cache, preemption, memory accounting).

Kinds of work found:

| List | Debug | Implement | Optimize | Port |
|---|---|---|---|---|
| vLLM serving | 13 | 7 | 2 | 1 |
| vLLM runtime | 16 | 5 | 5 | 1 |
| SGLang serving | 17 | 4 | 4 | 0 |
| SGLang runtime | 15 | 7 | 5 | 0 |

Each file starts with a summary table and then gives, per candidate: the PR link, merge date, the fix
commit and the commit just before it, kind, size, the problem in a few sentences, how it would be checked,
a difficulty estimate, whether AI assistance was declared, the review status, and risks. Each file also
lists what was looked at and rejected.

## What has and has not been checked

- The code change of every candidate was read (a few only in part; the files say which).
- **No test was run and no environment was built.** "Fails on the starting code, passes on the reference
  change" is not confirmed for any candidate. Difficulty is an estimate from reading the change.
- Most candidates were merged between September and December 2026, so groups of them may be able to share
  one dependency environment. This was not checked.

## Things to know when choosing

- Port candidates are almost absent in these two layers; the two listed are weak.
- Optimize candidates are fewer in serving than in runtime. The runtime ones mostly allow a check that
  counts operations instead of measuring time.
- About 10 SGLang serving candidates are in Rust (the request router). They need a Rust toolchain and
  pre-downloaded dependencies in the image; building offline has not been tried.
- Many upstream tests call private names that the reference change introduces. The hidden tests for such
  a task have to be rewritten to check behaviour only, or the instruction has to fix the interface.
- Several candidates touch the same files or build on one another; the files mark these groups. Do not
  pick all members of a group.
- A few good bugs come from PRs without tests; their check has to be written by us (marked in the tables).
- Review status is recorded for information only. A merged change is accepted whether or not a human
  review is on record.
