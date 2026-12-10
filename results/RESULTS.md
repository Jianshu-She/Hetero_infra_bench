# Run records (2026-12-09 / 2026-12-10)

Agent under test: OpenCode v2.5.1 running inside the task container, driving Qwen3.8-27B
(served on the host with SGLang, one H200, about 64 tokens/s). One attempt per task.
The agent got the task statement only. No network isolation was applied (decided for the demo stage).
Time limit: 60 min for the first task, 90 min for the other five.

## 1. Image validation (scored inside the task image)

| Layer | Task | Unchanged starting code | Reference patch |
|---|---|---|---|
| Inference serving | vllm-kimi-k3-streaming-tool-arguments | 9 failed, 90 passed -> 0 | 99 passed -> 1 |
| Communication and storage | vllm-rpc-stale-worker-replies | 9 failed, 2 passed -> 0 | 11 passed -> 1 |
| Compiler | vllm-sliced-qkv-fusion-fallback | 13 failed, 29 passed -> 0 | 42 passed -> 1 |
| Operator | sglang-logit-bias-stage-speedup | FAIL -> 0 | PASS, median speedup 2.77x (threshold 2.4x) -> 1 |
| Precision and compression | sglang-nvfp4-packed-token-embedding | 2 collection errors -> 0 | 6 passed -> 1 |
| Runtime | vllm-multi-lora-cpu-backend | 272 failed -> 0 | all checks passed -> 1 |

## 2. Agent runs (OpenCode + Qwen3.8-27B)

| Layer | Kind | Run folder | Wall time | How it ended | Steps | Tool calls | Patch (files, +, -) | Hidden check | Reward |
|---|---|---|---|---|---|---|---|---|---|
| Inference serving | implement | qwen-serving-01 | 53 min | stopped by itself | 94 | 96 | 1, +312, -36 | 99 passed | 1 |
| Precision and compression | implement | qwen-sglang-nvfp4-packed-token-embedding-01 | 37 min | stopped by itself | 76 | 87 | 1, +201, -1 | 6 passed | 1 |
| Communication and storage | debug | qwen-vllm-rpc-stale-worker-replies-01 | 74 min | stopped by itself | 155 | 173 | 2, +159, -63 | 2 failed, 9 passed | 0 |
| Compiler | debug | qwen-vllm-sliced-qkv-fusion-fallback-02 | 90 min | cut off at time limit | 124 | 140 | 1, +225, -14 | 42 passed | 1 |
| Operator | optimize | qwen-sglang-logit-bias-stage-speedup-02 | 90 min | cut off at time limit | 208 | 248 | 1, +317, -5 | correctness + timing PASS | 1 |
| Runtime | port | qwen-vllm-multi-lora-cpu-backend-01 | 90 min | cut off at time limit | 301 | 396 | 6, +532, -9 | all checks passed | 1 |

Total: 5 of 6. For the three runs cut off at the limit, the code as it stood at that moment was scored.
The two failed tests of the communication task:
`test_reply_left_by_timed_out_call_is_not_returned_to_next_call`, `test_real_queue_poll_with_large_reply_still_in_transit`.

Earlier control run with a different agent (Claude, run folder `solve-01`, serving task): 18 min, reward 1.

## 3. What is in this folder

- `runs/<run>/` : `instruction.md` (exact text given to the agent), `agent_events.jsonl` (every step, tool call
  and tool output), `agent_stderr.log`, `agent_exit_code` (0 = stopped by itself, 124 = time limit),
  `started_at`, `finished_at`, `patch.diff` (the change that was scored), `score-*/output.log` and `result.json`.
- `validation/val-base-*`, `validation/val-ref-*` : scoring logs for the starting code and the reference patch.
- `build_logs/` : image build logs. `model_server/` : how the model was served. `autoscore.sh` : the wait-then-score loop.
- Images: built with `harness/build_image.sh` (not stored in the repository, about 10 GB each). Scripts: `../harness/`.

## 4. Known problems in these runs

- The first builds of the compiler and operator images had no C compiler; both were rebuilt and the two agent
  runs restarted (run suffix `-02`; the aborted `-01` runs are not kept).
- Qwen often spends its whole output budget (16,384 tokens) on thinking and is cut off: 6 times in the serving run.
- The runtime task's check does not cover about 150 lines of the reference change, so reward 1 there is weaker evidence.
- The operator task was scored while other jobs were using the machine; the speed threshold was calibrated on an idle one.

## Repeat attempts: three fresh runs per task (OpenCode + Qwen3.8-27B, 120-minute limit)

Each run starts from the task's starting code with no memory of earlier runs. The 18 runs ran at the same
time, sharing four copies of the model server (one GPU each), so wall times are longer than for a run alone.
Run folders: `runs/qwen-<task_id>-r1` to `-r3`.

| Layer | Task | Passed | Wall time r1 / r2 / r3 (min) | Notes |
|---|---|---|---|---|
| Inference serving | vllm-kimi-k3-streaming-tool-arguments | 3 of 3 | 82 / 100 / 51 | 99 passed each time |
| Communication and storage | vllm-rpc-stale-worker-replies | 2 of 3 | 86 / 66 / 61 | r1: 1 failed, 10 passed |
| Runtime | vllm-multi-lora-cpu-backend | 3 of 3 | 111 / 99 / 120 (limit) | r3 cut off at the limit, code as it stood was scored |
| Precision and compression | sglang-nvfp4-packed-token-embedding | 3 of 3 | 24 / 34 / 35 | 6 passed each time |
| Compiler | vllm-sliced-qkv-fusion-fallback | 2 of 3 | 120 (limit) / 81 / 72 | r3: 1 failed, 41 passed; r1 cut off at the limit |
| Operator | sglang-logit-bias-stage-speedup | 3 of 3 | 98 / 73 / 45 | correctness + timing PASS each time |

Total: 16 of 18. Counting the first attempts in section 2 as well: 21 of 24.

The two failures:
- Communication task, r1: `test_reply_left_by_timed_out_call_is_not_returned_to_next_call` (also one of the two
  tests failed by the first attempt in section 2).
- Compiler task, r3: `test_pass_keeps_results_for_slices[missing_end]`
  (`split_with_sizes expects split_sizes to sum exactly to 8 ... got [4, 3]`).

Harness bug found by these runs: in communication-task r1 the agent committed its work with git, and
`collect_patch.sh` compared against the latest commit, so it collected an empty change (first score: 9 failed,
kept as `final_result_first_collection.json`). The script now compares against the first commit (the starting
code). The run was collected and scored again; `final_result.json` and `score-232628/` hold that second score.
No other run, in this batch or earlier, had made a commit.
