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

## 5. Repeat attempts: three fresh runs per task (OpenCode + Qwen3.8-27B, 120-minute limit)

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
The communication task also has one more valid fresh attempt in section 6 (`-03`, failed), so over all five
valid attempts it passed 2 of 5; the other five tasks passed 19 of 20.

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

## 6. Longer time limit and second attempt (2026-12-10 / 2026-12-11)

Two different questions were asked here, and they must not be mixed up.

### 5a. More time for the three runs that were cut off

Each of the three runs that hit the 90-minute limit was continued: the same OpenCode session (same session
id, checked in the new events), the same container and the same working copy, with one extra message
("You were interrupted by a time limit. Continue the task from where you stopped and finish it.") and up to
120 more minutes. Script: `harness/continue_opencode.sh`. The state at 90 minutes is kept in `before_continue/`.

| Layer | Run folder | Extra time used | How it ended | Extra steps / tool calls | Patch after vs. at 90 min | Hidden check after | Reward at 90 min -> after |
|---|---|---|---|---|---|---|---|
| Compiler | qwen-vllm-sliced-qkv-fusion-fallback-02 | 9 min | stopped by itself | 13 / 13 | identical, byte for byte | 42 passed | 1 -> 1 |
| Operator | qwen-sglang-logit-bias-stage-speedup-02 | 8 min | stopped by itself | 8 / 8 | identical, byte for byte | correctness + timing PASS | 1 -> 1 |
| Runtime | qwen-vllm-multi-lora-cpu-backend-01 | 23 min | stopped by itself | 48 / 49 | identical, byte for byte | all checks passed | 1 -> 1 |

What this shows:

- **More time changed nothing in the scored code.** All three agents used the extra time only to re-run their
  own checks and write a final report, then stopped. None used more than 23 of the 120 minutes.
- At the 90-minute cut-off the code was already finished. In two of the three runs (operator, runtime) the
  model had already written its last message and OpenCode was only waiting for a test command the agent had
  started in the background. The compiler agent was checking whether failures in the repository's own tests were already there before its change. So "cut off at time limit" in
  section 2 did not hide unfinished work.
- The compiler agent added tests of its own under the repository's `tests/` folder during the extra time. Those
  are dropped when the patch is taken out (see `harness/collect_patch.sh`), which is why its patch did not change.
- Operator speed: the same code measured 4.47x at 90 minutes (slowest shape 4.11x) and 4.04x in the new scoring
  (slowest shape 3.76x); threshold 2.4x (2.1x). The code is identical, so the difference is measurement
  noise from other jobs on the machine, not a change by the agent.

Limits of the continuation:

- Files the agent kept under `/tmp` inside its container (its own test scripts) were gone when the container was
  started again, because `/tmp` there is in memory only. The runtime and operator agents noticed this and rebuilt
  what they needed. The working copy and the session history were intact.
- During the runtime continuation the host disk became full for about five minutes (20:39-20:43 UTC, caused by
  other work on the machine). The agent saw "No space left on device", deleted a package cache inside its own
  container, waited, and finished. Four lines of `agent_events_continue.jsonl` in that run are damaged
  (not valid JSON) for the same reason. Its source change was not affected (identical patch).

### 5b. Second attempt at the communication task

The first attempt (`-01`) was not cut off: the agent stopped by itself after 74 minutes with a wrong fix. So this
is not a "more time" test. It asks whether a fresh try, from the start, does better. Limit: 180 minutes.

| Run folder | Valid? | Wall time | How it ended | Steps | Tool calls | Patch (files, +, -) | Hidden check | Reward |
|---|---|---|---|---|---|---|---|---|
| qwen-vllm-rpc-stale-worker-replies-01 (first attempt, from section 2) | yes | 74 min | stopped by itself | 155 | 173 | 2, +159, -63 | 2 failed, 9 passed | 0 |
| qwen-vllm-rpc-stale-worker-replies-02 | **no** | 18 min of work, then idle to the 180 min limit | OpenCode stopped working when the host disk became full | 51 | 53 | 2, +99, -35 (unfinished) | 4 failed, 7 passed | 0 (not counted) |
| qwen-vllm-rpc-stale-worker-replies-03 | yes | 60 min | stopped by itself | 134 | 158 | 2, +122, -52 | 1 failed, 10 passed | 0 |

- Run `-02` is kept for the record but is not a result. The host disk filled up 18 minutes into the run
  (the same event as in 5a); OpenCode logged "ENOSPC: no space left on device", produced no further step, and sat
  idle until the time limit. Its half-written change was scored only to complete the record.
- Run `-03` is the real second attempt, started after disk space was back. The agent again stopped by itself,
  long before the limit, and again believed it was done. It passes one more hidden test than the first attempt
  but still fails `test_reply_left_by_timed_out_call_is_not_returned_to_next_call` (the first attempt failed
  this one too). Reward stays 0.

### 5c. Conclusion

The headline result is unchanged: 5 of 6 solved. The three "time limit" results were complete solutions already,
and the communication task is failed twice in two valid attempts, both times with the agent stopping on its own.
For this agent the time limit was not what decided any of the six outcomes.

## 7. Batch 1 of new tasks: five inference serving, five runtime (2026-12-12)

Ten tasks made from the candidate list in `docs/candidates/`, each validated in its image (starting code
reward 0, reference reward 1 three times; logs in `validation/val-base-*`, `validation/val-ref-*`).
Agent: OpenCode + Qwen3.8-27B, three fresh attempts per task, 120-minute limit. All 30 runs ran at the same
time on eight copies of the model server, so they were slow: 15 of 30 were cut off at the limit (the code as
it stood was scored). Run folders: `runs/qwen-<task_id>-r1` to `-r3`.

| Layer | Task | Kind | Passed | r1 / r2 / r3 (hidden tests failed of total) |
|---|---|---|---|---|
| Inference serving | vllm-streaming-session-abort-zombies | debug | 3 of 3 | 0 / 0 / 0 of 52 |
| Inference serving | vllm-late-interaction-cancel-cleanup | debug | 0 of 3 | 1 / 1 / 1 of 19 |
| Inference serving | vllm-queue-admission-limits | implement | 2 of 3 | 0 / 0 / 14 of 80 |
| Inference serving | sglang-stream-disconnect-abort | debug | 1 of 3 | 1 / 1 / 0 of 12 |
| Inference serving | sglang-abort-before-generate-replay | debug | 3 of 3 | 0 / 0 / 0 of 21 |
| Runtime | vllm-same-step-unmaterialized-block-hit | debug | 0 of 3 | 9 (agent crashed) / 4 / 9 (agent crashed) of 17 |
| Runtime | vllm-parked-kv-load-reservation-cost | optimize | 2 of 3 | 3 / 0 / 0 of 16 |
| Runtime | vllm-encoder-deferred-request-starvation | debug | 3 of 3 | 0 / 0 / 0 of 24 |
| Runtime | sglang-running-window-growth-reservation | debug | 0 of 3 | 10 (no change made) / 5 / 3 of 17 |
| Runtime | sglang-spf-shared-prefix-dedupe-order | debug | 3 of 3 | 0 / 0 / 0 of 13 |

Total: 17 of 30 attempts; 4 tasks solved every time, 3 never, 3 sometimes.

Things to know before reading these numbers:
- Two attempts on vllm-same-step-unmaterialized-block-hit (r1 after 78 min, r3 after 20 min) ended because
  OpenCode failed while shortening its own history ("Compaction summary reached the output token limit");
  no change had been written. These are failures of the agent program, not attempts that were scored on a
  wrong fix.
- All three attempts on vllm-late-interaction-cancel-cleanup fail the same single test
  (`test_stalled_cleanup_does_not_block_the_handler_for_ever[abort]`). An audit of the three patches found the
  failures fair: the instruction says the cached queries must still be released when the abort does not answer,
  and all three solutions wait for the abort for ever in that case, so the release never happens.
- The two failed attempts on sglang-stream-disconnect-abort each fail one, different, guard test
  (a new request reusing a finished request's id; a disconnect message under ASGI 2.3). The audit found both
  fair as well (one aborts the new owner of a reused id; the other stops listening for the disconnect message,
  which worked on the starting code). It also found that one sentence of that task's instruction asked for
  more than the reference solution does; the sentence was narrowed afterwards (see the task's VALIDATION.md).
- The pre-run difficulty guesses were often wrong: the two serving tasks guessed "hard" were solved 3 of 3.
