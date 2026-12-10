#!/bin/bash
# waits for each agent run to end, then collects its change and scores it
S=/scratch; export RUN_ROOT=$S/harness_run; H=/home/user/infra-bench/harness; D=/home/user/infra-bench/demos; R=$RUN_ROOT/runs
one(){ r=$1; t=$2; g=$3; while [ ! -f $R/$r/agent_exit_code ]; do sleep 15; done
  bash $H/collect_patch.sh $r > $R/$r/collect.log 2>&1; SCORE_GPU=$g bash $H/score.sh $D/$t $r > $R/$r/final_result.json 2>&1; }
one qwen-sglang-logit-bias-stage-speedup-02 operator/sglang-logit-bias-stage-speedup 2 &
one qwen-vllm-multi-lora-cpu-backend-01 runtime/vllm-multi-lora-cpu-backend 3 &
one qwen-vllm-rpc-stale-worker-replies-01 comm_storage/vllm-rpc-stale-worker-replies 3 &
one qwen-vllm-sliced-qkv-fusion-fallback-02 compiler/vllm-sliced-qkv-fusion-fallback 4 &
wait
