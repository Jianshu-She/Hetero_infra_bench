#!/bin/bash
# Serve Qwen3.8-27B on the host with SGLang, GPU 0, port 8327.
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
cd /scratch/llm
exec /home/user/miniconda3/envs/k2-sglang/bin/python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --served-model-name qwen3.8-27b --host 127.0.0.1 --port 8327 --context-length 131072 --tool-call-parser qwen3_coder --reasoning-parser qwen3
