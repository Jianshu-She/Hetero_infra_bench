#!/usr/bin/env bash
# Hidden check for the task "vllm-multi-lora-cpu-backend".
#
# Usage: REPO_DIR=/path/to/vllm/checkout VENV_DIR=/path/to/venv ./run_tests.sh
#   (both default to $WORK_DIR/vllm and $WORK_DIR/venv, as created by
#   environment/setup.sh)
#
# Exit code 0 = pass, anything else = fail.
#
# Stage 1 (always, CPU only): LoRA layer and LoRA manager tests with vLLM's
#   platform forced to the CPU backend and all GPUs hidden.
# Stage 2 (only if RUN_GPU_REGRESSION=1): a subset of the same tests on one
#   NVIDIA GPU, to confirm the existing GPU path still works.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$PWD}"
REPO_DIR="${REPO_DIR:-$WORK_DIR/vllm}"
VENV_DIR="${VENV_DIR:-$WORK_DIR/venv}"
PY="$VENV_DIR/bin/python"

if [ ! -x "$PY" ] || [ ! -d "$REPO_DIR/vllm" ]; then
  echo "run_tests.sh: cannot find venv ($VENV_DIR) or repo ($REPO_DIR)" >&2
  exit 2
fi

# Put the hidden test files into the checkout (they replace the versions the
# agent could see or edit).
cp "$HERE"/lora/*.py "$REPO_DIR/tests/lora/"

# Tests that need no downloads. The other tests in test_lora_manager.py fetch
# adapters or a 7B model from the Hugging Face Hub and are not part of the check.
# The LoRA layer tests that depend on the device (272 cases on CPU). The rest
# of test_layers.py is device-independent arithmetic that already passes on
# the starting code, or is GPU-only, and is left out to keep the check short.
LAYER_TESTS="test_embeddings or test_lm_head_logits_processor or test_linear_replicated or test_linear_parallel or test_column_parallel_packed"
MANAGER_TESTS="test_replace_submodules or test_lora_model_manager or test_lora_lru_cache_model_manager or test_lru_lora_model_manager or test_packed_loras"

cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
COMMON="-q -p no:cacheprovider -p force_cpu_platform"

echo "=== Stage 1: CPU backend ==="
CUDA_VISIBLE_DEVICES="" VLLM_TEST_FORCE_CPU_PLATFORM=1 \
  "$PY" -m pytest $COMMON tests/lora/test_layers.py -k "$LAYER_TESTS" || exit 1
CUDA_VISIBLE_DEVICES="" VLLM_TEST_FORCE_CPU_PLATFORM=1 \
  "$PY" -m pytest $COMMON tests/lora/test_lora_manager.py -k "$MANAGER_TESTS" || exit 1

if [ "${RUN_GPU_REGRESSION:-0}" = "1" ]; then
  echo "=== Stage 2: GPU regression (one GPU) ==="
  CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" VLLM_TEST_FORCE_CPU_PLATFORM=0 \
    "$PY" -m pytest $COMMON tests/lora/test_layers.py -k "$LAYER_TESTS" || exit 1
  CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" VLLM_TEST_FORCE_CPU_PLATFORM=0 \
    "$PY" -m pytest $COMMON tests/lora/test_lora_manager.py -k "$MANAGER_TESTS" || exit 1
fi

echo "ALL CHECKS PASSED"
