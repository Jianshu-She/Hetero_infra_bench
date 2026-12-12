# SPDX-License-Identifier: Apache-2.0
"""Helpers for the hidden check: build a scheduler on the CPU, without network
access and without model weights, and drive it step by step.

Cut down from the repository's tests/v1/core/utils.py (same behaviour for the
options used here).
"""

import json
import os
import tempfile

import torch

from vllm.config import (
    CacheConfig,
    ModelConfig,
    ObservabilityConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

EOS_TOKEN_ID = 50256
BLOCK = 16

# A small local model description, so that nothing is downloaded. Only the
# configuration is read; there are no weights and no tokenizer.
_MODEL_CONFIG = {
    "activation_dropout": 0.0,
    "activation_function": "relu",
    "architectures": ["OPTForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 2,
    "do_layer_norm_before": True,
    "dropout": 0.1,
    "eos_token_id": 2,
    "ffn_dim": 3072,
    "hidden_size": 768,
    "init_std": 0.02,
    "layerdrop": 0.0,
    "max_position_embeddings": 2048,
    "model_type": "opt",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "pad_token_id": 1,
    "prefix": "</s>",
    "torch_dtype": "float16",
    "use_cache": True,
    "vocab_size": 50272,
    "word_embed_proj_dim": 768,
}
_model_dir = None


def local_model_dir() -> str:
    global _model_dir
    if _model_dir is None:
        _model_dir = tempfile.mkdtemp(prefix="tiny-opt-")
        with open(os.path.join(_model_dir, "config.json"), "w") as f:
            json.dump(_MODEL_CONFIG, f)
    return _model_dir


def create_scheduler(
    window: int | None = None,
    threshold: float | None = None,
    enable_prefix_caching: bool = True,
    policy: str = "fcfs",
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    num_blocks: int = 10000,
    kv_cache_spec=None,
) -> Scheduler:
    """`window` / `threshold` are the two new options. When one is None it is
    not passed at all, so the scheduler runs with that option's default."""
    model_config = ModelConfig(
        model=local_model_dir(),
        trust_remote_code=True,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    new_options = {}
    if window is not None:
        new_options["cache_aware_admission_window"] = window
    if threshold is not None:
        new_options["cache_aware_admission_threshold"] = threshold
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_num_batched_tokens,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
        policy=policy,
        **new_options,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        observability_config=ObservabilityConfig(),
    )
    if kv_cache_spec is None:
        kv_cache_spec = FullAttentionSpec(
            block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_cache_spec)],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    scheduler.use_v2_model_runner = True
    return scheduler


_none_hash_initialized = False
_clock = [1000.0]


def make_request(req_id: str, tokens: list[int], priority: int = 0) -> Request:
    """A request with the given prompt. Arrival times increase with every call,
    so creation order is arrival order."""
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=16)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    _clock[0] += 1.0
    return Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        arrival_time=_clock[0],
        priority=priority,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def model_output(output) -> ModelRunnerOutput:
    """What the worker reports after one step: one sampled token (id 0) for
    every request that was scheduled in `output`."""
    req_ids = list(output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[0] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def step(scheduler):
    """One engine step. Returns (scheduler output, ids of the requests that
    were admitted in this step, in admission order)."""
    output = scheduler.schedule()
    admitted = [r.req_id for r in output.scheduled_new_reqs]
    scheduler.update_from_output(output, model_output(output))
    return output, admitted


def abort(scheduler, *req_ids: str) -> None:
    scheduler.finish_requests(list(req_ids), RequestStatus.FINISHED_ABORTED)


def seed_cache(scheduler, *prompts: list[int]) -> None:
    """Run one request per prompt for one step and abort it, which leaves the
    prompt's full blocks in the prefix cache with nothing holding them."""
    for i, tokens in enumerate(prompts):
        req_id = f"seed-{i}-{len(tokens)}-{tokens[0]}"
        scheduler.add_request(make_request(req_id, tokens))
        _, admitted = step(scheduler)
        assert admitted == [req_id]
        abort(scheduler, req_id)
    assert not scheduler.running and not scheduler.waiting


def free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
