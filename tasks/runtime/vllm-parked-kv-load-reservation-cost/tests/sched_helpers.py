# SPDX-License-Identifier: Apache-2.0
"""Helpers for the hidden check: build a scheduler on the CPU with a mock KV
connector, without network access and without model weights.

Cut down from the repository's tests/v1/core/utils.py and
tests/v1/kv_connector/unit/utils.py (same behaviour for the options used here).
"""

import importlib.util
import json
import os
import sys
import tempfile

import torch

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ObservabilityConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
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
    SlidingWindowSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

EOS_TOKEN_ID = 50256
HERE = os.path.dirname(os.path.abspath(__file__))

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


class MockKVConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.requests: list = []


class MockKVConnector(KVConnectorBase_V1):
    """Answers every lookup with a fixed (matched_tokens, is_async). Tests
    replace get_num_new_matched_tokens when they need something else."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config
        self.matched_tokens = extra["matched_tokens"]
        self.is_async = extra["is_async"]

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (self.matched_tokens, self.is_async)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return MockKVConnectorMetadata()

    def start_load_kv(self, kv_caches, finished_req_ids):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


KVConnectorFactory.register_connector(
    "HiddenCheckMockKVConnector", __name__, MockKVConnector.__name__
)


def load_baseline_scheduler_cls():
    """The scheduler exactly as it is in the starting code (file
    baseline_scheduler.py next to this one), loaded under another module name.
    It is the reference for "decisions must not change"."""
    name = "hidden_check_baseline_scheduler"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(HERE, "baseline_scheduler.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Scheduler


def sliding_window_spec(sliding_window: int, block_size: int = 16):
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float32,
        page_size_padded=None,
        sliding_window=sliding_window,
    )


def create_scheduler(
    scheduler_cls=None,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    num_blocks: int = 10000,
    block_size: int = 16,
    matched_tokens: int = 0,
    is_async: bool = True,
    num_speculative_tokens: int | None = None,
    kv_cache_spec=None,
    recompute_kv_load_failures: bool = False,
):
    """A scheduler with the mock KV connector (asynchronous loads by default)."""
    model_config = ModelConfig(
        model=local_model_dir(),
        trust_remote_code=True,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_num_batched_tokens,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    kv_transfer_config = KVTransferConfig(
        kv_connector="HiddenCheckMockKVConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "matched_tokens": matched_tokens,
            "is_async": is_async,
        },
    )
    speculative_config = None
    if num_speculative_tokens is not None:
        speculative_config = SpeculativeConfig(
            model="ngram", num_speculative_tokens=num_speculative_tokens
        )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        observability_config=ObservabilityConfig(),
    )
    if kv_cache_spec is None:
        kv_cache_spec = FullAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_cache_spec)],
    )
    cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler = (scheduler_cls or Scheduler)(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    scheduler.use_v2_model_runner = True
    scheduler.recompute_kv_load_failures = recompute_kv_load_failures
    return scheduler


_none_hash_initialized = False


def create_requests(
    req_ids: list[str],
    num_tokens: int = 10,
    max_tokens: int = 16,
    ignore_eos: bool = False,
    block_size: int = 16,
) -> list[Request]:
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True
    block_hasher = get_request_block_hasher(block_size, sha256)
    sampling_params = SamplingParams(ignore_eos=ignore_eos, max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return [
        Request(
            request_id=req_id,
            prompt_token_ids=[i] * num_tokens,
            sampling_params=sampling_params,
            pooling_params=None,
            mm_features=None,
            block_hasher=block_hasher,
        )
        for i, req_id in enumerate(req_ids)
    ]


def model_output(
    reqs=(),
    finished_recving: set[str] | None = None,
    failed_recving: set[str] | None = None,
    invalid_block_ids: set[int] | None = None,
) -> ModelRunnerOutput:
    """What the worker reports after one step: one sampled token (id 0) for
    every request in `reqs`, plus the state of the asynchronous KV loads."""
    req_ids = [r.request_id for r in reqs]
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[0] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        kv_connector_output=KVConnectorOutput(
            finished_sending=None,
            finished_recving=finished_recving or set(),
            invalid_block_ids=invalid_block_ids or set(),
            failed_recving=failed_recving or set(),
        ),
    )
