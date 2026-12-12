"""Helpers for the hidden scheduler tests: build a scheduler for a multimodal
(image + text) model and build requests, with no network and no model weights.

Adapted from the repository's own tests/v1/core/utils.py (create_scheduler,
create_requests), reduced to what these tests need.
"""

import os
import zlib

import torch

from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.multimodal import encoder_budget
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

EOS_TOKEN_ID = 50256
HERE = os.path.dirname(os.path.abspath(__file__))
# A directory holding only a config.json of the LLaVA-1.5 layout. No weights,
# no tokenizer, no image processor.
MODEL_DIR = os.path.join(HERE, "tiny_llava")
# Largest number of encoder tokens one image of this model takes (24 x 24).
MAX_TOKENS_PER_IMAGE = 576
BLOCK_SIZE = 16


class _OfflineMultiModalBudget:
    """Stand-in for the constructor of vllm.multimodal.encoder_budget
    .MultiModalBudget. The real constructor builds the model's image processor
    and tokenizer (which need files from the model hub) only to learn how many
    tokens one image takes. Here that number is given directly; the encoder
    budget and encoder cache size are then computed by the same repository
    function as in the real class."""

    @staticmethod
    def init(self, vllm_config, mm_registry=None, *, enable_cache=True):
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.max_model_len = self.model_config.max_model_len
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.cache = None
        self.processor = None
        self.mm_limits = {"image": 999}
        per_item = {"image": MAX_TOKENS_PER_IMAGE}
        (
            self.encoder_compute_budget,
            self.encoder_cache_size,
        ) = compute_mm_encoder_budget(self.scheduler_config, per_item)
        self.mm_max_toks_per_item = per_item
        self.mm_max_items_per_prompt = {"image": 999}
        self.mm_max_items_per_batch = {"image": 999}


def install_offline_budget(monkeypatch):
    monkeypatch.setattr(
        encoder_budget.MultiModalBudget, "__init__", _OfflineMultiModalBudget.init
    )


def create_scheduler(
    *,
    overlapping_steps: bool,
    enable_chunked_prefill: bool = False,
    max_num_batched_tokens: int = 1024,
    encoder_cache_size: int | None = None,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 16,
    num_blocks: int = 10000,
):
    """A scheduler for an image + text model.

    overlapping_steps=True gives the scheduler used with asynchronous
    scheduling, where a new step is scheduled before the previous one has
    finished (two steps in flight).
    """
    model_config = ModelConfig(
        model=MODEL_DIR,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_num_batched_tokens,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_num_batched_tokens,
        encoder_cache_size=encoder_cache_size,
        enable_chunked_prefill=enable_chunked_prefill,
        async_scheduling=overlapping_steps,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    # On a CPU-only machine the configuration switches asynchronous scheduling
    # off while it is being built. The tests overlap steps as asynchronous
    # scheduling does, so it is switched back on here, before the scheduler is
    # constructed (the repository's own scheduler tests do the same after
    # construction).
    scheduler_config.async_scheduling = overlapping_steps
    assert vllm_config.scheduler_config is scheduler_config
    assert (vllm_config.max_concurrent_batches > 1) == overlapping_steps
    layer_config = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer": layer_config.spec},
                layer_config.manager_config,
                layer_config.spec.block_size,
                layer_config.spec.dcp_sharded,
            )
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    scheduler_cls = AsyncScheduler if overlapping_steps else Scheduler
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    assert scheduler.scheduler_config.async_scheduling == overlapping_steps
    assert (scheduler.vllm_config.max_concurrent_batches > 1) == overlapping_steps
    assert scheduler.scheduler_config.enable_chunked_prefill == enable_chunked_prefill
    return scheduler


_none_hash_initialized = False


def create_request(
    req_id: str,
    num_tokens: int,
    images: list[tuple] | None = None,
    max_tokens: int = 1,
    prompt_token: int | None = None,
) -> Request:
    """One request with `num_tokens` prompt tokens.

    images: list of (offset, length, identifier) or
    (offset, length, identifier, is_embed list). Each is one image whose
    placeholder occupies prompt positions [offset, offset + length).
    """
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True
    sampling_params = SamplingParams(max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    mm_features = []
    for image in images or []:
        offset, length, identifier = image[:3]
        is_embed = torch.tensor(image[3]) if len(image) > 3 else None
        mm_features.append(
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=PlaceholderRange(
                    offset=offset, length=length, is_embed=is_embed
                ),
                identifier=identifier,
                modality="image",
            )
        )
    if prompt_token is None:
        prompt_token = zlib.crc32(req_id.encode()) % 30000
    return Request(
        request_id=req_id,
        prompt_token_ids=[prompt_token] * num_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=mm_features or None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def finish_step(scheduler, output, still_prefilling=()) -> None:
    """Report the result of one scheduled step. Every request in it produced
    one token, the end-of-sequence token, except those named in
    `still_prefilling` (their prompt was only partly processed in this step,
    which can happen with chunked prefill on), which produced nothing."""
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if req_id in still_prefilling else [EOS_TOKEN_ID]
                for req_id in req_ids
            ],
        ),
    )
