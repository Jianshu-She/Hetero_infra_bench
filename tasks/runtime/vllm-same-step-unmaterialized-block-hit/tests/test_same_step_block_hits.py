# SPDX-License-Identifier: Apache-2.0
"""Hidden check: prefix-cache hits on blocks that are only filled in the
current scheduling step.

Everything is driven through the public calls of `KVCacheManager`
(`get_computed_blocks`, `allocate_slots`, `take_kv_cache_block_copies`,
`new_step_starts`, `free`, `evict_blocks`, `get_blocks`) and
`BlockPool.get_cached_block`. No model, no GPU, no network.

The tests do not look at how the engine remembers which blocks are still
empty. They keep their own record (class `Steps`): a block that first enters a
request's block table in the current step, other than as a cache hit, is
written by this step's forward pass, and so is the target of every copy
scheduled in this step. Two rules are then checked on what the engine does:

  rule A  no copy scheduled in a step reads from such a block;
  rule B  no request is admitted in a step with a recurrent-state (Mamba) hit
          that ends on such a block.
"""

from math import lcm

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)
from vllm.v1.request import Request

FULL, MAMBA = 0, 1  # group order used by every manager built here


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


# --------------------------------------------------------------------------
# construction helpers (standalone copies of what the repository's tests use)
# --------------------------------------------------------------------------
def make_request(request_id: str, token_ids: list[int], hash_block_size: int):
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=None,
        cache_salt=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256, 0),
    )


def _group(names, spec, manager_config=None):
    manager_cls = MambaManager if isinstance(spec, MambaSpec) else FullAttentionManager
    layer = KVCacheLayerConfig(manager_config or manager_cls.config(), spec)
    return KVCacheGroup(
        dict.fromkeys(names, layer.spec),
        layer.manager_config,
        layer.spec.block_size,
        layer.spec.dcp_sharded,
    )


def make_manager(
    *,
    hash_block_size: int,
    full_block_size: int,
    mamba_block_size: int,
    num_blocks: int = 64,
    dcp_world_size: int = 1,
    num_prefill_checkpoint_blocks: int = 0,
) -> KVCacheManager:
    """One full-attention group (index 0) and one Mamba group with prefix
    caching (index 1)."""
    mamba_kwargs = {}
    if num_prefill_checkpoint_blocks > 0:
        mamba_kwargs = dict(
            num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment=16,
        )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _group(
                ["full"],
                AttentionSpec(
                    block_size=full_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            _group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True, **mamba_kwargs),
            ),
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=lcm(full_block_size * dcp_world_size, mamba_block_size),
        hash_block_size=hash_block_size,
    )


# --------------------------------------------------------------------------
# the tests' own record of one scheduling step
# --------------------------------------------------------------------------
class Admission:
    def __init__(self, admitted, num_hit_tokens, hit_blocks):
        self.admitted = admitted
        self.num_hit_tokens = num_hit_tokens
        self.hit_blocks = hit_blocks  # per group: list of blocks

    def __bool__(self):
        return self.admitted


class Steps:
    """Drives a KVCacheManager step by step and checks rules A and B."""

    def __init__(self, manager: KVCacheManager):
        self.m = manager
        self.filled_this_step: set[int] = set()
        self.copies_this_step: list[tuple[int, int]] = []

    def _table_ids(self, request_id: str) -> set[int]:
        return {
            blk.block_id
            for group in self.m.get_blocks(request_id).blocks
            for blk in group
            if not blk.is_null
        }

    def _drain_copies(self) -> None:
        copies, retained = self.m.take_kv_cache_block_copies()
        for copy in copies:
            assert copy.src_block_id not in self.filled_this_step, (
                f"rule A: a copy scheduled in this step reads block "
                f"{copy.src_block_id}, which is only filled in this step "
                f"(copies so far: {self.copies_this_step + [(copy.src_block_id, copy.dst_block_id)]})"
            )
            self.copies_this_step.append((copy.src_block_id, copy.dst_block_id))
        # a copy target is filled by the copy, in this step
        self.filled_this_step.update(c.dst_block_id for c in copies)
        self.m.block_pool.free_blocks(retained)

    def new_request(self, request: Request, num_tokens: int | None = None) -> Admission:
        """Look the request up in the prefix cache and try to admit it for
        `num_tokens` new tokens (default: all tokens that were not a hit)."""
        blocks, num_hit, _ = self.m.get_computed_blocks(request)
        hit_blocks = [list(group) for group in blocks.blocks]
        if num_tokens is None:
            num_tokens = len(request.all_token_ids) - num_hit
        before = self._table_ids(request.request_id)
        result = self.m.allocate_slots(request, num_tokens, num_hit, blocks)
        if result is None:
            return Admission(False, num_hit, hit_blocks)
        mamba_hit = [b for b in hit_blocks[MAMBA] if not b.is_null]
        if num_hit > 0 and mamba_hit:
            assert mamba_hit[-1].block_id not in self.filled_this_step, (
                f"rule B: request {request.request_id} was admitted with a "
                f"{num_hit}-token hit whose recurrent state is in block "
                f"{mamba_hit[-1].block_id}, which is only filled in this step"
            )
        hit_ids = {b.block_id for group in hit_blocks for b in group}
        self.filled_this_step |= self._table_ids(request.request_id) - before - hit_ids
        self._drain_copies()
        return Admission(True, num_hit, hit_blocks)

    def more_tokens(self, request: Request, num_tokens: int) -> bool:
        """A running request asks for `num_tokens` more slots."""
        before = self._table_ids(request.request_id)
        result = self.m.allocate_slots(request, num_tokens)
        if result is None:
            return False
        self.filled_this_step |= self._table_ids(request.request_id) - before
        self._drain_copies()
        return True

    def end_step(self) -> None:
        """The forward pass of this step has run; the next step starts."""
        self._drain_copies()
        _, checkpoint_blocks = self.m.take_mamba_prefill_checkpoints()
        self.m.block_pool.free_blocks(checkpoint_blocks)
        self.m.new_step_starts()
        self.filled_this_step.clear()
        self.copies_this_step.clear()

    def copy_sources(self) -> set[int]:
        return {src for src, _ in self.copies_this_step}

    def copy_targets(self) -> set[int]:
        return {dst for _, dst in self.copies_this_step}


# --------------------------------------------------------------------------
# scenario shared by the first two tests
# --------------------------------------------------------------------------
# (dcp_world_size, hash_block_size, full_block_size, mamba_block_size, P, S, tail)
#   P = length of the prefix computed in an earlier step; a multiple of the
#       Mamba block size, and it ends INSIDE the first full-attention block
#   S = length of the prefix two new requests share; it ends past the first
#       full-attention block
LAYOUTS = [
    pytest.param((8, 128, 896, 896, 1024, 7500, 500), id="context-parallel-8"),
    pytest.param((2, 4, 16, 8, 16, 44, 9), id="context-parallel-2"),
    pytest.param((4, 16, 32, 32, 64, 200, 20), id="context-parallel-4"),
    pytest.param((1, 4, 32, 8, 16, 44, 9), id="medium-blocks"),
]


def _warm_prefix(layout):
    """Step 1: request `warm` computes the first P tokens (plus one) and
    finishes. Leaves a partly filled full-attention block and a Mamba state,
    both reachable by a P-token cache hit. Returns (steps, warm request,
    the partly filled full-attention block)."""
    dcp, hash_bs, full_bs, mamba_bs, P, S, tail = layout
    manager = make_manager(
        hash_block_size=hash_bs,
        full_block_size=full_bs,
        mamba_block_size=mamba_bs,
        dcp_world_size=dcp,
        num_prefill_checkpoint_blocks=1,
    )
    steps = Steps(manager)
    warm = make_request("warm", list(range(P)) + [9999], hash_bs)
    assert steps.new_request(warm), "first request must be admitted"
    steps._drain_copies()
    _, checkpoint_blocks = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(checkpoint_blocks)
    manager.free(warm)
    manager.new_step_starts()
    steps.filled_this_step.clear()
    steps.copies_this_step.clear()

    cached = manager.block_pool.get_cached_block(warm.block_hashes[P // hash_bs - 1], [FULL])
    assert cached is not None, "the partly filled block must be in the prefix cache"
    return steps, cached[0]


def _two_siblings(layout):
    dcp, hash_bs, full_bs, mamba_bs, P, S, tail = layout
    shared = list(range(P)) + list(range(10000, 10000 + S - P))
    first = make_request("first", shared + list(range(20000, 20000 + tail)), hash_bs)
    second = make_request("second", shared + list(range(30000, 30000 + tail)), hash_bs)
    return first, second


@pytest.mark.parametrize("layout", LAYOUTS)
def test_second_request_copies_from_the_block_filled_in_an_earlier_step(layout):
    """Two requests with a long shared prefix arrive in one step. An earlier
    step left a filled block for the first P tokens. The second request's hit
    is P tokens long; its copy must read the block from the earlier step, not
    the first request's block (itself the target of a copy in this step)."""
    P = layout[4]
    steps, old_block = _warm_prefix(layout)
    manager = steps.m
    first, second = _two_siblings(layout)

    a1 = steps.new_request(first)
    assert a1 and a1.num_hit_tokens == P
    first_block = manager.get_blocks("first").blocks[FULL][0]
    assert first_block.block_id != old_block.block_id

    a2 = steps.new_request(second)  # rule A is checked inside
    assert a2.num_hit_tokens == P
    assert a2, (
        "a filled block for this prefix exists from an earlier step, so the "
        "second request must be admitted in this step"
    )
    second_block = manager.get_blocks("second").blocks[FULL][0]
    assert second_block.block_id not in (old_block.block_id, first_block.block_id), (
        "the second request must get its own copy of the partly filled block"
    )
    assert (old_block.block_id, second_block.block_id) in steps.copies_this_step
    assert not (steps.copy_sources() & steps.copy_targets()), (
        f"chained copies in one step: {steps.copies_this_step}"
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_no_copy_from_a_block_first_filled_in_this_step(layout):
    """As above, but the old full-attention block was evicted (the Mamba state
    for the first P tokens is still cached). The only full-attention block
    that covers the second request's P-token hit is the first request's block,
    which is empty until this step's forward pass. Nothing may be copied from
    it in this step; one step later the hit must be usable."""
    P = layout[4]
    steps, old_block = _warm_prefix(layout)
    manager = steps.m
    manager.evict_blocks({old_block.block_id})
    first, second = _two_siblings(layout)

    a1 = steps.new_request(first)
    assert a1 and a1.num_hit_tokens == 0
    first_block = manager.get_blocks("first").blocks[FULL][0]

    a2 = steps.new_request(second)  # rule A is checked inside
    if a2:
        # Admitted in the same step: only acceptable without reading the
        # first request's still empty block (rule A already checked this).
        assert first_block.block_id not in steps.copy_sources()
        return

    # Deferred. After the forward pass the block is filled and the hit works.
    steps.end_step()
    a2 = steps.new_request(second)
    assert a2, "the deferred request must be admitted in the next step"
    assert a2.num_hit_tokens >= P
    second_block = manager.get_blocks("second").blocks[FULL][0]
    assert second_block.block_id != first_block.block_id
    assert (first_block.block_id, second_block.block_id) in steps.copies_this_step


# --------------------------------------------------------------------------
# requests must not be held back without a reason
# --------------------------------------------------------------------------
def test_duplicate_blocks_cached_in_this_step_do_not_hold_back_an_old_hit():
    """Blocks for a prefix were filled in step 1. In step 2 one request is
    scheduled without a cache lookup and so computes the same prefix again in
    new blocks. Another request in step 2 whose hit is on the step-1 blocks
    reads only filled blocks and must be admitted in step 2."""
    manager = make_manager(
        hash_block_size=16,
        full_block_size=16,
        mamba_block_size=16,
        num_blocks=32,
        num_prefill_checkpoint_blocks=1,
    )
    steps = Steps(manager)
    tokens = list(range(33))

    owner = make_request("owner", tokens, 16)
    assert steps.new_request(owner)
    steps.end_step()

    # No lookup: recomputes [0, 32) into new blocks with the same hashes.
    duplicate = make_request("duplicate", tokens, 16)
    assert steps.more_tokens(duplicate, len(tokens))

    late = make_request("late", tokens, 16)
    admission = steps.new_request(late)
    assert admission.num_hit_tokens == 32
    hit_ids = {b.block_id for g in admission.hit_blocks for b in g if not b.is_null}
    assert not (hit_ids & steps.filled_this_step), (
        "the hit must be on blocks filled in step 1"
    )
    assert admission, "a hit on blocks filled in an earlier step was held back"


def test_running_request_does_not_hold_back_hits_on_its_filled_partial_block():
    """A request computed 897 tokens in step 1 and produces one more token in
    step 2. A second request in step 2 that shares the first 896 tokens hits
    data that step 1 already filled and must be admitted in step 2."""
    manager = make_manager(
        dcp_world_size=8,
        hash_block_size=128,
        full_block_size=896,
        mamba_block_size=896,
        num_prefill_checkpoint_blocks=1,
    )
    steps = Steps(manager)
    prefix = list(range(896))

    owner = make_request("owner", prefix + [9999], 128)
    assert steps.new_request(owner)
    owner.num_computed_tokens = len(owner.all_token_ids)
    steps.end_step()

    owner.append_output_token_ids([10000])
    assert steps.more_tokens(owner, 1)

    sibling = make_request("sibling", prefix + [11111, 11112], 128)
    admission = steps.new_request(sibling)
    assert admission.num_hit_tokens == 896
    assert admission, "a hit on data filled in an earlier step was held back"


def test_siblings_of_a_state_filled_in_an_earlier_step_are_all_admitted():
    """Several requests that hit a Mamba state filled in an earlier step are
    all admitted in the same step, also while its owner keeps running."""
    block_size = 16
    manager = make_manager(
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_blocks=200,
    )
    steps = Steps(manager)
    shared = [7] * (2 * block_size)

    owner = make_request("owner", shared + [50] * 8, block_size)
    assert steps.new_request(owner, 2 * block_size)
    owner.num_computed_tokens = 2 * block_size
    steps.end_step()

    assert steps.more_tokens(owner, 8)
    for i, tail in enumerate((60, 70, 80)):
        sibling = make_request(f"s{i}", shared + [tail] * 8, block_size)
        admission = steps.new_request(sibling)
        assert admission.num_hit_tokens == 2 * block_size
        assert admission, f"sibling {i} was held back"


# --------------------------------------------------------------------------
# existing protection for recurrent state must stay
# --------------------------------------------------------------------------
def test_mamba_state_filled_in_this_step_is_not_used_in_this_step():
    """Two requests with the same two-block prefix arrive in one step. The
    Mamba state at the end of the prefix is written by the first request's
    forward pass, so the second cannot start from it in this step (rule B).
    One step later it can."""
    block_size = 16
    manager = make_manager(
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_blocks=200,
    )
    steps = Steps(manager)
    shared = [7] * (2 * block_size)

    first = make_request("first", shared + [50] * 8, block_size)
    assert steps.new_request(first, 2 * block_size)
    first.num_computed_tokens = 2 * block_size

    second = make_request("second", shared + [60] * 8, block_size)
    admission = steps.new_request(second)  # rule B is checked inside
    if admission:
        assert admission.num_hit_tokens == 0
        return
    steps.end_step()
    admission = steps.new_request(second)
    assert admission and admission.num_hit_tokens == 2 * block_size


def test_partial_state_moved_by_its_owner_is_not_used_in_the_move_step():
    """A request owns a partly filled Mamba block that is in the prefix cache.
    When the owner continues, the cache entry moves to a block that is filled
    by a copy in that step. A request hitting the entry in that same step must
    not be admitted on it (rules A and B); one step later it is admitted."""
    manager = make_manager(hash_block_size=2, full_block_size=2, mamba_block_size=4, num_blocks=32)
    steps = Steps(manager)

    owner = make_request("owner", [0, 0, 1, 1, 2, 2, 3], 2)
    assert steps.new_request(owner, 6)
    steps.end_step()

    owner.num_computed_tokens = 6
    owner.append_output_token_ids([3])
    assert steps.more_tokens(owner, 1)

    other = make_request("other", [0, 0, 1, 1, 2, 2, 4, 4], 2)
    admission = steps.new_request(other)  # rules A and B are checked inside
    if admission:
        assert admission.num_hit_tokens < 6
        return
    assert admission.num_hit_tokens == 6
    steps.end_step()
    admission = steps.new_request(other)
    assert admission and admission.num_hit_tokens == 6


# --------------------------------------------------------------------------
# the feature itself must keep working
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dcp_world_size", [1, 2, 4])
def test_partial_hit_on_filled_blocks_is_admitted_and_copied(dcp_world_size):
    """A hit that ends inside a block filled in an earlier step is admitted at
    once; the request gets private copies of the partly filled blocks."""
    manager = make_manager(
        hash_block_size=2,
        full_block_size=4,
        mamba_block_size=4,
        num_blocks=32,
        dcp_world_size=dcp_world_size,
    )
    steps = Steps(manager)

    owner = make_request("owner", [0, 0, 1, 1, 2, 2, 3], 2)
    assert steps.new_request(owner, 6)
    manager.free(owner)
    steps.end_step()

    partial_hash = owner.block_hashes[2]
    old_full = manager.block_pool.get_cached_block(partial_hash, [FULL])
    old_mamba = manager.block_pool.get_cached_block(partial_hash, [MAMBA])
    assert old_full is not None and old_mamba is not None

    replay = make_request("replay", [0, 0, 1, 1, 2, 2, 3, 3], 2)
    admission = steps.new_request(replay)
    assert admission and admission.num_hit_tokens == 6
    table = manager.get_blocks("replay").blocks
    new_full = [b for b in table[FULL] if not b.is_null][-1]
    new_mamba = [b for b in table[MAMBA] if not b.is_null][-1]
    assert (old_full[0].block_id, new_full.block_id) in steps.copies_this_step
    assert (old_mamba[0].block_id, new_mamba.block_id) in steps.copies_this_step


def test_full_block_hit_on_attention_blocks_of_this_step_is_still_shared():
    """For full attention, a hit that ends exactly on a block boundary needs
    no copy, so sharing blocks that another request fills in the same step is
    fine and stays allowed once the recurrent state is available: here the
    second request arrives one step after the first one started."""
    block_size = 16
    manager = make_manager(
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_blocks=200,
    )
    steps = Steps(manager)
    shared = [7] * (2 * block_size)
    first = make_request("first", shared + [50] * 8, block_size)
    assert steps.new_request(first, 2 * block_size)
    first.num_computed_tokens = 2 * block_size
    steps.end_step()

    second = make_request("second", shared + [60] * 8, block_size)
    admission = steps.new_request(second)
    assert admission and admission.num_hit_tokens == 2 * block_size
    first_full = [b.block_id for b in manager.get_blocks("first").blocks[FULL][:2]]
    second_full = [b.block_id for b in manager.get_blocks("second").blocks[FULL][:2]]
    assert first_full == second_full, "full attention blocks must be shared, not copied"
    assert not steps.copies_this_step
