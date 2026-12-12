"""Hidden check: host slots must be given back when a multi-pool allocation fails.

Every scenario drives the public entry points
(`HostPoolGroup.resolve_host_transfers`, `HybridCacheController.allocate_host_transfers`
and `HybridCacheController.write`) with small in-memory host pools and observes
only results: how many slots each pool has free afterwards, which host pool
`free` calls were made, what the transfer descriptors hold and which error the
caller sees. CPU only, no model, no network.
"""

import pytest
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry


class AllocBoom(Exception):
    pass


class FreeBoom(Exception):
    pass


class RecordingHostPool(LogicalHostPool):
    """A real logical host pool that records calls and can be told to fail."""

    def __init__(self, size):
        super().__init__(size=size, page_size=1)
        self.alloc_error = None  # raised by alloc() when set
        self.free_error = None  # raised by free() when set (slots stay taken)
        self.alloc_calls = 0
        self.free_calls = []  # one list of slot numbers per free() call

    def alloc(self, need_size):
        self.alloc_calls += 1
        if self.alloc_error is not None:
            raise self.alloc_error
        return super().alloc(need_size)

    def free(self, indices):
        self.free_calls.append(sorted(int(i) for i in indices))
        if self.free_error is not None:
            raise self.free_error
        return super().free(indices)


def make_group(**sizes):
    pools = {PoolName(name): RecordingHostPool(size) for name, size in sizes.items()}
    group = HostPoolGroup(
        [
            PoolEntry(
                name=name,
                host_pool=pool,
                device_pool=None,
                layer_mapper=lambda layer_id: layer_id,
                is_primary_index_anchor=name == PoolName.KV,
            )
            for name, pool in pools.items()
        ]
    )
    return group, pools


def side_transfers(*names, n=2):
    return [PoolTransfer(name=name, device_indices=torch.arange(n)) for name in names]


def make_controller(group):
    # The same minimal controller the project's own unit tests build: only the
    # two attributes the allocation path reads.
    controller = HybridCacheController.__new__(HybridCacheController)
    controller.mem_pool_host = group
    controller.write_queue = []
    return controller


def slots(t):
    return sorted(int(i) for i in t)


# --------------------------------------------------------------------------
# Behaviour that already works on the starting code and must keep working.
# --------------------------------------------------------------------------


def test_success_fills_transfers_and_keeps_slots():
    group, pools = make_group(kv=4, mamba=2, swa=2)
    primary = group.alloc(2)
    transfers = side_transfers(PoolName.MAMBA, PoolName.SWA) + [
        PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.SWA),
        PoolTransfer(name=PoolName.DRAFT, indices_from_pool=PoolName.KV),
    ]
    out = group.resolve_host_transfers(
        transfers,
        primary_device_indices=torch.arange(2),
        primary_host_indices=primary,
    )
    assert out is transfers
    assert all(t.host_indices is not None for t in transfers)
    assert transfers[2].host_indices is transfers[1].host_indices
    assert transfers[3].host_indices is primary
    assert group.available_size(PoolName.MAMBA) == 0
    assert group.available_size(PoolName.SWA) == 0
    assert all(pool.free_calls == [] for pool in pools.values())
    assert group.release_transfers(transfers) == 4
    assert group.available_size(PoolName.MAMBA) == 2
    assert group.available_size(PoolName.SWA) == 2


def test_no_space_returns_none_and_gives_slots_back():
    group, pools = make_group(kv=4, draft=2, mamba=2, swa=1)
    transfers = side_transfers(PoolName.SWA, PoolName.DRAFT, PoolName.MAMBA)
    assert group.resolve_host_transfers(transfers) is None
    assert all(t.host_indices is None for t in transfers)
    assert group.available_size(PoolName.DRAFT) == 2
    assert group.available_size(PoolName.MAMBA) == 2
    assert group.available_size(PoolName.SWA) == 1
    assert len(pools[PoolName.DRAFT].free_calls) == 1
    assert len(pools[PoolName.MAMBA].free_calls) == 1
    assert pools[PoolName.SWA].free_calls == []


def test_missing_source_pool_returns_none_and_gives_slots_back():
    group, pools = make_group(kv=4, mamba=2)
    transfers = side_transfers(PoolName.MAMBA) + [
        PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.SWA)
    ]
    assert group.resolve_host_transfers(transfers) is None
    assert transfers[0].host_indices is None
    assert group.available_size(PoolName.MAMBA) == 2
    assert len(pools[PoolName.MAMBA].free_calls) == 1


def test_write_no_space_in_side_pool_returns_none():
    group, pools = make_group(kv=4, mamba=2, swa=1)
    controller = make_controller(group)
    transfers = side_transfers(PoolName.MAMBA, PoolName.SWA)
    assert controller.write(torch.arange(2), extra_pools=transfers) is None
    assert controller.write_queue == []
    assert all(t.host_indices is None for t in transfers)
    assert group.available_size(PoolName.KV) == 4
    assert group.available_size(PoolName.MAMBA) == 2
    assert group.available_size(PoolName.SWA) == 1
    assert len(pools[PoolName.KV].free_calls) == 1
    assert len(pools[PoolName.MAMBA].free_calls) == 1


def test_write_success_queues_operation_and_keeps_slots():
    group, pools = make_group(kv=4, mamba=2)
    controller = make_controller(group)
    transfers = side_transfers(PoolName.MAMBA)
    primary = controller.write(torch.arange(2), extra_pools=transfers, flush=False)
    assert primary is not None
    assert all(pool.free_calls == [] for pool in pools.values())
    assert len(controller.write_queue) == 1
    assert controller.write_queue[0].host_indices is primary
    assert controller.write_queue[0].pool_transfers[0] is transfers[0]
    assert group.available_size(PoolName.KV) == 2
    assert group.available_size(PoolName.MAMBA) == 0


# --------------------------------------------------------------------------
# An allocation or an eviction callback raises instead of reporting "no space".
# --------------------------------------------------------------------------


@pytest.mark.parametrize("error_type", [RuntimeError, AllocBoom])
def test_eviction_callback_error_gives_slots_back(error_type):
    group, pools = make_group(kv=4, draft=2, mamba=2, swa=1)
    existing = group.alloc(2, pool=PoolName.DRAFT)
    transfers = [
        PoolTransfer(
            name=PoolName.DRAFT, device_indices=torch.arange(2), host_indices=existing
        ),
        PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2)),
        PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
    ]
    failure = error_type("host eviction failed")
    seen = []

    def evict(n):
        seen.append(n)
        raise failure

    group.get_entry(PoolName.SWA).host_evict_fn = evict

    with pytest.raises(error_type) as caught:
        group.resolve_host_transfers(transfers)

    assert caught.value is failure
    assert seen == [2]
    # Slots the caller already held before the call are not touched.
    assert transfers[0].host_indices is existing
    assert pools[PoolName.DRAFT].free_calls == []
    assert group.available_size(PoolName.DRAFT) == 0
    # Slots taken by this call are returned, once.
    assert transfers[1].host_indices is None
    assert transfers[2].host_indices is None
    assert group.available_size(PoolName.MAMBA) == 2
    assert pools[PoolName.MAMBA].free_calls == [[0, 1]]
    assert group.available_size(PoolName.SWA) == 1
    assert pools[PoolName.SWA].free_calls == []


@pytest.mark.parametrize(
    "failing", [PoolName.INDEXER, PoolName.MAMBA, PoolName.SWA]
)
def test_alloc_error_gives_earlier_slots_back(failing):
    # Allocation goes through the pools in name order: draft, indexer, mamba, swa.
    order = [PoolName.DRAFT, PoolName.INDEXER, PoolName.MAMBA, PoolName.SWA]
    group, pools = make_group(kv=4, draft=2, indexer=2, mamba=2, swa=2)
    transfers = side_transfers(
        PoolName.SWA, PoolName.MAMBA, PoolName.DRAFT, PoolName.INDEXER
    )
    failure = AllocBoom("host allocation failed")
    pools[failing].alloc_error = failure

    with pytest.raises(AllocBoom) as caught:
        group.resolve_host_transfers(transfers)

    assert caught.value is failure
    assert all(t.host_indices is None for t in transfers)
    before = order[: order.index(failing)]
    for name in order:
        assert group.available_size(name) == 2, name
        expected_frees = [[0, 1]] if name in before else []
        assert pools[name].free_calls == expected_frees, name
    assert pools[PoolName.KV].free_calls == []

    # The group is usable again: the same request succeeds once the fault is gone.
    pools[failing].alloc_error = None
    assert group.resolve_host_transfers(transfers) is transfers
    assert all(group.available_size(name) == 0 for name in order)


# --------------------------------------------------------------------------
# Giving a slot back fails while undoing.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_free", [PoolName.DRAFT, PoolName.INDEXER, PoolName.MAMBA]
)
def test_free_error_during_undo_after_alloc_error(bad_free):
    allocated = [PoolName.DRAFT, PoolName.INDEXER, PoolName.MAMBA]
    group, pools = make_group(kv=4, draft=2, indexer=2, mamba=2, swa=2)
    transfers = side_transfers(*allocated, PoolName.SWA)
    failure = AllocBoom("host allocation failed")
    cleanup_failure = FreeBoom("host free failed")
    pools[PoolName.SWA].alloc_error = failure
    pools[bad_free].free_error = cleanup_failure

    with pytest.raises((AllocBoom, FreeBoom)) as caught:
        group.resolve_host_transfers(transfers)

    # The caller sees the error that started the undo, not the one from free().
    assert caught.value is failure
    assert all(t.host_indices is None for t in transfers)
    for name in allocated:
        # Every pool is asked exactly once, including the one that fails.
        assert pools[name].free_calls == [[0, 1]], name
        expected = 0 if name == bad_free else 2
        assert group.available_size(name) == expected, name
    assert pools[PoolName.SWA].free_calls == []


@pytest.mark.parametrize(
    "bad_free", [PoolName.DRAFT, PoolName.INDEXER, PoolName.MAMBA]
)
def test_free_error_during_undo_after_no_space(bad_free):
    allocated = [PoolName.DRAFT, PoolName.INDEXER, PoolName.MAMBA]
    # swa has one slot, two are asked for: a plain "no space".
    group, pools = make_group(kv=4, draft=2, indexer=2, mamba=2, swa=1)
    transfers = side_transfers(*allocated, PoolName.SWA)
    cleanup_failure = FreeBoom("host free failed")
    pools[bad_free].free_error = cleanup_failure

    with pytest.raises(FreeBoom) as caught:
        group.resolve_host_transfers(transfers)

    assert caught.value is cleanup_failure
    assert all(t.host_indices is None for t in transfers)
    for name in allocated:
        assert pools[name].free_calls == [[0, 1]], name
        expected = 0 if name == bad_free else 2
        assert group.available_size(name) == expected, name
    assert group.available_size(PoolName.SWA) == 1
    assert pools[PoolName.SWA].free_calls == []


# --------------------------------------------------------------------------
# The controller: the primary (KV) slots belong to the same all-or-nothing step.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ["allocate_host_transfers", "write"])
@pytest.mark.parametrize("how", ["alloc", "evict"])
def test_controller_gives_primary_slots_back_on_side_error(entry, how):
    group, pools = make_group(kv=4, mamba=2, swa=1)
    controller = make_controller(group)
    transfers = side_transfers(PoolName.MAMBA, PoolName.SWA)
    failure = AllocBoom("side pool failed")
    if how == "alloc":
        pools[PoolName.SWA].alloc_error = failure
    else:

        def evict(n):
            raise failure

        group.get_entry(PoolName.SWA).host_evict_fn = evict

    with pytest.raises(AllocBoom) as caught:
        if entry == "write":
            controller.write(torch.arange(2), extra_pools=transfers)
        else:
            controller.allocate_host_transfers(torch.arange(2), transfers)

    assert caught.value is failure
    assert controller.write_queue == []
    assert all(t.host_indices is None for t in transfers)
    assert group.available_size(PoolName.KV) == 4
    assert group.available_size(PoolName.MAMBA) == 2
    assert group.available_size(PoolName.SWA) == 1
    assert pools[PoolName.KV].free_calls == [[0, 1]]
    assert pools[PoolName.MAMBA].free_calls == [[0, 1]]
    assert pools[PoolName.SWA].free_calls == []

    # Nothing leaked: a later write of the full primary pool still fits.
    if how == "alloc":
        pools[PoolName.SWA].alloc_error = None
    group.get_entry(PoolName.SWA).host_evict_fn = None
    ok = side_transfers(PoolName.MAMBA)
    assert (
        controller.allocate_host_transfers(torch.arange(4), ok) is not None
    )
    assert group.available_size(PoolName.KV) == 0


def test_controller_reports_original_error_when_primary_free_fails():
    group, pools = make_group(kv=4, mamba=2, swa=2)
    controller = make_controller(group)
    transfers = side_transfers(PoolName.MAMBA, PoolName.SWA)
    failure = AllocBoom("side pool failed")
    cleanup_failure = FreeBoom("primary free failed")
    pools[PoolName.SWA].alloc_error = failure
    pools[PoolName.KV].free_error = cleanup_failure

    with pytest.raises((AllocBoom, FreeBoom)) as caught:
        controller.write(torch.arange(2), extra_pools=transfers)

    assert caught.value is failure
    assert controller.write_queue == []
    assert all(t.host_indices is None for t in transfers)
    assert pools[PoolName.KV].free_calls == [[0, 1]]
    assert pools[PoolName.MAMBA].free_calls == [[0, 1]]
    assert group.available_size(PoolName.MAMBA) == 2
    assert group.available_size(PoolName.SWA) == 2
