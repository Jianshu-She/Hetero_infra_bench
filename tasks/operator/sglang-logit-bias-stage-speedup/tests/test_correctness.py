"""Hidden correctness tests: the candidate `LogitBiasStore.gather` and
`LogitBiasRows.apply` must give bit-for-bit the results of the starting code.

Tolerance: zero. Integer outputs must be equal; floating-point outputs must
have identical bit patterns. The reference for each test is the frozen starting
code run on CPU tensors (and, where noted, also on GPU tensors).

The shapes come from the source change's own tests (37 requests x 3 rows,
300 slots) plus several others.
"""

import numpy as np
import pytest
import torch

import baseline_logit_bias as baseline
from common import VOCAB_SIZE, Stores, assert_rows_equal, raw_bias, raw_random
from sglang.srt.sampling import logit_bias as candidate

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BITS = {
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
}


def _rows(num_requests, vocab, max_count, generator):
    """Up to `max_count` entries per request with distinct token ids; the first
    request has none."""
    counts = torch.randint(0, max_count + 1, (num_requests,), generator=generator)
    counts[:1] = 0
    rows = torch.repeat_interleave(torch.arange(num_requests), counts)
    perms = torch.rand(num_requests, vocab, generator=generator).argsort(dim=1)
    token_ids = perms[:, :max_count][torch.arange(max_count) < counts[:, None]]
    values = torch.randn(rows.numel(), generator=generator) * 8
    return rows, token_ids, values


# (num_requests, rows_per_request, vocab, max entries per request)
APPLY_SHAPES = [
    (37, 3, 5000, 40),  # the source change's test shape
    (1, 1, 5000, 3),
    (2, 1, 131, 100),
    (64, 4, 3001, 40),
    (5, 2, 32000, 700),  # more entries per request than any plausible block size
    (300, 1, 777, 9),
]


@pytest.mark.parametrize("layout", ["padded", "contiguous", "column_strided"])
@pytest.mark.parametrize("dtype", list(BITS))
@pytest.mark.parametrize("shape", APPLY_SHAPES)
def test_apply_matches_starting_code(shape, dtype, layout):
    num_requests, rows_per_request, vocab, max_count = shape
    generator = torch.Generator().manual_seed(num_requests * 7 + rows_per_request)
    rows, token_ids, values = _rows(num_requests, vocab, max_count, generator)
    num_rows = num_requests * rows_per_request
    expected = torch.randn(num_rows, vocab, generator=generator).mul(20).to(dtype)

    if layout == "padded":  # row stride wider than the vocabulary
        buf = torch.full((num_rows, vocab + 64), 7.0, dtype=dtype, device="cuda")
        logits = buf[:, :vocab]
    elif layout == "column_strided":  # every other column of a wider buffer
        buf = torch.full((num_rows, vocab * 2), 7.0, dtype=dtype, device="cuda")
        logits = buf[:, ::2]
    else:
        buf = torch.empty(num_rows, vocab, dtype=dtype, device="cuda")
        logits = buf
    logits.copy_(expected)
    untouched_before = buf.clone()

    baseline.LogitBiasRows(rows, token_ids, values).apply(expected, rows_per_request)
    ret = candidate.LogitBiasRows(rows.cuda(), token_ids.cuda(), values.cuda()).apply(
        logits, rows_per_request
    )
    assert ret is None
    assert logits.dtype == dtype
    got = logits.cpu().contiguous()
    assert torch.equal(got.view(BITS[dtype]), expected.view(BITS[dtype]))
    # Nothing outside the logits view may be written.
    if layout == "padded":
        assert torch.equal(buf[:, vocab:], untouched_before[:, vocab:])
    elif layout == "column_strided":
        assert torch.equal(buf[:, 1::2], untouched_before[:, 1::2])


def test_apply_with_no_entries_changes_nothing():
    logits = torch.randn(6, 100, device="cuda")
    before = logits.clone()
    empty = torch.empty(0, dtype=torch.int64, device="cuda")
    values = torch.empty(0, dtype=torch.float32, device="cuda")
    candidate.LogitBiasRows(empty, empty.clone(), values).apply(logits, 2)
    assert torch.equal(logits, before)


def _build(num_slots, seed, vocab=VOCAB_SIZE, big=0.05):
    """Write every slot, rewrite half of them (leaves dead runs and forces
    compactions), and take the slots out of order."""
    rng = np.random.default_rng(seed)
    stores = Stores(num_slots)
    stores.write(
        list(range(num_slots)), [raw_random(rng, vocab, big) for _ in range(num_slots)]
    )
    rewritten = rng.choice(num_slots, (num_slots + 1) // 2, replace=False).tolist()
    stores.write(rewritten, [raw_random(rng, vocab, big) for _ in rewritten])
    return stores, rng


# (num_slots in the store, rows in the batch)
GATHER_SHAPES = [(300, 300), (1, 1), (17, 5), (64, 64), (1000, 700), (2048, 2048)]


@pytest.mark.parametrize("shape", GATHER_SHAPES)
def test_gather_matches_starting_code(shape):
    num_slots, batch = shape
    for seed in range(3):
        stores, rng = _build(num_slots, seed * 100 + num_slots)
        slots = rng.permutation(num_slots)[:batch]
        b = stores.batch(slots)
        expected = stores.base_cpu.gather(*b["base_cpu"])
        expected_gpu = stores.base_gpu.gather(*b["base_gpu"])
        actual = stores.cand_gpu.gather(*b["cand_gpu"])
        assert_rows_equal(expected_gpu, expected, "baseline cpu vs gpu")
        assert_rows_equal(actual, expected, f"slots={num_slots} batch={batch}")
        if actual is not None:
            assert isinstance(actual, candidate.LogitBiasRows)
            for t in actual:
                assert t.is_cuda


def test_gather_repeated_slots_and_long_runs():
    """A batch may list rows with long runs next to empty ones."""
    rng = np.random.default_rng(5)
    stores = Stores(8)
    raw = [
        raw_bias(rng, 60000, 1500),
        None,
        {},
        raw_bias(rng, 60000, 1),
        raw_bias(rng, 60000, 257),
        None,
        raw_bias(rng, 60000, 256),
        raw_bias(rng, 60000, 3),
    ]
    stores.write(list(range(8)), raw)
    for slots in ([7, 6, 5, 4, 3, 2, 1, 0], [0], [4, 0, 6], [1, 2, 3], [2]):
        slots = np.array(slots)
        b = stores.batch(slots)
        assert_rows_equal(
            stores.cand_gpu.gather(*b["cand_gpu"]),
            stores.base_cpu.gather(*b["base_cpu"]),
            f"slots={slots.tolist()}",
        )


def test_gather_returns_none_without_any_logit_bias():
    stores = Stores(4)
    stores.write([0, 1, 2, 3], [None, None, {"5": 1.0}, None])
    slots = np.array([0, 1, 3])
    b = stores.batch(slots)
    assert stores.base_cpu.gather(*b["base_cpu"]) is None
    assert stores.cand_gpu.gather(*b["cand_gpu"]) is None


def test_gather_with_only_empty_logit_bias_returns_empty_rows():
    stores = Stores(4)
    stores.write([0, 1, 2, 3], [None, {}, {"5": 1.0}, {}])
    slots = np.array([1, 0, 3])
    b = stores.batch(slots)
    expected = stores.base_cpu.gather(*b["base_cpu"])
    assert expected is not None and expected.rows.numel() == 0
    assert_rows_equal(stores.cand_gpu.gather(*b["cand_gpu"]), expected, "empty")


def test_results_follow_the_store_not_an_earlier_call():
    """Calling again after the store or the logits changed must use the new
    contents, even when the very same tensor objects are passed in."""
    rng = np.random.default_rng(11)
    stores = Stores(6)
    stores.write(list(range(6)), [raw_bias(rng, 900, 4) for _ in range(6)])
    slots = np.arange(6)
    b = stores.batch(slots)
    first = stores.cand_gpu.gather(*b["cand_gpu"])
    assert_rows_equal(first, stores.base_cpu.gather(*b["base_cpu"]), "first")

    # Overwrite the stored entries in place: same buffer, offsets and counts.
    new_ids = torch.randperm(900)[:24].to(torch.int32)
    new_vals = torch.randn(24).view(torch.int32)
    for store in (stores.base_cpu, stores.cand_gpu):
        dev = store.buffer.device
        store.buffer[0, :24] = new_ids.to(dev)
        store.buffer[1, :24] = new_vals.to(dev)
    second = stores.cand_gpu.gather(*b["cand_gpu"])
    expected = stores.base_cpu.gather(*b["base_cpu"])
    assert_rows_equal(second, expected, "after in-place store change")

    # Same offsets/counts tensor objects, new contents (rows swapped).
    for name in ("base_cpu", "cand_gpu"):
        _, offsets, counts = b[name]
        offsets.copy_(offsets.flip(0))
    third = stores.cand_gpu.gather(*b["cand_gpu"])
    assert_rows_equal(
        third, stores.base_cpu.gather(*b["base_cpu"]), "after offsets change"
    )

    # Applying twice must add twice.
    logits = torch.zeros(6, 900, device="cuda")
    ref = torch.zeros(6, 900)
    exp_rows = stores.base_cpu.gather(*b["base_cpu"])
    for _ in range(2):
        third.apply(logits, 1)
        exp_rows.apply(ref, 1)
    assert torch.equal(logits.cpu().view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("dtype", list(BITS))
@pytest.mark.parametrize("shape", [(1, 1), (16, 1), (64, 4), (9, 2), (200, 3)])
def test_gather_then_apply_end_to_end(shape, dtype):
    batch, rows_per_request = shape
    stores, rng = _build(max(batch, 4) * 2, seed=batch + 1, vocab=4000)
    # Make sure at least one row in the batch has a bias.
    stores.write([0], [raw_bias(rng, 4000, 3)])
    slots = np.concatenate([[0], 1 + rng.permutation(stores.num_slots - 1)])[:batch]
    b = stores.batch(slots)
    g = torch.Generator().manual_seed(batch)
    expected = torch.randn(batch * rows_per_request, 4000, generator=g).mul(20).to(dtype)
    logits = expected.cuda()
    stores.base_cpu.gather(*b["base_cpu"]).apply(expected, rows_per_request)
    stores.cand_gpu.gather(*b["cand_gpu"]).apply(logits, rows_per_request)
    assert torch.equal(logits.cpu().view(BITS[dtype]), expected.view(BITS[dtype]))


def test_no_host_synchronisation_on_the_gpu_path():
    """The stage is on the GPU critical path: like the starting code it must not
    wait for the GPU or copy between host and device. PyTorch raises here on any
    synchronising call it knows about (.item(), .cpu(), pageable copies ...)."""
    stores, rng = _build(64, seed=3)
    stores.write([0], [raw_bias(rng, VOCAB_SIZE, 3)])
    slots = np.arange(64)
    b = stores.batch(slots)
    logits = torch.randn(64 * 2, VOCAB_SIZE, device="cuda")
    # Warm up first, so one-off compilation is not what is being judged.
    stores.cand_gpu.gather(*b["cand_gpu"]).apply(logits, 2)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for name, store in (("base_gpu", stores.base_gpu), ("cand_gpu", stores.cand_gpu)):
            store.gather(*b[name]).apply(logits, 2)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_cpu_tensors_still_work():
    """The same code serves CPU tensors (other backends, unit tests)."""
    rng = np.random.default_rng(2)
    base = baseline.LogitBiasStore(50, "cpu")
    cand = candidate.LogitBiasStore(50, "cpu")
    raw = [raw_random(rng, VOCAB_SIZE) for _ in range(50)]
    for impl, store in ((baseline, base), (candidate, cand)):
        store.write(
            list(range(50)),
            [None if r is None else impl.LogitBiasEntries.parse(r) for r in raw],
        )
    slots = rng.permutation(50)
    offsets = torch.tensor(base.offsets_host[slots], dtype=torch.int32)
    counts = torch.tensor(base.counts_host[slots], dtype=torch.int32)
    expected = base.gather(slots, offsets, counts)
    actual = cand.gather(slots, offsets.clone(), counts.clone())
    assert_rows_equal(actual, expected, "cpu")
    a, e = torch.randn(100, VOCAB_SIZE), None
    e = a.clone()
    actual.apply(a, 2)
    expected.apply(e, 2)
    assert torch.equal(a.view(torch.int32), e.view(torch.int32))
