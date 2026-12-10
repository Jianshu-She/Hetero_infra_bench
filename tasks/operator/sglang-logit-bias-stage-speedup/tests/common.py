"""Shared helpers for the hidden check.

"baseline" is a frozen, unmodified copy of the starting code
(`baseline_logit_bias.py`, the file `python/sglang/srt/sampling/logit_bias.py`
at the base commit). "candidate" is whatever the repository under test
currently contains.
"""

from typing import List, Optional

import numpy as np
import torch

import baseline_logit_bias as baseline
from sglang.srt.sampling import logit_bias as candidate

VOCAB_SIZE = 5000


def random_entries(rng: np.random.Generator, impl, vocab: int, big: float = 0.05):
    """None (request has no logit_bias), an empty one, or up to 600 entries."""
    kind = rng.random()
    if kind < 0.3:
        return None
    count = 0 if kind < 0.4 else int(rng.integers(1, 600 if kind > 1 - big else 8))
    return make_entries(rng, impl, vocab, count)


def make_entries(rng: np.random.Generator, impl, vocab: int, count: int):
    keys = rng.choice(vocab, count, replace=False)
    values = rng.standard_normal(count) * 8
    return impl.LogitBiasEntries.parse(
        {str(int(k)): float(v) for k, v in zip(keys, values)}
    )


class Stores:
    """The same sequence of writes applied to a baseline store on the CPU, a
    baseline store on the GPU and a candidate store on the GPU."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self.base_cpu = baseline.LogitBiasStore(num_slots, "cpu")
        self.base_gpu = baseline.LogitBiasStore(num_slots, "cuda")
        self.cand_gpu = candidate.LogitBiasStore(num_slots, "cuda")

    def write(self, slots: List[int], raw: List[Optional[dict]]):
        def conv(impl):
            return [None if r is None else impl.LogitBiasEntries.parse(r) for r in raw]

        self.base_cpu.write(slots, conv(baseline))
        self.base_gpu.write(slots, conv(baseline))
        self.cand_gpu.write(slots, conv(candidate))

    def batch(self, slots: np.ndarray):
        """(slots, offsets, counts) for each store; offsets/counts are int32
        tensors on the store's device, as the sampling table would supply."""
        out = {}
        for name in ("base_cpu", "base_gpu", "cand_gpu"):
            store = getattr(self, name)
            dev = store.buffer.device
            offsets = torch.tensor(store.offsets_host[slots], dtype=torch.int32).to(dev)
            counts = torch.tensor(store.counts_host[slots], dtype=torch.int32).to(dev)
            out[name] = (slots, offsets, counts)
        return out


def raw_bias(rng: np.random.Generator, vocab: int, count: int) -> dict:
    keys = rng.choice(vocab, count, replace=False)
    return {str(int(k)): float(v) for k, v in zip(keys, rng.standard_normal(count) * 8)}


def raw_random(rng: np.random.Generator, vocab: int, big: float = 0.05):
    kind = rng.random()
    if kind < 0.3:
        return None
    count = 0 if kind < 0.4 else int(rng.integers(1, 600 if kind > 1 - big else 8))
    return raw_bias(rng, vocab, count)


def assert_rows_equal(actual, expected, where=""):
    """Bit-for-bit comparison of two LogitBiasRows (dtype, shape, contents)."""
    assert (actual is None) == (expected is None), f"{where}: None mismatch"
    if actual is None:
        return
    for name in ("rows", "token_ids", "values"):
        a, e = getattr(actual, name), getattr(expected, name)
        assert a.dtype == e.dtype, f"{where}: {name} dtype {a.dtype} != {e.dtype}"
        assert a.shape == e.shape, f"{where}: {name} shape {a.shape} != {e.shape}"
        a8 = a.detach().cpu().contiguous().view(torch.uint8)
        e8 = e.detach().cpu().contiguous().view(torch.uint8)
        assert torch.equal(a8, e8), f"{where}: {name} differs"
