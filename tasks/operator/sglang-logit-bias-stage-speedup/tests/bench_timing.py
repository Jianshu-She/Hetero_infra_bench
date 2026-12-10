"""Hidden speed check for the logit_bias stage.

Measures, in one process on one GPU, the frozen starting code ("baseline",
`baseline_logit_bias.py`) and the code in the repository under test
("candidate") on the same inputs, alternately.

One timed call = one decode step's logit_bias stage:

    rows = store.gather(slots, offsets, counts)
    rows.apply(logits, rows_per_request)
    torch.cuda.synchronize()

so the time covers both the Python/launch cost on the host and the GPU work.

For every input shape and every repetition:
  * WARMUP untimed calls of each implementation (compiles anything lazy),
  * ROUNDS rounds; in each round CALLS timed calls of one implementation, then
    CALLS of the other; the order flips every round,
  * the per-call median over ROUNDS * CALLS calls is that repetition's time.
The whole comparison is repeated REPS times. Speed-up = baseline median /
candidate median. A repetition's score is the geometric mean of the speed-ups
over all shapes.

PASS needs both:
  * median over repetitions of the score          >= --threshold
  * every shape's median-over-repetitions speed-up >= --shape-threshold
and, after every repetition, the candidate's logits must be bit-identical to
the baseline's (both made exactly the same sequence of calls), so work cannot
be skipped inside the timed loop. Every call receives freshly allocated
`offsets` / `counts` tensors, so results cannot be remembered by input identity.

Exit code 0 = pass, 1 = fail.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

import baseline_logit_bias as baseline

# name, requests in the batch, entries per request (int, or "mixed"),
# rows_per_request, logits dtype, vocabulary size
SHAPES = [
    ("bs1_3entries_rpr1_fp32", 1, 3, 1, torch.float32, 128256),
    ("bs16_3entries_rpr1_fp32", 16, 3, 1, torch.float32, 128256),
    ("bs64_3entries_rpr4_bf16", 64, 3, 4, torch.bfloat16, 128256),
    # Not mentioned in the instruction:
    ("bs8_mixed_rpr2_fp16", 8, "mixed", 2, torch.float16, 32000),
    ("bs128_mixed_rpr1_fp32", 128, "mixed", 1, torch.float32, 151936),
    ("bs256_20entries_rpr1_bf16", 256, 20, 1, torch.bfloat16, 50257),
]
NUM_BATCHES = 4  # different slot orders cycled through, per shape
WARMUP, ROUNDS, CALLS = 30, 6, 50


def _raw(rng, vocab, count):
    keys = rng.choice(vocab, count, replace=False)
    return {str(int(k)): float(v) for k, v in zip(keys, rng.standard_normal(count))}


class Case:
    """One input shape: a store per implementation with identical contents,
    NUM_BATCHES batches, and a logits tensor per implementation."""

    def __init__(self, shape, impls, seed):
        self.name, bs, per_req, self.rpr, dtype, vocab = shape
        rng = np.random.default_rng(seed)
        num_slots = 2 * bs
        raw = []
        for _ in range(num_slots):
            if per_req == "mixed":
                u = rng.random()
                if u < 0.25:
                    raw.append(None)
                elif u < 0.35:
                    raw.append({})
                elif u < 0.95:
                    raw.append(_raw(rng, vocab, int(rng.integers(1, 41))))
                else:
                    raw.append(_raw(rng, vocab, int(rng.integers(300, 601))))
            else:
                raw.append(_raw(rng, vocab, per_req))
        if raw[0] is None:
            raw[0] = _raw(rng, vocab, 3)
        rewritten = rng.choice(num_slots, num_slots // 2, replace=False).tolist()
        raw2 = [raw[s] if raw[s] is None else _raw(rng, vocab, len(raw[s])) for s in rewritten]
        orders = [
            np.concatenate([[0], 1 + rng.permutation(num_slots - 1)])[:bs]
            for _ in range(NUM_BATCHES)
        ]
        self.pristine = (torch.randn(bs * self.rpr, vocab) * 4).to(dtype).cuda()
        self.state = {}
        for key, impl in impls.items():
            store = impl.LogitBiasStore(num_slots, "cuda")
            conv = lambda rs: [None if r is None else impl.LogitBiasEntries.parse(r) for r in rs]
            store.write(list(range(num_slots)), conv(raw))
            store.write(rewritten, conv(raw2))  # leaves dead runs / compacts
            batches = []
            for slots in orders:
                offsets = torch.tensor(store.offsets_host[slots], dtype=torch.int32).cuda()
                counts = torch.tensor(store.counts_host[slots], dtype=torch.int32).cuda()
                batches.append((slots, offsets, counts))
            self.state[key] = dict(store=store, batches=batches, logits=None, n=0)

    def reset(self):
        for st in self.state.values():
            st["logits"] = self.pristine.clone()
            st["n"] = 0

    def run(self, key, calls, timed):
        st = self.state[key]
        store, batches, logits, rpr = st["store"], st["batches"], st["logits"], self.rpr
        out = []
        for _ in range(calls):
            slots, offsets, counts = batches[st["n"] % NUM_BATCHES]
            st["n"] += 1
            # Fresh tensor objects every call (made outside the timed region), so
            # remembering results by input identity does not help.
            offsets, counts = offsets.clone(), counts.clone()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rows = store.gather(slots, offsets, counts)
            rows.apply(logits, rpr)
            torch.cuda.synchronize()
            out.append(time.perf_counter() - t0)
        return out if timed else None

    def outputs_identical(self):
        a = self.state["baseline"]["logits"].contiguous()
        b = self.state["candidate"]["logits"].contiguous()
        return a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def gpu_report():
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        q = f"nvidia-smi unavailable: {e}"
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--shape-threshold", type=float, required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--self", action="store_true",
                    help="noise run: time the frozen starting code against a second copy of itself")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    assert args.reps >= 5

    if args.self:
        import importlib.util
        spec = importlib.util.spec_from_file_location("baseline_copy2", baseline.__file__)
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
    else:
        from sglang.srt.sampling import logit_bias as candidate
    impls = {"baseline": baseline, "candidate": candidate}

    print("GPU in use:", torch.cuda.get_device_name(0))
    print("torch", torch.__version__, "| candidate module:", candidate.__file__)
    print("nvidia-smi (all GPUs):\n" + gpu_report())

    cases = [Case(s, impls, seed=1000 + i) for i, s in enumerate(SHAPES)]
    speedups = {c.name: [] for c in cases}
    times = {c.name: [] for c in cases}
    scores, identical = [], True
    for rep in range(args.reps):
        for c in cases:
            c.reset()
            for key in impls:
                c.run(key, WARMUP, timed=False)
            t = {"baseline": [], "candidate": []}
            for rnd in range(ROUNDS):
                order = ["baseline", "candidate"] if rnd % 2 == 0 else ["candidate", "baseline"]
                for key in order:
                    t[key] += c.run(key, CALLS, timed=True)
            mb, mc = statistics.median(t["baseline"]), statistics.median(t["candidate"])
            speedups[c.name].append(mb / mc)
            times[c.name].append((mb * 1e6, mc * 1e6))
            if not c.outputs_identical():
                identical = False
                print(f"rep {rep} {c.name}: candidate logits differ from baseline after the timed calls")
        score = math.exp(sum(math.log(speedups[c.name][rep]) for c in cases) / len(cases))
        scores.append(score)
        print(f"rep {rep}: score (geometric mean speed-up) = {score:.3f}   "
              + "  ".join(f"{speedups[c.name][rep]:.2f}" for c in cases))

    print("\nper shape (median over repetitions): baseline us -> candidate us, speed-up [min..max]")
    shape_med = {}
    for c in cases:
        s = speedups[c.name]
        shape_med[c.name] = statistics.median(s)
        mb = statistics.median(x[0] for x in times[c.name])
        mc = statistics.median(x[1] for x in times[c.name])
        print(f"  {c.name:28s} {mb:8.1f} -> {mc:8.1f}   {shape_med[c.name]:.3f}x  [{min(s):.3f}..{max(s):.3f}]")
    final = statistics.median(scores)
    worst = min(shape_med.values())
    print(f"\nscore per repetition: {[round(s, 3) for s in scores]}")
    print(f"final score (median) = {final:.3f}  (min {min(scores):.3f}, max {max(scores):.3f}); "
          f"threshold {args.threshold}")
    print(f"slowest shape speed-up = {worst:.3f}; shape threshold {args.shape_threshold}")
    ok = identical and final >= args.threshold and worst >= args.shape_threshold
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(scores=scores, final=final, speedups=speedups, times_us=times,
                           outputs_identical=identical, passed=ok), f, indent=1)
    print("TIMING CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
