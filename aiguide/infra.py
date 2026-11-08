"""Large-scale inference infrastructure (chapter: Large-Scale Inference Infrastructure).

Builds on the roofline model of the inference chapter and the hypothetical GPU G (300 TFLOP/s, 2 TB/s, 80 GB, 2 dollars
per hour). Every result is either a closed form or a simulation checked against one: KV-cache memory waste of contiguous
and paged allocation, a step-level continuous-batching scheduler, tensor-parallel decode latency, the cost of input and
output tokens, hardware choice by workload shape, and the load amplification of retries. Requires numpy.
"""
import math

import numpy as np


# ---------------------------------------------- listings
def blocks_needed(tokens, block):
    """Paged KV cache: blocks for a sequence of `tokens` tokens."""
    return -(-tokens // block)                   # ceiling division


def tp_decode_ms(weight_bytes, layers, t, bw, link_bw, alpha,
                 act_bytes):
    """Decode step with t-way tensor parallelism: read 1/t of the
    weights, plus two ring all-reduces per layer."""
    read = weight_bytes / t / bw
    ring = 2 * (t - 1) * alpha + 2 * (t - 1) / t * act_bytes / link_bw
    comm = 2 * layers * ring if t > 1 else 0.0
    return 1e3 * (read + comm)


def cost_per_million(seconds_per_token, dollars_per_hour):
    """Dollars per million tokens for one GPU busy all the time."""
    return dollars_per_hour / 3600 * seconds_per_token * 1e6


def expected_attempts(fail, retries):
    """Attempts per request when each fails with prob. `fail`
    and is retried up to `retries` times."""
    return sum(fail ** i for i in range(retries + 1))


# ---------------------------------------------- the model and GPU of the inference chapter
GPU_G = {"flops": 300e12, "bw": 2e12, "mem": 80e9, "price": 2.0}
N_PARAMS = 6.7e9
W_BYTES = 2 * N_PARAMS                          # float16 weights
KV_PER_TOKEN = 2 * 32 * 32 * 128 * 2            # bytes: K and V, 32 layers, 32 heads, d_head 128, float16


def kv_capacity_tokens(mem: float = 80e9, weights: float = W_BYTES, kv_per_token: float = KV_PER_TOKEN) -> int:
    """Tokens of KV cache that fit next to the weights."""
    return int((mem - weights) // kv_per_token)


# ---------------------------------------------- section 1: memory waste and a continuous-batching scheduler
def sample_requests(n: int, seed: int = 0, max_len: int = 2048) -> list:
    """Prompt length uniform on [64, 512]; output length geometric with mean 256, capped so prompt + output <= max_len."""
    rng = np.random.default_rng(seed)
    prompts = rng.integers(64, 513, n)
    outs = np.minimum(rng.geometric(1 / 256, n), max_len - prompts)
    return list(zip(prompts.tolist(), outs.tolist()))


def waste_closed_form(block: int) -> float:
    """Expected unused slots in the last block when the length is uniform modulo the block size: (block - 1) / 2."""
    return (block - 1) / 2


def internal_waste(requests, block: int) -> float:
    """Mean unused slots of the last block at the end of each request (prompt + output tokens)."""
    return float(np.mean([blocks_needed(p + o, block) * block - (p + o) for p, o in requests]))


def schedule(requests, capacity: int, policy: str, block: int = 16, max_len: int = 2048, steps: int = 6000,
             watermark: float = 0.0) -> dict:
    """Step-level continuous batching on a fixed KV budget (in token slots) with an unbounded queue.

    contiguous: a request is admitted only if max_len slots can be reserved; it never runs out.
    paged: a request is admitted if blocks for its prompt plus one token are free; when a running sequence needs a new
    block and none is free, the most recently admitted sequence is preempted (its blocks freed, it rejoins the front of
    the queue and later recomputes its prompt and the tokens generated so far). watermark: paged admission also keeps this
    fraction of the budget free, leaving room for running sequences to grow.
    Each step every running sequence produces one token. Returns mean batch, tokens per step, mean used fraction of the
    budget (slots holding real tokens), preemptions and completed requests."""
    queue = list(requests)
    running = []                                 # [prompt, out_total, generated, slots_held]
    free = capacity
    produced = used_sum = batch_sum = 0
    preempt = done = recomputed = 0
    for _ in range(steps):
        # admit in order while memory allows
        while queue:
            p, o = queue[0][:2]
            g0 = queue[0][2] if len(queue[0]) > 2 else 0
            need = max_len if policy == "contiguous" else blocks_needed(p + g0 + 1, block) * block
            reserve = watermark * capacity if policy == "paged" else 0
            if need > free - reserve:
                break
            recomputed += p + g0 if g0 else 0
            queue.pop(0)
            free -= need
            running.append([p, o, g0, need])
        # every running sequence generates one token; paged sequences may need a new block
        i = 0
        while i < len(running):
            seq = running[i]
            if policy == "paged":
                need = blocks_needed(seq[0] + seq[2] + 1, block) * block
                while need > seq[3] and free < block and len(running) > 1:
                    victim = running.pop()               # newest sequence
                    free += victim[3]
                    queue.insert(0, (victim[0], victim[1], victim[2]))
                    preempt += 1
                    if victim is seq:
                        break
                if seq not in running:
                    continue
                if need > seq[3]:
                    if free < block:
                        i += 1
                        continue                          # cannot grow this step
                    free -= block
                    seq[3] += block
            seq[2] += 1
            produced += 1
            i += 1
        finished = [s for s in running if s[2] >= s[1]]
        for s in finished:
            free += s[3]
            done += 1
        running = [s for s in running if s[2] < s[1]]
        batch_sum += len(running) + len(finished)
        used_sum += sum(s[0] + s[2] for s in running)
    return {"batch": batch_sum / steps, "tokens_per_step": produced / steps, "used": used_sum / steps / capacity,
            "preemptions": preempt, "done": done, "recomputed_per_step": recomputed / steps}


def tpot_seconds(batch: float, mean_context: float, weights: float = W_BYTES, bw: float = 2e12,
                 flops: float = 300e12) -> float:
    """Roofline decode step: the larger of reading the weights and every sequence's KV cache, and 2 N FLOPs per
    sequence at peak."""
    return max((weights + batch * mean_context * KV_PER_TOKEN) / bw, 2 * N_PARAMS * batch / flops)


def memory_table(seed: int = 0) -> dict:
    """Section 1 numbers: capacity, waste by block size, scheduler results for contiguous and paged allocation."""
    reqs = sample_requests(20000, seed)
    cap = kv_capacity_tokens()
    out = {"capacity": cap, "contig_max_batch": cap // 2048,
           "mean_len": float(np.mean([p + o for p, o in reqs]))}
    out["waste"] = {b: (internal_waste(reqs, b), waste_closed_form(b)) for b in (1, 8, 16, 32, 128)}
    for name, pol, wm in (("contiguous", "contiguous", 0.0), ("paged", "paged", 0.0), ("paged_wm", "paged", 0.1)):
        r = schedule(reqs, cap, pol, watermark=wm)
        ctx = r["used"] * cap / max(r["batch"], 1e-9)
        step = tpot_seconds(r["batch"], ctx)
        redo = r["recomputed_per_step"] * prefill_seconds_per_token()
        r["mean_context"] = ctx
        r["tpot_ms"] = 1e3 * step
        r["recompute_ms"] = 1e3 * redo
        r["tokens_per_s"] = r["tokens_per_step"] / (step + redo)
        out[name] = r
    return out


def prefix_sharing(prompt: int, output: int, n: int, block: int = 16) -> dict:
    """KV slots for n parallel samples of one prompt: separate copies against shared prompt blocks (copy-on-write of the
    last, partially filled prompt block for each sample)."""
    separate = n * blocks_needed(prompt + output, block) * block
    full_prompt_blocks = prompt // block
    tail = prompt - full_prompt_blocks * block
    shared = full_prompt_blocks * block + n * blocks_needed(tail + output, block) * block
    return {"separate": separate, "shared": shared, "saving": 1 - shared / separate}


# ---------------------------------------------- section 2: tensor parallelism for serving
BIG = {"params": 70e9, "layers": 80, "hidden": 8192}           # an illustrative 70-billion-parameter model
LINK = {"bw": 300e9, "alpha": 5e-6}                              # illustrative intra-node link


def tp_table(batch: int = 1, ts=(2, 4, 8)) -> dict:
    """Decode latency of the 70B model with t-way tensor parallelism on GPUs G, and the weights per GPU."""
    wb = 2 * BIG["params"]
    act = 2 * batch * BIG["hidden"]
    out = {}
    for t in ts:
        read = 1e3 * wb / t / GPU_G["bw"]
        total = tp_decode_ms(wb, BIG["layers"], t, GPU_G["bw"], LINK["bw"], LINK["alpha"], act)
        out[t] = {"weights_gb": wb / t / 1e9, "read_ms": read, "comm_ms": total - read, "total_ms": total,
                  "gpu_ms_per_token": t * total}
    return out


# ---------------------------------------------- section 3: cost of input and output tokens
def prefill_seconds_per_token(n_params: float = N_PARAMS, flops: float = 300e12, mfu: float = 0.5) -> float:
    """Compute-bound prefill: 2 N FLOPs per input token at the given utilization."""
    return 2 * n_params / (flops * mfu)


def decode_batch_limits(slo_s: float, mean_context: float, weights: float = W_BYTES, bw: float = 2e12,
                        mem: float = 80e9, kv_per_token: float = KV_PER_TOKEN) -> dict:
    """Largest batch allowed by the TPOT SLO and by KV memory (each sequence holds mean_context tokens)."""
    by_slo = int((slo_s * bw - weights) // (mean_context * kv_per_token))
    by_mem = int((mem - weights) // (mean_context * kv_per_token))
    return {"slo": by_slo, "memory": by_mem, "batch": max(1, min(by_slo, by_mem)),
            "binding": "slo" if by_slo <= by_mem else "memory"}


def token_costs(slo_s: float = 0.05, mean_context: float = 1024, kv_per_token: float = KV_PER_TOKEN,
                weights: float = W_BYTES, price: float = 2.0) -> dict:
    """Dollars per million input and output tokens on GPU G for the 6.7B model."""
    lim = decode_batch_limits(slo_s, mean_context, weights=weights, kv_per_token=kv_per_token)
    b = lim["batch"]
    step = max((weights + b * mean_context * kv_per_token) / 2e12, 2 * N_PARAMS * b / 300e12)
    out_s = step / b
    in_s = prefill_seconds_per_token()
    return {**lim, "tpot_ms": 1e3 * step, "out_tok_s": b / step, "in_cost": cost_per_million(in_s, price),
            "out_cost": cost_per_million(out_s, price), "ratio": out_s / in_s}


def cost_by_batch(batches=(1, 8, 32, 64), mean_context: float = 1024) -> dict:
    out = {}
    for b in batches:
        step = (W_BYTES + b * mean_context * KV_PER_TOKEN) / 2e12
        out[b] = {"tpot_ms": 1e3 * step, "cost": cost_per_million(step / b, 2.0)}
    return out


# ---------------------------------------------- section 4: hardware choice by workload shape
GPUS = {"G": {"flops": 300e12, "bw": 2e12, "mem": 80e9, "price": 2.0},
        "H": {"flops": 700e12, "bw": 4.8e12, "mem": 141e9, "price": 4.0},
        "L": {"flops": 200e12, "bw": 0.6e12, "mem": 48e9, "price": 0.8}}
WORKLOADS = {"classify": (2000, 1), "summary": (6000, 200), "chat": (500, 300)}


def request_cost(gpu: dict, inp: int, out: int, slo_s: float = 0.05, mfu: float = 0.5) -> dict:
    """Dollars per thousand requests for the 6.7B model: prefill at mfu of peak, decode at the largest batch allowed
    by the TPOT SLO and memory with mean context inp + out / 2."""
    pre = inp * 2 * N_PARAMS / (gpu["flops"] * mfu)
    ctx = inp + out / 2
    by_slo = int((slo_s * gpu["bw"] - W_BYTES) // (ctx * KV_PER_TOKEN))
    by_mem = int((gpu["mem"] - W_BYTES) // (ctx * KV_PER_TOKEN))
    b = min(by_slo, by_mem)
    if b < 1:
        return {"feasible": False}
    step = max((W_BYTES + b * ctx * KV_PER_TOKEN) / gpu["bw"], 2 * N_PARAMS * b / gpu["flops"])
    dec = out * step / b
    usd = gpu["price"] / 3600
    return {"feasible": True, "batch": b, "prefill_s": pre, "decode_s": dec,
            "per_1000": 1000 * usd * (pre + dec), "prefill_share": pre / (pre + dec)}


def hardware_table() -> dict:
    """Cost per thousand requests on each GPU, plus a split deployment: prefill on L, decode on H (the KV cache is
    moved between them; transfer cost ignored)."""
    out = {w: {g: request_cost(spec, i, o) for g, spec in GPUS.items()} for w, (i, o) in WORKLOADS.items()}
    for w, (i, o) in WORKLOADS.items():
        prefill_usd = GPUS["L"]["price"] / 3600 * i * 2 * N_PARAMS / (GPUS["L"]["flops"] * 0.5)
        decode_usd = GPUS["H"]["price"] / 3600 * request_cost(GPUS["H"], i, o)["decode_s"]
        out[w]["split"] = {"feasible": True, "per_1000": 1000 * (prefill_usd + decode_usd)}
    return out


# ---------------------------------------------- section 5: redundancy and retries
def availability_at_least(n: int, need: int, a: float) -> float:
    """Probability that at least `need` of n independent replicas, each up with probability a, are up."""
    return sum(math.comb(n, k) * a ** k * (1 - a) ** (n - k) for k in range(need, n + 1))


def replicas_for(need: int, a: float, target: float) -> int:
    n = need
    while availability_at_least(n, need, a) < target:
        n += 1
    return n


def success_fraction(attempts: float, capacity: float, waste: float) -> float:
    """Fraction of attempts that succeed when the server spends 1 unit on a success and `waste` units on an attempt
    that times out: s A + waste (1 - s) A = capacity."""
    if attempts <= capacity:
        return 1.0
    return max(0.0, (capacity / attempts - waste) / (1 - waste))


def retry_equilibrium(offered: float, capacity: float, retries: int, waste: float = 0.0, iters: int = 4000) -> dict:
    """Fixed point of the overload feedback loop: attempts arrive at rate offered * expected_attempts(f, retries); the
    server completes at most `capacity` attempts per second, so a fraction f = max(0, 1 - capacity / attempts) fails.
    Returns attempts, failure probability and goodput (requests that eventually succeed per second)."""
    f = 0.0
    for _ in range(iters):
        attempts = offered * expected_attempts(f, retries)
        f_new = 1 - success_fraction(attempts, capacity, waste)
        f = 0.9 * f + 0.1 * f_new
    attempts = offered * expected_attempts(f, retries)
    return {"attempts": attempts, "fail": f, "goodput": offered * (1 - f ** (retries + 1))}


def retry_sim(offered: float, capacity: float, retries: int, waste: float = 0.0, seconds: int = 400,
              seed: int = 0) -> dict:
    """Discrete check of the fixed point: each second, new requests plus retries due compete for `capacity` slots chosen
    uniformly at random; losers retry next second while they have retries left."""
    rng = np.random.default_rng(seed)
    pending = np.zeros(retries + 1)                  # requests waiting, by attempt number
    ok = attempts_total = 0
    hist = []
    for s in range(seconds):
        pending[0] += rng.poisson(offered)
        total = pending.sum()
        attempts_total += total
        p_ok = success_fraction(total, capacity, waste) if total else 1.0
        success = rng.binomial(pending.astype(int), p_ok)
        failed = pending - success
        ok += success.sum()
        new = np.zeros_like(pending)
        new[1:] = failed[:-1]                         # retry if attempts remain; last attempt's failures are dropped
        pending = new
        hist.append(total)
    warm = seconds // 4
    return {"attempts": float(np.mean(hist[warm:])), "goodput": float(ok / seconds)}
