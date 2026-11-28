"""Worked answers to the [C] exercises of the part "High-Performance Computing for AI" (Appendix E).

Each function reproduces one exercise with the chapter's own functions (aiguide.gpu, aiguide.distributed,
aiguide.infra) and returns every intermediate printed in book/appendices/solutions/hpc. Requires numpy
(imported by the chapter modules).
"""
import math

from aiguide import distributed as dist
from aiguide import gpu
from aiguide import infra


# ---------------------------------------------- GPU computing
def gpu_c1() -> dict:
    n, block = 100_000, 128
    grid = math.ceil(n / block)
    out = {"grid": grid, "threads": grid * block, "idle": grid * block - n}
    # the chapter's emulated launch must touch every element exactly once
    x, y, res = [1.0] * n, [2.0] * n, [0.0] * n
    gpu.launch(gpu.add_kernel, grid, block, x, y, res, n)
    out["all_done"] = all(v == 3.0 for v in res)
    side, tb = 1000, 16
    g2 = math.ceil(side / tb)
    out |= {"grid2": g2, "blocks2": g2 * g2, "threads2": (g2 * tb) ** 2, "idle2": (g2 * tb) ** 2 - side * side}
    return out


def gpu_c2() -> dict:
    d = 8192
    r1 = gpu.linear_layer_intensity(1, d, d)
    r512 = gpu.linear_layer_intensity(512, d, d)
    ridge = gpu.GPU_G["flops"] / gpu.GPU_G["bandwidth"]
    b_star = ridge * d / (d - 2 * ridge)
    return {"I1": r1["intensity"], "I512": r512["intensity"], "bound1": r1["bound"], "bound512": r512["bound"],
            "ridge": ridge, "b_star": b_star, "t1_us": r1["time"] * 1e6, "t512_us": r512["time"] * 1e6}


def gpu_c3() -> dict:
    e5m2 = gpu.format_info(5, 2)
    general_e4m3 = gpu.format_info(4, 3, ieee=True)
    e4m3 = gpu.format_info(4, 3, ieee=False)
    return {"bias": 2 ** 4 - 1, "e5m2": e5m2, "e4m3_general": general_e4m3["max"], "e4m3": e4m3["max"]}


# ---------------------------------------------- Distributed training
def dist_c1() -> dict:
    p, N, W, alpha = 16, 14e9, 1e11, 5e-6
    sent = 2 * (p - 1) / p * N
    t = dist.ring_time(N, p, alpha, W)
    root_in = (p - 1) * N
    return {"sent": sent, "latency": 2 * (p - 1) * alpha, "bw_time": sent / W, "time": t,
            "root_in": root_in, "root_total": 2 * root_in, "root_in_time": root_in / W,
            "ratio_bytes": 2 * root_in / sent, "ratio_time": (root_in / W) / t}


def dist_c2() -> dict:
    m = dist.zero_memory(13e9, 16)
    fits = {k: v + 30e9 <= 80e9 for k, v in m.items()}
    return {"mem": m, "with_act": {k: v + 30e9 for k, v in m.items()}, "fits": fits}


def dist_c3() -> dict:
    p = 8
    m = 1
    while dist.pipeline_bubble(p, m) >= 0.05:
        m += 1
    sim = dist.simulate_gpipe(p, m)
    return {"m": m, "bubble": dist.pipeline_bubble(p, m), "bubble_prev": dist.pipeline_bubble(p, m - 1),
            "sim_idle": sim["idle"], "gpipe": sim["peak_activations_gpipe"], "onef1b": sim["peak_activations_1f1b"]}


# ---------------------------------------------- Inference at scale
def scale_c1() -> dict:
    slots, length = 127029, 1000
    out = {"capacity": infra.kv_capacity_tokens()}
    for B in (16, 64, 256):
        blocks = infra.blocks_needed(length, B)
        out[B] = {"blocks": blocks, "held": blocks * B, "waste": blocks * B - length,
                  "fit": (slots // B) // blocks}
    out["contig"] = {"held": 4096, "waste": 4096 - length, "fit": slots // 4096}
    return out


def scale_c2() -> dict:
    r4096 = infra.token_costs(mean_context=4096)
    r1024 = infra.token_costs(mean_context=1024)
    lim = infra.decode_batch_limits(0.05, 4096)
    return {"r4096": r4096, "r1024": r1024, "lim": lim, "in_us": infra.prefill_seconds_per_token() * 1e6}


def scale_c3() -> dict:
    n = infra.replicas_for(40, 0.99, 0.999)
    return {"n": n, "spare": n - 40, "overhead": (n - 40) / 40,
            "avail": {k: infra.availability_at_least(k, 40, 0.99) for k in range(40, n + 1)},
            "ref_n": infra.replicas_for(14, 0.98, 0.999), "ref_overhead": 3 / 14}


# ================================================================ [N] exercises
def gpu_n1(ridge: float = 150.0, word: int = 2, n: int = 64) -> dict:
    """gpu-computing:n1: loads of the tiled matmul equal 2 n^3 / T; intensity T / (b (1 + T / 2n)) ~ T / b; the tile
    (and fast memory 3 T^2) a kernel needs to reach a given ridge point with b-byte numbers."""
    import numpy as np
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    loads = {T: gpu.tiled_matmul(A, B, T)[1] for T in (1, 4, 8, 16, 32)}
    T_need = math.ceil(ridge * word)
    return {"loads": loads, "intensity": {T: 2 * n ** 3 / (4 * (2 * n ** 3 / T + n * n)) for T in loads},
            "T_need": T_need, "numbers": 3 * T_need ** 2, "bytes": 3 * T_need ** 2 * word}


def online_softmax_trace(scores, values, block: int):
    """gpu-computing:n2: run the online update block by block and return, after each block, the running (m, l, o)
    next to the direct sums over the scores seen so far (the induction invariant)."""
    import numpy as np
    m, l, o = -math.inf, 0.0, np.zeros(values.shape[1])
    rows = []
    for j in range(0, len(scores), block):
        s, v = scores[j:j + block], values[j:j + block]
        m_new = max(m, float(s.max()))
        scale = math.exp(m - m_new) if m > -math.inf else 0.0
        p = np.exp(s - m_new)
        l = scale * l + p.sum()
        o = scale * o + p @ v
        m = m_new
        seen, vs = scores[:j + block], values[:j + block]
        w = np.exp(seen - seen.max())
        rows.append((m, l, o.copy(), float(seen.max()), float(w.sum()), w @ vs))
    return rows


def tiled_attention_memory(Bq: int, Bk: int, d: int) -> int:
    """gpu-computing:n3: numbers held on chip: Q block, K and V blocks, score block, m and l, output accumulator."""
    return Bq * d + 2 * Bk * d + Bq * Bk + 2 * Bq + Bq * d


def tiled_attention_traffic(N: int, d: int, Bq: int) -> int:
    """Read Q and write O once (2Nd), read K and V once per query block."""
    return 2 * N * d + 2 * N * d * (-(-N // Bq))


def gpu_n3(N: int = 4096, d: int = 64, Bk: int = 64, M: int = 32768) -> dict:
    mem = {Bq: tiled_attention_memory(Bq, Bk, d) for Bq in (64, 128, 256)}
    traffic = {Bq: tiled_attention_traffic(N, d, Bq) for Bq in (64, 128, 256)}
    bq_star = (M - 2 * Bk * d) // (2 * d + Bk + 2)
    return {"mem": mem, "traffic": traffic, "bq_star": bq_star, "mem_star": tiled_attention_memory(bq_star, Bk, d),
            "traffic_star": tiled_attention_traffic(N, d, bq_star), "dao": 4 * N * N * d * d // M,
            "standard": 4 * N * d + 4 * N * N}


def gpipe_makespan(p: int, m: int, tf: int = 1, tb: int = 1) -> dict:
    """distributed-training:n2: event-driven GPipe schedule (all forwards, then all backwards, last stage first),
    each stage runs one task at a time; returns makespan and idle fraction."""
    fwd_end = [[0] * m for _ in range(p)]
    for s in range(p):
        for i in range(m):
            start = max(fwd_end[s - 1][i] if s else 0, fwd_end[s][i - 1] if i else 0)
            fwd_end[s][i] = start + tf
    flush = max(fwd_end[s][m - 1] for s in range(p))
    bwd_end = [[0] * m for _ in range(p)]
    for s in range(p - 1, -1, -1):
        for i in range(m):
            start = max(bwd_end[s + 1][i] if s < p - 1 else flush, bwd_end[s][i - 1] if i else flush)
            bwd_end[s][i] = start + tb
    makespan = max(bwd_end[s][m - 1] for s in range(p))
    return {"makespan": makespan, "idle": 1 - m * (tf + tb) / makespan}


def checkpoint_exact_waste(tau: float, cost: float = 0.1, mtbf: float = 10.0) -> float:
    """distributed-training:n3: exponential failures, no restart time: a segment of tau + cost needs an uninterrupted
    window, expected wall time mtbf (exp((tau + cost) / mtbf) - 1); wasted fraction 1 - tau / that."""
    return 1 - tau / (mtbf * math.expm1((tau + cost) / mtbf))


def checkpoint_exact_optimum(cost: float = 0.1, mtbf: float = 10.0) -> float:
    lo, hi = 1e-3, 5 * mtbf
    for _ in range(200):                              # golden-section search on a unimodal function
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if checkpoint_exact_waste(a, cost, mtbf) < checkpoint_exact_waste(b, cost, mtbf):
            hi = b
        else:
            lo = a
    return 0.5 * (lo + hi)


def geometric_block_waste(q: float, B: int) -> float:
    """inference-at-scale:n1: E[ceil(l / B) B - l] for P(l = j) = q (1 - q)^(j - 1), j >= 1 (closed form)."""
    r = 1 - q
    return ((B - 1) - r * (1 - r ** (B - 1)) / q) / (1 - r ** B)


def geometric_block_waste_sum(q: float, B: int, jmax: int = 200000) -> float:
    return sum(q * (1 - q) ** (j - 1) * ((-j) % B) for j in range(1, jmax + 1))


def tp_optimum(batch: int = 1) -> dict:
    """inference-at-scale:n2: latency W / (t beta) + 4 L alpha (t - 1) without the link-bandwidth term; t* = sqrt(W / (4 L
    alpha beta)); compared with the chapter's table."""
    W, L = 2 * infra.BIG["params"], infra.BIG["layers"]
    beta, alpha = infra.GPU_G["bw"], infra.LINK["alpha"]
    lat = {t: 1e3 * (W / (t * beta) + 4 * L * alpha * (t - 1)) for t in range(1, 17)}
    t_star = math.sqrt(W / (4 * L * alpha * beta))
    lat_star = 1e3 * (W / (t_star * beta) + 4 * L * alpha * (t_star - 1))
    return {"t_star": t_star, "lat_star": lat_star, "lat": lat, "table": infra.tp_table(batch, ts=(2, 4, 6, 7, 8)),
            "read_ms_1": 1e3 * W / beta, "comm_unit_ms": 1e3 * 4 * L * alpha}


def retry_fixed_point_map(f: float, offered: float, capacity: float, retries: int, waste: float) -> float:
    """inference-at-scale:n3: right-hand side of f = 1 - s(lambda S_r(f)) with the chapter's success_fraction."""
    return 1 - infra.success_fraction(offered * infra.expected_attempts(f, retries), capacity, waste)
