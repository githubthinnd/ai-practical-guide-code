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


# ============================================== [A] exercises (applied): reference solutions
# ---------------------------------------------- GPU computing
class StreamSim:
    """A model of an asynchronous GPU stream (clock in milliseconds). A launch costs the host `launch_ms` and returns;
    the device starts the kernel when it is free and after the launch, and runs it for its true time. `synchronize`
    makes the host wait for the device. An operation that reads a result on the host (`item`) synchronizes first."""

    def __init__(self, launch_ms: float = 0.02):
        self.launch_ms, self.host, self.device = launch_ms, 0.0, 0.0

    def launch(self, kernel_ms: float, extra_first_ms: float = 0.0):
        self.host += self.launch_ms
        self.device = max(self.device, self.host) + kernel_ms + extra_first_ms

    def synchronize(self):
        self.host = max(self.host, self.device)

    def item(self):
        self.synchronize()


def _timed(sim: StreamSim, kernel_ms: float, sync: bool, first_extra: float = 0.0) -> float:
    t0 = sim.host
    sim.launch(kernel_ms, first_extra)
    if sync:
        sim.synchronize()
    return sim.host - t0


def gpu_a1(true_new_ms: float = 1.6, true_old_ms: float = 3.98, launch_ms: float = 0.02, init_ms: float = 15.0,
           repeats: int = 100) -> dict:
    """The colleague's measurement on a modelled asynchronous stream, then the corrected protocol, then the roofline
    check. The old version reads a result on the host (`item`) so its timing includes the wait for the device; the
    new version never synchronizes, so one `perf_counter` pair around the call sees only the launch. The kernels'
    true times and the launch cost are assumptions of the model, not measurements of a real GPU.
    Corrected protocol: warm-up calls (the first one pays `init_ms` once), `synchronize` before reading the clock,
    `repeats` timed calls, median. Also returns the cold first call and the roofline bounds of the claim."""
    import statistics
    sim = StreamSim(launch_ms)
    naive_old = _timed(sim, true_old_ms, True)                   # single call, with a device wait inside
    sim.synchronize()
    naive_new = _timed(sim, true_new_ms, False)                  # single call, no synchronize
    sim = StreamSim(launch_ms)
    cold_new = _timed(sim, true_new_ms, True, init_ms)           # first call, synchronized: pays the one-time cost
    sim = StreamSim(launch_ms)
    res = {}
    for name, ms in (("old", true_old_ms), ("new", true_new_ms)):
        _timed(sim, ms, True, init_ms)                           # warm-up
        _timed(sim, ms, True)
        res[name] = statistics.median(_timed(sim, ms, True) for _ in range(repeats))
    t = naive_new * 1e-3
    return {"naive_new": naive_new, "naive_old": naive_old, "claimed": naive_old / naive_new, "cold_new": cold_new,
            "median_old": res["old"], "median_new": res["new"], "speedup": res["old"] / res["new"],
            "max_bytes": t * gpu.GPU_G["bandwidth"], "max_flops": t * gpu.GPU_G["flops"],
            "old_roofline_share": naive_new / naive_old,
            "old_bytes_at_roofline": naive_old * 1e-3 * gpu.GPU_G["bandwidth"]}


def pairwise_bf16(values):
    """Pairwise (tree) summation with every partial sum rounded to BF16: add neighbours level by level. The leaves
    (the products) are kept exact, as the chapter's running sums add exact products. Returns the sum and the depth."""
    import torch
    level = [float(v) for v in values]
    depth = 0
    while len(level) > 1:
        nxt = [float(torch.tensor(level[i] + level[i + 1], dtype=torch.float64).to(torch.bfloat16))
               for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level, depth = nxt, depth + 1
    return level[0], depth


def gpu_a2(sizes=(256, 1024, 4096, 16384), seed: int = 0) -> dict:
    """The chapter's dot-product experiment (same BF16-rounded inputs, `accumulation_error`) with a third accumulator:
    pairwise summation of the exact products, each partial sum rounded to BF16. Relative errors against the exact
    float64 sum; the tree depth."""
    import torch
    ref = gpu.accumulation_error(sizes, seed)
    out = {}
    for n in sizes:
        g = torch.Generator().manual_seed(seed)
        a = torch.rand(n, generator=g, dtype=torch.float64).to(torch.bfloat16)
        b = torch.rand(n, generator=g, dtype=torch.float64).to(torch.bfloat16)
        prods = (a.double() * b.double())
        exact = float(prods.sum())
        s, depth = pairwise_bf16(prods.tolist())
        out[n] = {"exact": exact, "bf16": ref[n]["bf16"], "fp32": ref[n]["fp32"], "pairwise": abs(s - exact) / exact,
                  "depth": depth}
    out["eps"] = 2.0 ** -8                       # unit roundoff of BF16 (8 significant bits)
    return out


def gpu_a3(widths=(64, 256, 1024), T: int = 64, B: int = 16, seed: int = 0) -> dict:
    """One training step of the chapter's small GPT profiled with torch.profiler (CPU, one thread, after warm-up) at
    several widths. `time_share` is the share of self CPU time in matrix products (mm, addmm, bmm): machine
    dependent, asserted only as a relation. `intensity` is deterministic: the arithmetic intensity of the MLP's first
    linear layer (B*T tokens, d -> 4d) at 2 bytes per number."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    from aiguide import pretraining as pt
    from aiguide.mini_gpt import GPT, GPTConfig
    mm = ("aten::mm", "aten::addmm", "aten::bmm")
    out = {}
    with pt.one_thread():
        for d in widths:
            torch.manual_seed(seed)
            model = GPT(GPTConfig(pt.V, T, 2, max(1, d // 16), d))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batch = torch.randint(0, pt.V, (B, T + 1), generator=torch.Generator().manual_seed(seed))

            def step():
                loss = pt.next_token_loss(model, batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
            for _ in range(2):
                step()
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                step()
            ev = prof.key_averages()
            t_all = sum(e.self_cpu_time_total for e in ev)
            out[d] = {"time_share": sum(e.self_cpu_time_total for e in ev if e.key in mm) / t_all,
                      "intensity": gpu.linear_layer_intensity(B * T, d, 4 * d)["intensity"]}
    return out


# ---------------------------------------------- distributed training
def dist_a1(p: int = 4, seed: int = 0) -> dict:
    """Separate the causes of a data-parallel vs single-GPU mismatch with variants of `data_parallel_check` (the same
    small MLP in float64, p = 4 ranks). Each entry is the largest absolute difference between the averaged shard
    gradients and the single-device gradient: the chapter's equal shards; 62 examples in shards of 16, 16, 16, 14
    averaged simply and weighted by shard size; BatchNorm with per-shard statistics (training mode) and with running
    statistics (evaluation mode); dropout with a different stream per rank, and in evaluation mode; and, in float32,
    the order of summation of the same per-example gradients (sequential against a 4-way tree)."""
    import torch
    base = dist.data_parallel_check(p, 64, seed)
    loss_fn = torch.nn.CrossEntropyLoss()

    def make(bn=False, drop=False):
        torch.manual_seed(seed)
        layers = [torch.nn.Linear(8, 16)] + ([torch.nn.BatchNorm1d(16)] if bn else []) + [torch.nn.Tanh()] + \
                 ([torch.nn.Dropout(0.2)] if drop else []) + [torch.nn.Linear(16, 3)]
        return torch.nn.Sequential(*layers).double()

    def grads(model, xb, yb, rng_seed=None):
        if rng_seed is not None:
            torch.manual_seed(rng_seed)
        model.zero_grad()
        loss_fn(model(xb), yb).backward()
        return torch.cat([q.grad.flatten() for q in model.parameters()]).clone()

    g = torch.Generator().manual_seed(seed)
    X = torch.randn(62, 8, generator=g, dtype=torch.float64)
    y = torch.randint(0, 3, (62,), generator=g)
    X60, y60 = X[:60], y[:60]
    out = {"equal": base["dp_err"]}
    m = make()
    full = grads(m, X, y)
    shards = list(zip(X.chunk(p), y.chunk(p)))
    gs = [grads(m, xb, yb) for xb, yb in shards]
    sizes = [len(yb) for _, yb in shards]
    out["sizes"] = sizes
    out["unequal_simple"] = float((sum(gs) / p - full).abs().max())
    out["unequal_weighted"] = float((sum(s * gi for s, gi in zip(sizes, gs)) / sum(sizes) - full).abs().max())

    def dp_gap(model, rng=False):
        full = grads(model, X60, y60, rng_seed=100 if rng else None)
        dp = sum(grads(model, xb, yb, rng_seed=100 + k if rng else None)
                 for k, (xb, yb) in enumerate(zip(X60.chunk(p), y60.chunk(p)))) / p
        return float((dp - full).abs().max())

    m = make(bn=True)
    out["batchnorm_train"] = dp_gap(m)
    m.eval()
    out["batchnorm_eval"] = dp_gap(m)
    m = make(drop=True)
    out["dropout_train"] = dp_gap(m, rng=True)
    m.eval()
    out["dropout_eval"] = dp_gap(m, rng=True)
    m = make()
    per = torch.stack([grads(m, X60[i:i + 1], y60[i:i + 1]) for i in range(60)]).float()
    seq = torch.zeros_like(per[0])
    for row in per:
        seq = seq + row
    tree = sum(c.sum(0) for c in per.chunk(p))
    out["fp32_order"] = float((seq - tree).abs().max())
    out["fp32_scale"] = float(seq.abs().max())
    return out


def mha_reference(X, Wq, Wk, Wv, Wo, h):
    """Multi-head self-attention (no mask) in numpy: X (n, d), weights (d, d), h heads."""
    import numpy as np
    n, d = X.shape
    dh = d // h
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    heads = []
    for j in range(h):
        s = slice(j * dh, (j + 1) * dh)
        S = Q[:, s] @ K[:, s].T / math.sqrt(dh)
        P = np.exp(S - S.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        heads.append(P @ V[:, s])
    return np.concatenate(heads, axis=1) @ Wo


def tensor_parallel_attention(X, Wq, Wk, Wv, Wo, h, t):
    """Heads split over t ranks: rank r holds the columns of Wq, Wk, Wv for its h/t heads and the matching rows of Wo,
    computes its heads locally and a partial output; the partial outputs are summed by one all-reduce."""
    d = X.shape[1]
    dh, per = d // h, h // t
    partial = []
    for r in range(t):
        cols = slice(r * per * dh, (r + 1) * per * dh)
        partial.append(_rank_attention(X, Wq[:, cols], Wk[:, cols], Wv[:, cols], Wo[cols, :], per, dh))
    return sum(partial), 1                      # one all-reduce of the partial outputs


def _rank_attention(X, Wq, Wk, Wv, Wo_rows, heads, dh):
    import numpy as np
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    outs = []
    for j in range(heads):
        s = slice(j * dh, (j + 1) * dh)
        S = Q[:, s] @ K[:, s].T / math.sqrt(dh)
        P = np.exp(S - S.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        outs.append(P @ V[:, s])
    return np.concatenate(outs, axis=1) @ Wo_rows


def dist_a2(ts=(1, 2, 4, 8), n: int = 16, d: int = 64, h: int = 8, seed: int = 0) -> dict:
    """Tensor-parallel attention against unsplit attention: the largest absolute difference for each t, the number of
    all-reduces per attention block (forward), and the per-rank weight count against the full block."""
    import numpy as np
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    W = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(4)]
    ref = mha_reference(X, *W, h)
    out = {"ref_scale": float(np.abs(ref).max())}
    for t in ts:
        y, ar = tensor_parallel_attention(X, *W, h, t)
        out[t] = {"err": float(np.abs(y - ref).max()), "allreduce": ar, "weights_per_rank": 4 * d * d // t}
    return out


def dist_a3(mtbf_machine: float = 1000.0, cost_min: float = 5.0, sizes=(8, 64, 512), runs: int = 200, work: float = 2000.0,
            fast_min: float = 1.0) -> dict:
    """Checkpointing a cluster of N machines with independent failures (cluster MTBF = M1 / N), checkpoint cost
    `cost_min` minutes: Young's interval, first-order waste at it (`checkpoint_waste`), simulated waste
    (`simulate_checkpoint`, seed 0), the first-order waste at twice the interval, and at the optimum with a checkpoint
    of `fast_min` minutes (asynchronous saving)."""
    cost = cost_min / 60
    out = {}
    for N in sizes:
        M = mtbf_machine / N
        tau = dist.young_interval(cost, M)
        fast = fast_min / 60
        out[N] = {"mtbf": M, "tau": tau, "waste": dist.checkpoint_waste(tau, cost, M),
                  "sim": dist.simulate_checkpoint(tau, cost, M, work=work, runs=runs),
                  "waste_2tau": dist.checkpoint_waste(2 * tau, cost, M),
                  "waste_fast": dist.checkpoint_waste(dist.young_interval(fast, M), fast, M),
                  "tau_over_m": tau / M}
    return out


# ---------------------------------------------- inference at scale
def scale_a1(slo_s: float = 0.030) -> dict:
    """Reading the chapter's allocation table: batch ratio against throughput ratios (paged, paged with reserve), the
    GPU reduction they imply, and the throughput at a TPOT SLO when the batch is capped by `decode_batch_limits` at the
    mean context of each policy."""
    m = infra.memory_table()
    c, p, w = m["contiguous"], m["paged"], m["paged_wm"]
    out = {"batch_ratio": p["batch"] / c["batch"], "thr_paged": p["tokens_per_s"] / c["tokens_per_s"],
           "thr_reserve": w["tokens_per_s"] / c["tokens_per_s"], "steps": (c["tpot_ms"], p["tpot_ms"] + p["recompute_ms"], w["tpot_ms"])}
    out["gpu_cut_reserve"] = 1 - 1 / out["thr_reserve"]
    slo = {}
    for name, r in (("contiguous", c), ("paged_wm", w)):
        cap = infra.decode_batch_limits(slo_s, r["mean_context"])["slo"]
        b = min(r["batch"], cap)
        slo[name] = {"cap": cap, "batch": b, "tokens_per_s": b / infra.tpot_seconds(b, r["mean_context"])}
    out["slo"] = slo
    out["slo_ratio"] = slo["paged_wm"]["tokens_per_s"] / slo["contiguous"]["tokens_per_s"]
    return out


def scale_a2(watermarks=(0.0, 0.02, 0.05, 0.10, 0.20), seed: int = 0) -> dict:
    """`schedule` (paged) on the chapter's requests and KV budget for several reserves: batch, preemptions, and
    throughput with the chapter's step-time model (decode roofline plus prefill recomputation)."""
    reqs = infra.sample_requests(20000, seed)
    cap = infra.kv_capacity_tokens()
    out = {}
    for wm in watermarks:
        r = infra.schedule(reqs, cap, "paged", watermark=wm)
        ctx = r["used"] * cap / max(r["batch"], 1e-9)
        step = infra.tpot_seconds(r["batch"], ctx)
        redo = r["recomputed_per_step"] * infra.prefill_seconds_per_token()
        out[wm] = {"batch": r["batch"], "preemptions": r["preemptions"], "tokens_per_s": r["tokens_per_step"] / (step + redo),
                   "step_ms": 1e3 * (step + redo)}
    out["best"] = max(watermarks, key=lambda k: out[k]["tokens_per_s"])
    best = out[out["best"]]
    out["reserve_slots"] = out["best"] * cap
    out["growth_steps"] = out["reserve_slots"] / best["batch"]       # steps of growth (one token per sequence) it covers
    out["mean_out"] = float(sum(o for _, o in reqs) / len(reqs))
    return out


def retry_budget_sim(offered: float, capacity: float, retries: int, waste: float = 0.0, budget: float | None = 0.1,
                     seconds: int = 400, seed: int = 0) -> dict:
    """`infra.retry_sim` with a retry budget: each second at most `budget` times the new requests may be retried (the
    oldest failures first); failures beyond the budget are dropped. budget=None is the chapter's unlimited version
    (same random draws). Returns mean attempts per second after warm-up and goodput."""
    import numpy as np
    rng = np.random.default_rng(seed)
    pending = np.zeros(retries + 1)
    ok = 0
    hist = []
    for s in range(seconds):
        new = rng.poisson(offered)
        pending[0] += new
        total = pending.sum()
        p_ok = infra.success_fraction(total, capacity, waste) if total else 1.0
        success = rng.binomial(pending.astype(int), p_ok)
        failed = pending - success
        ok += success.sum()
        nxt = np.zeros_like(pending)
        nxt[1:] = failed[:-1]
        if budget is not None:
            allow = math.floor(budget * new)
            for k in range(1, retries + 1):           # keep the earliest attempts within the budget
                keep = min(nxt[k], allow)
                allow -= keep
                nxt[k] = keep
        pending = nxt
        hist.append(total)
    warm = seconds // 4
    return {"attempts": float(np.mean(hist[warm:])), "goodput": float(ok / seconds)}


def scale_a3(offered: float = 110.0, capacity: float = 100.0, retries: int = 3) -> dict:
    """Goodput with no retry, unlimited retries (r = 3) and a 10% retry budget (r = 3), for failed attempts that cost
    nothing and that cost half a unit of capacity; the chapter's `retry_sim` for the first two as a check."""
    out = {}
    for w in (0.0, 0.5):
        out[w] = {"none": retry_budget_sim(offered, capacity, 0, w, None),
                  "unlimited": retry_budget_sim(offered, capacity, retries, w, None),
                  "budget": retry_budget_sim(offered, capacity, retries, w, 0.1),
                  "chapter_none": infra.retry_sim(offered, capacity, 0, w),
                  "chapter_unlimited": infra.retry_sim(offered, capacity, retries, w)}
    return out
