"""Project P08: reference solution (Appendix F): self-managed LLM serving and cost optimization, milestones 0 to 3.

The "server" is a step-level simulator of continuous batching for the 6.7-billion-parameter model of the inference
chapters on the hypothetical GPU G (300 TFLOP/s, 2 TB/s, 80 GB, 2 dollars per hour). Each step prefills the newly
admitted prompts (compute bound, 50% of peak) and decodes one token for every running sequence (roofline: the larger of
reading weights plus KV cache and 2 N FLOPs per sequence). Nothing here is a GPU measurement. Three parts are measured
for real on the CPU: the quality of the quantized chapter GPT (deterministic), and the wall-clock profile and the
batch sweep of a matrix product (machine dependent; the tests only assert relations). Requires numpy; the CPU parts need
torch.
"""
import math
import time
from collections import deque

import numpy as np

from aiguide import infra as I

N = I.N_PARAMS                      # 6.7e9 parameters
W16 = I.W_BYTES                     # float16 weights, bytes
KV = I.KV_PER_TOKEN                 # bytes of K and V per token (32 layers, 32 heads, d_head 128, float16)
G = I.GPU_G
MFU = 0.5                           # prefill utilization, as in the large-scale inference chapter
SLO = 0.030                         # TPOT objective of milestone 0 (seconds), as in the deployment chapter


# ---------------------------------------------- listings
def step_seconds(prefill_tokens, batch, ctx_tokens, weights):
    """One scheduler step: prefill the new prompts, then one
    decode token for each of `batch` running sequences."""
    pre = prefill_tokens * 2 * N / (G["flops"] * MFU)
    if batch == 0:
        return pre
    read = (weights + ctx_tokens * KV) / G["bw"]
    return pre + max(read, 2 * N * batch / G["flops"])


# ---------------------------------------------- the server simulator
def simulate(conc: int | None = None, rate: float | None = None, cap: int | None = None, weights: float = W16,
             prefix: int = 0, cached: bool = False, n_req: int = 3000, seed: int = 0, warm: float = 0.1) -> dict:
    """Continuous batching, one GPU. Closed loop with `conc` clients (each sends a new request as soon as its previous
    one finishes) or open loop with Poisson arrivals at `rate` requests/s and at most `cap` running sequences.
    Requests: `prefix` shared system-prompt tokens plus a user prompt uniform on [64, 512], output geometric with mean
    256 (infra.sample_requests). With `cached`, the prefix is in the prefix cache and is not prefilled again (its KV is
    still read by attention). Statistics skip the first `warm` share of the requests and of the run time."""
    reqs = I.sample_requests(n_req, seed)
    rng = np.random.default_rng(seed + 1)
    if conc is not None:
        cap = conc
        arrivals = None
    else:
        arrivals = np.cumsum(rng.exponential(1 / rate, n_req))
    queue = deque()
    nxt = 0                                         # next request to enqueue
    if arrivals is None:
        for _ in range(min(conc, n_req)):
            queue.append((nxt, 0.0))
            nxt += 1
    running = []                                    # [idx, context, generated, first_token_time]
    t = 0.0
    ttft, tpot, first = {}, {}, {}
    steps = []                                      # (start, duration, decode_tokens, prefill_s, batch, context, kv_bytes)
    done = 0
    while done < n_req:
        if arrivals is not None:
            while nxt < n_req and arrivals[nxt] <= t:
                queue.append((nxt, arrivals[nxt]))
                nxt += 1
            if not queue and not running:
                t = arrivals[nxt]
                continue
        admit = []
        while queue and len(running) + len(admit) < cap:
            admit.append(queue.popleft())
        old = running
        ctx = sum(s[1] for s in old)
        pre_tok = sum(reqs[i][0] + (0 if cached else prefix) for i, _ in admit)
        dt = step_seconds(pre_tok, len(old), ctx, weights)
        pre_s = pre_tok * 2 * N / (G["flops"] * MFU)
        steps.append((t, dt, len(old), pre_s, len(old) + len(admit), ctx, weights + (ctx + sum(
            prefix + reqs[i][0] for i, _ in admit)) * KV))
        t += dt
        running, finished = [], []
        for s in old:
            s[1] += 1
            s[2] += 1
            (finished if s[2] >= reqs[s[0]][1] else running).append(s)
        for i, arr in admit:
            first[i] = t
            ttft[i] = t - arr
            s = [i, prefix + reqs[i][0] + 1, 1, t]
            (finished if reqs[i][1] <= 1 else running).append(s)
        for s in finished:
            o = reqs[s[0]][1]
            if o > 1:
                tpot[s[0]] = (t - s[3]) / (o - 1)
            done += 1
            if arrivals is None and nxt < n_req:
                queue.append((nxt, t))
                nxt += 1
    t_end = t
    t_w = warm * t_end
    st = [s for s in steps if s[0] >= t_w]
    span = sum(s[1] for s in st)
    k0 = int(warm * n_req)
    tt = np.array([ttft[i] for i in range(k0, n_req)])
    tp = np.array([tpot[i] for i in range(k0, n_req) if i in tpot])
    out_tok = sum(s[2] for s in st) + sum(1 for i in range(n_req) if first[i] >= t_w)
    in_tok = sum(reqs[i][0] for i in range(n_req) if first[i] >= t_w)
    pre_s = sum(s[3] for s in st)
    batch = sum(s[4] * s[1] for s in st) / span
    dec = [s for s in st if s[2] > 0]
    return {"tpot": float(tp.mean()), "tpot_p95": float(np.percentile(tp, 95)), "ttft_p50": float(np.median(tt)),
            "ttft_p95": float(np.percentile(tt, 95)), "tok_s": out_tok / span, "in_tok_s": in_tok / span,
            "batch": batch, "context": sum(s[5] for s in dec) / max(1, sum(s[2] for s in dec)),
            "prefill_share": pre_s / span, "prefill_s": pre_s, "decode_s": span - pre_s, "out_tok": out_tok,
            "in_tok": in_tok, "peak_mem": max(s[6] for s in steps), "seconds": t_end}


def lengths(n: int = 20000, seed: int = 0) -> dict:
    """Input and output lengths of the request mix: means, percentiles and the input/output token ratio."""
    r = np.array(I.sample_requests(n, seed))
    p, o = r[:, 0], r[:, 1]
    return {"in_mean": float(p.mean()), "out_mean": float(o.mean()), "in_p50": float(np.median(p)),
            "in_p95": float(np.percentile(p, 95)), "out_p50": float(np.median(o)), "out_p95": float(np.percentile(o, 95)),
            "ratio": float(p.sum() / o.sum()), "naive_context": float(p.mean() + o.mean() / 2),
            "biased_context": float(((p + 1) * o + o * (o - 1) / 2).sum() / o.sum())}


def roofline_tpot(batch: float, context: float, weights: float = W16) -> float:
    """Decode step of the plain roofline (no prefill in the step)."""
    return max((weights + batch * context * KV) / G["bw"], 2 * N * batch / G["flops"])


def roofline_batch(slo: float = SLO, context: float | None = None, weights: float = W16) -> dict:
    """Largest batch by the TPOT objective and by memory when every sequence holds `context` tokens."""
    context = context if context is not None else lengths()["naive_context"]
    by_slo = int((slo * G["bw"] - weights) // (context * KV))
    by_mem = int((G["mem"] - weights) // (context * KV))
    return {"slo": by_slo, "memory": by_mem, "batch": min(by_slo, by_mem)}


def max_conc(slo: float = SLO, weights: float = W16, lo: int = 1, hi: int = 512, **kw) -> int:
    """Largest number of concurrent streams whose mean TPOT in the simulator meets the objective (bisection)."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if simulate(conc=mid, weights=weights, **kw)["tpot"] <= slo:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------- milestone 0
def m0(peak: float = 20_000.0, mean_share: float = 0.4) -> dict:
    """Batch sweep, largest batch under the SLO, cost per million output tokens at full load and on the daily cycle of
    the deployment chapter (peak `peak` tokens/s, average `mean_share` of it), open-loop load test at 50% and 90% of
    capacity, and the roofline estimates for comparison."""
    L = lengths()
    sweep = {c: simulate(conc=c) for c in (1, 8, 32, 64, 128)}
    b = max_conc()
    at = simulate(conc=b)
    full = G["price"] / 3600 / at["tok_s"] * 1e6
    gpus = math.ceil(peak / at["tok_s"])
    actual = gpus * G["price"] * 24 / (peak * mean_share * 86400) * 1e6
    cap_rps = at["tok_s"] / L["out_mean"]
    open_ = {u: simulate(rate=u * cap_rps, cap=b) for u in (0.5, 0.9)}
    rb = roofline_batch()
    roof = {"ttft": L["in_mean"] * 2 * N / (G["flops"] * MFU),
            "tpot_naive": roofline_tpot(at["batch"], L["naive_context"]),
            "tpot_measured_ctx": roofline_tpot(at["batch"], at["context"])}
    return {"lengths": L, "sweep": sweep, "b": b, "at": at, "full": full, "gpus": gpus, "actual": actual,
            "cap_rps": cap_rps, "open": open_, "roof_batch": rb, "roof": roof}


# ---------------------------------------------- milestone 1
def group_quantize(w, bits: int, group: int):
    """Symmetric quantization with one scale per group of `group` consecutive weights of a row; returns the
    dequantized tensor."""
    import torch
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    qmax = 2 ** (bits - 1) - 1
    scale = g.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / qmax
    return (torch.clamp(torch.round(g / scale), -qmax, qmax) * scale).reshape(rows, cols)


def window_losses(model, seq: np.ndarray, T: int) -> np.ndarray:
    """Mean loss of each test window (same windows and skipped positions as pretraining.evaluate)."""
    import torch
    import torch.nn.functional as F
    from aiguide import pretraining as pt
    tt = torch.from_numpy(seq[: (len(seq) - 1) // T * T + 1])
    x, y = tt[:-1].view(-1, T), tt[1:].view(-1, T)
    with torch.no_grad():
        logits, _ = model(x)
    loss = F.cross_entropy(logits[:, 2:].reshape(-1, pt.V), y[:, 2:].reshape(-1), reduction="none")
    return loss.view(x.shape[0], -1).mean(dim=1).numpy()


def quality(schemes=(("int8", 8, 64), ("int4-g32", 4, 32))) -> dict:
    """Test loss of the chapter GPT (2 layers, width 64) before and after quantizing every linear weight matrix, with a
    95% interval of the base score over test windows and a paired 95% interval of each loss increase."""
    import copy

    import torch
    from aiguide import inference as inf
    from aiguide import model_opt as mo
    model, _, lang = mo.teacher()
    base = window_losses(model, lang.test, inf.T_CTX)
    n = len(base)
    out = {"windows": n, "base": float(base.mean()), "base_half": float(1.96 * base.std(ddof=1) / math.sqrt(n)),
           "H": lang.H}
    for name, bits, group in schemes:
        m = copy.deepcopy(model)
        with torch.no_grad():
            for w in mo.matrices(m):
                w.copy_(group_quantize(w, bits, group))
        q = window_losses(m, lang.test, inf.T_CTX)
        d = q - base
        out[name] = {"loss": float(q.mean()), "diff": float(d.mean()),
                     "diff_half": float(1.96 * d.std(ddof=1) / math.sqrt(n))}
    return out


def format_bytes() -> dict:
    from aiguide.model_opt import weight_bytes
    return {"float16": W16, "int8": weight_bytes(N, 8), "int4-g128": weight_bytes(N, 4, 128)}


def m1(prefix: int = 1024, load_conc: int = 32) -> dict:
    """Simulated TTFT, TPOT and throughput at batch 1 and at the largest batch under the SLO for each weight format;
    the roofline weight-only decode time (tab:model-optimization:bytes) for comparison; the bandwidth efficiency an int4
    kernel needs to meet the 40% criterion; and prefix caching of a shared `prefix`-token system prompt."""
    from aiguide.model_opt import decode_ms
    out = {}
    for name, wb in format_bytes().items():
        one = simulate(conc=1, weights=wb, n_req=600)
        b = max_conc(weights=wb)
        at = simulate(conc=b, weights=wb)
        out[name] = {"bytes": wb, "tpot1": one["tpot"], "ttft1": one["ttft_p50"], "roof_ms": decode_ms(N, wb / N),
                     "b": b, "tpot_b": at["tpot"], "tok_s": at["tok_s"], "cost": G["price"] / 3600 / at["tok_s"] * 1e6,
                     "peak_mem": at["peak_mem"]}
    out["reduction"] = 1 - out["int4-g128"]["tpot1"] / out["float16"]["tpot1"]
    # int4 TPOT must be <= 0.6 of float16; if the int4 kernel reaches a fraction e of the float16 kernel's bandwidth
    out["needed_eff"] = out["int4-g128"]["tpot1"] / (0.6 * out["float16"]["tpot1"])
    w4 = format_bytes()["int4-g128"]
    pc = {}
    for cached in (False, True):
        one = simulate(conc=1, weights=w4, prefix=prefix, cached=cached, n_req=600)
        load = simulate(conc=load_conc, weights=w4, prefix=prefix, cached=cached)
        pc[cached] = {"ttft1": one["ttft_p50"], "ttft_b": load["ttft_p50"], "tpot_b": load["tpot"],
                      "tok_s": load["tok_s"]}
    out["prefix"] = pc
    return out


# ---------------------------------------------- milestone 2: kernel roofline of one step on GPU G
LLAMA = {"d": 4096, "ffn": 11008, "layers": 32, "vocab": 32000}


def matmul_cost(m: int, k: int, n: int, bytes_per: int = 2) -> dict:
    """FLOPs, bytes (each matrix moved once), intensity and roofline time of an (m x k) @ (k x n) product on GPU G."""
    flops = 2 * m * k * n
    nbytes = bytes_per * (m * k + k * n + m * n)
    return {"flops": flops, "bytes": nbytes, "intensity": flops / nbytes,
            "time": max(flops / G["flops"], nbytes / G["bw"])}


def kernel_table(phase: str, tokens: int = 512, batch: int = 1, context: int = 2048) -> dict:
    """Roofline time of the kernels of one step of the 6.7B model: prefill of `tokens` tokens, or decode of `batch`
    sequences each attending to `context` cached tokens. Attention in prefill is a fused (flash) kernel over a causal
    mask; in decode it reads the KV cache. Returns per-kernel time over all layers, share and intensity."""
    d, f, L, V = LLAMA["d"], LLAMA["ffn"], LLAMA["layers"], LLAMA["vocab"]
    m = tokens if phase == "prefill" else batch
    ks = {"qkv": matmul_cost(m, d, 3 * d), "o_proj": matmul_cost(m, d, d), "gate_up": matmul_cost(m, d, 2 * f),
          "down": matmul_cost(m, f, d)}
    if phase == "prefill":
        fl = 2 * 2 * tokens * tokens * d / 2                    # QK^T and PV, causal half
        by = 2 * 4 * tokens * d                                 # read Q, K, V, write O
    else:
        fl = 2 * 2 * batch * context * d
        by = 2 * 2 * batch * context * d                        # read K and V of every sequence
    ks["attention"] = {"flops": fl, "bytes": by, "intensity": fl / by, "time": max(fl / G["flops"], by / G["bw"])}
    rows = {k: {"time": L * v["time"], "intensity": v["intensity"]} for k, v in ks.items()}
    head = matmul_cost(m, d, V)
    rows["lm_head"] = {"time": head["time"], "intensity": head["intensity"]}
    total = sum(r["time"] for r in rows.values())
    for r in rows.values():
        r["share"] = r["time"] / total
    return {"rows": dict(sorted(rows.items(), key=lambda kv: -kv[1]["time"])), "total": total}


def knee_prediction(d: int, peak: float, bw: float, bytes_per: int) -> float:
    """Batch at which W (d x d) @ X (d x b) reaches the ridge point peak / bw: solve 2 b d^2 / (bytes (d^2 + 2 b d))
    = peak / bw for b."""
    r = peak / bw
    c = 2 / bytes_per                       # intensity = c * b d / (d + 2 b)
    return r * d / (c * d - 2 * r)


def knee_from_times(times: dict) -> float:
    """Measured knee: where the flat floor (fastest step at 2 <= b <= 16; b = 1 runs a different, matrix-vector
    kernel) meets the line through the two largest batches."""
    bs = sorted(times)
    floor = min(times[b] for b in bs if 2 <= b <= 16)
    b1, b2 = bs[-2], bs[-1]
    slope = (times[b2] - times[b1]) / (b2 - b1)
    return b1 + (floor - times[b1]) / slope


# ---------------------------------------------- milestone 2: CPU measurements (machine dependent)
def cpu_knee(d: int = 8192, batches=(1, 2, 4, 8, 16, 32, 64, 128, 256), reps: int = 9) -> dict:
    """One CPU thread, float32. Times of W (d x d) @ X (d x b) (best of `reps` after a warm-up); copy bandwidth of a
    256 MB array (read + write); peak FLOP/s from b = 1024; predicted and measured knee."""
    import torch
    from aiguide import pretraining as pt
    torch.manual_seed(0)
    with pt.one_thread():
        a = torch.empty(2 ** 26)
        c = torch.empty_like(a)
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            c.copy_(a)
            best = min(best, time.perf_counter() - t0)
        bw = 2 * a.numel() * 4 / best
        del a, c
        W = torch.randn(d, d)
        times = {}
        for b in tuple(batches) + (1024,):
            X = torch.randn(d, b)
            W @ X
            best = float("inf")
            for _ in range(reps if b < 1024 else 3):
                t0 = time.perf_counter()
                W @ X
                best = min(best, time.perf_counter() - t0)
            times[b] = best
    peak = 2 * d * d * 1024 / times.pop(1024)
    return {"bw": bw, "peak": peak, "times": times, "gemv_bw": 4 * d * d / times[1],
            "predicted": knee_prediction(d, peak, bw, 4), "measured": knee_from_times(times)}


def cpu_profile(d_model: int = 256, n_layer: int = 4, ctx: int = 512, prompt_len: int = 448, runs: int = 20) -> dict:
    """One CPU thread, random weights (the GPT of inference.phase_timing). Median wall-clock time of a prefill of
    `prompt_len` tokens and of one decode step with a cache of `prompt_len` tokens, over `runs` runs after a warm-up;
    torch.profiler self-time shares of the top five operators of each phase."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    from aiguide import inference as inf
    from aiguide import pretraining as pt
    from aiguide.mini_gpt import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(pt.V, ctx, n_layer, d_model // 32, d_model)).eval()
    prompt = torch.randint(0, pt.V, (1, prompt_len))
    tok = prompt[:, -1:]
    out = {}
    with torch.no_grad(), pt.one_thread():
        base = inf.new_cache(model)
        inf.forward(model, prompt, base)
        fns = {"prefill": lambda c: inf.forward(model, prompt, c), "decode": lambda c: inf.forward(model, tok, c)}
        fresh = {"prefill": lambda: inf.new_cache(model), "decode": lambda: _copy_cache(base)}
        for name in ("prefill", "decode"):
            fns[name](fresh[name]())                             # warm-up
            ts = []
            for _ in range(runs):
                c = fresh[name]()
                t0 = time.perf_counter()
                fns[name](c)
                ts.append(time.perf_counter() - t0)
            c = fresh[name]()
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                fns[name](c)
            rows = [(e.key, e.self_cpu_time_total) for e in prof.key_averages()]
            total = sum(t for _, t in rows)
            rows.sort(key=lambda r: -r[1])
            out[name] = {"median": float(np.median(ts)), "top": [(k, t / total) for k, t in rows[:5]]}
    return out


def _copy_cache(cache):
    """Deep copy of an inference cache (a list of per-layer containers of tensors)."""
    import copy
    return copy.deepcopy(cache)


# ---------------------------------------------- milestone 3
def m3_prices(weights: float | None = None) -> dict:
    """Cost per million input and output tokens: model (prefill at 50% of peak; decode at the largest batch allowed by
    the SLO and memory with the naive mean context) against the simulator at its largest batch under the SLO, where GPU
    time is split between prefill (input) and decode (output)."""
    wb = weights if weights is not None else format_bytes()["int4-g128"]
    L = lengths()
    rb = roofline_batch(context=L["naive_context"], weights=wb)
    step = roofline_tpot(rb["batch"], L["naive_context"], wb)
    usd = G["price"] / 3600
    model = {"in": usd * 2 * N / (G["flops"] * MFU) * 1e6, "out": usd * step / rb["batch"] * 1e6, "batch": rb["batch"],
             "binding": "slo" if rb["slo"] <= rb["memory"] else "memory", "tpot": step}
    b = max_conc(weights=wb)
    s = simulate(conc=b, weights=wb)
    meas = {"in": usd * s["prefill_s"] / s["in_tok"] * 1e6, "out": usd * s["decode_s"] / s["out_tok"] * 1e6,
            "batch": s["batch"], "context": s["context"], "b": b}
    bias = roofline_batch(context=L["biased_context"], weights=wb)
    bias_out = usd * roofline_tpot(bias["batch"], L["biased_context"], wb) / bias["batch"] * 1e6
    same_out = usd * roofline_tpot(s["batch"], s["context"], wb) / s["batch"] * 1e6
    return {"bias_out": bias_out, "same_out": same_out,"model": model, "measured": meas, "dev_in": meas["in"] / model["in"] - 1,
            "dev_out": meas["out"] / model["out"] - 1, "biased_batch": bias, "lengths": L}


def capacity_plan(measured_peak: float = 20_000.0, factor: float = 3.0, a: float = 0.98, target: float = 0.999,
                  weights: float | None = None) -> dict:
    """GPUs for `factor` times the measured peak of output tokens/s with the int4 server at its SLO batch, and the
    replicas for availability `target` when each replica is up with probability `a` (eq. nplusk)."""
    wb = weights if weights is not None else format_bytes()["int4-g128"]
    b = max_conc(weights=wb)
    per = simulate(conc=b, weights=wb)["tok_s"]
    need = math.ceil(factor * measured_peak / per)
    n = I.replicas_for(need, a, target)
    return {"per_gpu": per, "need": need, "n": n, "spare": n - need, "p_need": I.availability_at_least(need, need, a),
            "p_n": I.availability_at_least(n, need, a)}


def retry_load_test(policy: str, capacity: float = 100.0, overload: float = 1.1, seconds: int = 400,
                    overload_until: int = 300, after: float = 0.8, window: int = 50, seed: int = 0) -> dict:
    """Per-second load test: `overload` x capacity new requests/s until `overload_until`, then `after` x capacity.
    Policies: 'unlimited' (up to 3 retries, a timed-out attempt wastes half a unit of capacity), 'none' (no retry,
    same waste), 'shed' (excess attempts are rejected at once at no cost, at most 1 retry, retries capped at 10% of new
    requests: the retry budget). Returns successful requests/s averaged over windows of `window` seconds."""
    rng = np.random.default_rng(seed)
    retries, waste, budget = {"unlimited": (3, 0.5, None), "none": (0, 0.5, None), "shed": (1, 0.0, 0.1)}[policy]
    pending = np.zeros(retries + 1)
    ok = np.zeros(seconds)
    for s in range(seconds):
        lam = (overload if s < overload_until else after) * capacity
        new = rng.poisson(lam)
        pending[0] += new
        if budget is not None and retries:
            pending[1:] = np.minimum(pending[1:], budget * new)    # retries beyond the budget are dropped
        total = pending.sum()
        p_ok = I.success_fraction(total, capacity, waste) if total else 1.0
        succ = rng.binomial(pending.astype(int), p_ok)
        ok[s] = succ.sum()
        failed = pending - succ
        nxt = np.zeros_like(pending)
        nxt[1:] = failed[:-1]
        pending = nxt
    wins = ok.reshape(-1, window).mean(axis=1)
    return {"windows": wins.tolist(), "overload_mean": float(ok[window:overload_until].mean())}


def m3() -> dict:
    """Milestone 3: prices, KV allocation comparison (infra.memory_table), capacity plan and load test."""
    mem = I.memory_table()
    kv = {k: {"batch": mem[k]["batch"], "tokens_per_s": mem[k]["tokens_per_s"], "preemptions": mem[k]["preemptions"]}
          for k in ("contiguous", "paged", "paged_wm")}
    return {"prices": m3_prices(), "kv": kv, "plan": capacity_plan(),
            "load": {p: retry_load_test(p) for p in ("unlimited", "none", "shed")}}
