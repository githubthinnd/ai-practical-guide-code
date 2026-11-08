"""Distributed training without a cluster (chapter: Distributed Training).

Workers are simulated as Python lists of arrays, so every algorithm can be checked against the single-device result
it must reproduce exactly: ring all-reduce against a plain sum, data parallelism against one large batch, a sharded
optimizer against an unsharded one, a column/row split of an MLP against the unsplit layer. Communication volumes,
pipeline bubbles, expert overflow and checkpoint waste are counted and compared with their closed forms.
Requires numpy (and torch for the data-parallel check).
"""
import math

import numpy as np


# ---------------------------------------------- listings
def ring_allreduce(xs):
    """Sum p vectors on a ring; returns (results, elements sent)."""
    p = len(xs)
    chunks = [np.array_split(x.astype(float), p) for x in xs]
    sent = 0
    for s in range(p - 1):                      # reduce-scatter
        msgs = [chunks[i][(i - s) % p].copy() for i in range(p)]
        for i in range(p):
            chunks[(i + 1) % p][(i - s) % p] += msgs[i]
            sent += msgs[i].size
    for s in range(p - 1):                      # all-gather
        msgs = [chunks[i][(i + 1 - s) % p].copy() for i in range(p)]
        for i in range(p):
            chunks[(i + 1) % p][(i + 1 - s) % p] = msgs[i]
            sent += msgs[i].size
    return [np.concatenate(c) for c in chunks], sent


def tensor_parallel_mlp(X, A, B, t):
    """GELU(X A) B with A split by columns, B by rows over t ranks."""
    A_parts = np.array_split(A, t, axis=1)
    B_parts = np.array_split(B, t, axis=0)
    partial = [gelu(X @ Ai) @ Bi for Ai, Bi in zip(A_parts, B_parts)]
    return sum(partial)                         # one all-reduce


def pipeline_bubble(p, m):
    """GPipe schedule: p stages, m micro-batches, one time unit each
    for forward and backward; returns the idle fraction."""
    busy = 2 * m * p                            # stage-units of work
    total = 2 * (m + p - 1) * p                 # stage-units elapsed
    return 1 - busy / total


def young_interval(checkpoint_cost, mtbf):
    """Young's first-order optimum time between checkpoints."""
    return math.sqrt(2 * checkpoint_cost * mtbf)


# ---------------------------------------------- helpers (not printed)
def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def allreduce_check(p: int = 4, n: int = 1003, seed: int = 0) -> dict:
    """Ring all-reduce against np.sum; elements sent per worker against 2(p-1)n/p; naive reduce-to-root volume."""
    rng = np.random.default_rng(seed)
    xs = [rng.standard_normal(n) for _ in range(p)]
    res, sent = ring_allreduce(xs)
    ref = np.sum(xs, axis=0)
    return {"max_err": max(float(np.max(np.abs(r - ref))) for r in res), "sent_per_worker": sent / p,
            "formula": 2 * (p - 1) * n / p, "naive_root": 2 * (p - 1) * n, "steps": 2 * (p - 1)}


def ring_time(nbytes: float, p: int, alpha: float, bandwidth: float) -> float:
    """alpha-beta time of ring all-reduce: 2(p-1) messages, each worker sending 2(p-1)/p of the data."""
    return 2 * (p - 1) * alpha + 2 * (p - 1) / p * nbytes / bandwidth


def data_parallel_check(p: int = 4, batch: int = 64, seed: int = 0) -> dict:
    """Gradient of the mean loss over a batch equals the average of the p shard gradients (equal shards), and equals
    gradient accumulation over p micro-batches. A small MLP in float64."""
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(batch, 8, generator=g, dtype=torch.float64)
    y = torch.randint(0, 3, (batch,), generator=g)
    loss_fn = torch.nn.CrossEntropyLoss()

    def grads(xb, yb):
        model.zero_grad()
        loss_fn(model(xb), yb).backward()
        return torch.cat([q.grad.flatten() for q in model.parameters()]).clone()

    full = grads(X, y)
    shards = [grads(xb, yb) for xb, yb in zip(X.chunk(p), y.chunk(p))]
    dp = sum(shards) / p
    model.zero_grad()
    for xb, yb in zip(X.chunk(p), y.chunk(p)):
        (loss_fn(model(xb), yb) / p).backward()
    acc = torch.cat([q.grad.flatten() for q in model.parameters()])
    return {"dp_err": float((dp - full).abs().max()), "acc_err": float((acc - full).abs().max()),
            "n_params": int(full.numel())}


def adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return w - lr * mh / (np.sqrt(vh) + eps), m, v


def zero1_check(p: int = 4, n: int = 1000, steps: int = 5, seed: int = 0) -> dict:
    """ZeRO stage 1: each worker keeps Adam state for 1/p of the parameters, updates its shard with the averaged
    gradient, then the shards are all-gathered. Must equal unsharded Adam on the averaged gradient."""
    rng = np.random.default_rng(seed)
    w_ref = rng.standard_normal(n)
    m_ref, v_ref = np.zeros(n), np.zeros(n)
    w = w_ref.copy()
    idx = np.array_split(np.arange(n), p)
    ms, vs = [np.zeros(len(i)) for i in idx], [np.zeros(len(i)) for i in idx]
    for t in range(1, steps + 1):
        worker_grads = [rng.standard_normal(n) + 0.1 * w for _ in range(p)]
        g = np.mean(worker_grads, axis=0)                 # what reduce-scatter + all-gather deliver
        w_ref, m_ref, v_ref = adam_step(w_ref, g, m_ref, v_ref, t)
        new = np.empty(n)
        for k, i in enumerate(idx):
            new[i], ms[k], vs[k] = adam_step(w[i], g[i], ms[k], vs[k], t)
        w = new
    state_full = 2 * n
    state_shard = max(2 * len(i) for i in idx)
    return {"max_err": float(np.max(np.abs(w - w_ref))), "state_full": state_full, "state_per_worker": state_shard}


def zero_memory(psi: float, nd: int, k: int = 12) -> dict:
    """Bytes per device for mixed-precision Adam under ZeRO: baseline (2 + 2 + K) psi, then sharding the optimizer
    states, the gradients and the parameters over nd devices."""
    return {"baseline": (4 + k) * psi, "os": 4 * psi + k * psi / nd, "os_g": 2 * psi + (2 + k) * psi / nd,
            "os_g_p": (4 + k) * psi / nd}


def tensor_parallel_check(t_values=(1, 2, 4, 8), b: int = 16, d: int = 64, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((b, d))
    A = rng.standard_normal((d, 4 * d)) / math.sqrt(d)
    B = rng.standard_normal((4 * d, d)) / math.sqrt(4 * d)
    ref = gelu(X @ A) @ B
    return {t: float(np.max(np.abs(tensor_parallel_mlp(X, A, B, t) - ref))) for t in t_values}


def simulate_gpipe(p: int, m: int) -> dict:
    """Discrete-time GPipe schedule: forward of micro-batch j on stage s at time s + j; backward in reverse order after
    all forwards. Returns makespan, busy fraction and the peak number of stored micro-batch activations per stage."""
    busy = np.zeros((p, 2 * (m + p - 1)), dtype=int)
    for s in range(p):
        for j in range(m):
            busy[s, s + j] = 1                                  # forward
            busy[s, (m + p - 1) + (p - 1 - s) + j] = 1          # backward, last stage first
    makespan = busy.shape[1]
    assert busy.sum() == 2 * m * p and busy.max() == 1
    return {"makespan": makespan, "idle": 1 - busy.sum() / busy.size, "formula": pipeline_bubble(p, m),
            "peak_activations_gpipe": m, "peak_activations_1f1b": min(m, p)}


def expert_overflow(tokens: int, experts: int, capacity_factor: float) -> float:
    """Exact expected fraction of tokens dropped when tokens pick experts uniformly at random and each expert
    accepts at most C = floor(capacity_factor * tokens / experts) tokens (binomial load per expert)."""
    C = int(capacity_factor * tokens / experts)
    p = 1 / experts
    excess = 0.0
    for k in range(C + 1, tokens + 1):
        logpk = (math.lgamma(tokens + 1) - math.lgamma(k + 1) - math.lgamma(tokens - k + 1)
                 + k * math.log(p) + (tokens - k) * math.log1p(-p))
        if logpk < -745:
            if k > tokens * p:
                break
            continue
        excess += (k - C) * math.exp(logpk)
    return experts * excess / tokens


def expert_overflow_sim(tokens: int, experts: int, capacity_factor: float, trials: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    C = int(capacity_factor * tokens / experts)
    loads = rng.multinomial(tokens, [1 / experts] * experts, size=trials)
    return float(np.maximum(loads - C, 0).sum() / (trials * tokens))


def checkpoint_waste(tau: float, cost: float, mtbf: float) -> float:
    """First-order waste per unit of useful work, f = cost/tau + tau/(2 mtbf) (checkpoint overhead plus half an
    interval of lost work per failure), converted to a fraction of wall-clock time, f / (1 + f)."""
    f = cost / tau + tau / (2 * mtbf)
    return f / (1 + f)


def simulate_checkpoint(tau: float, cost: float, mtbf: float, work: float = 2000.0, runs: int = 200,
                        seed: int = 0) -> float:
    """Wall-clock simulation with exponential failures: work proceeds in segments of tau followed by a checkpoint
    taking cost; a failure loses everything since the last completed checkpoint (restart time ignored). Returns the
    mean fraction of wall-clock time not spent on useful work."""
    rng = np.random.default_rng(seed)
    fractions = []
    for _ in range(runs):
        done, clock = 0.0, 0.0
        next_fail = rng.exponential(mtbf)
        while done < work:
            seg = min(tau, work - done)
            need = seg + cost
            if clock + need <= next_fail:
                clock += need
                done += seg
            else:
                clock = next_fail
                next_fail = clock + rng.exponential(mtbf)
        fractions.append(1 - work / clock)
    return float(np.mean(fractions))


def activation_bytes(s: int, b: int, h: int, a: int, layers: int) -> float:
    """Activation memory of a Transformer without recomputation or parallelism (16-bit): s b h (34 + 5 a s / h)
    bytes per layer (Korthikanti et al.)."""
    return layers * s * b * h * (34 + 5 * a * s / h)


def checkpoint_table(cost: float = 0.1, mtbf: float = 10.0, taus=(0.25, 0.5, 1.0, None, 2.0, 4.0)) -> dict:
    """First-order prediction and simulation of the wasted fraction for several checkpoint intervals; None stands for
    Young's interval."""
    out = {}
    for t in taus:
        tau = young_interval(cost, mtbf) if t is None else t
        out[round(tau, 4)] = {"formula": checkpoint_waste(tau, cost, mtbf), "sim": simulate_checkpoint(tau, cost, mtbf)}
    return out


def dp_step(n_params: float, tokens_per_gpu: int, p: int, mfu: float = 0.4, peak: float = 300e12,
            bandwidth: float = 100e9, alpha: float = 5e-6, grad_bytes: int = 2) -> dict:
    """Compute time of one data-parallel step (6 N FLOPs per token at the given MFU) and ring all-reduce time of the
    gradients; communication as a fraction of the step if it is not overlapped."""
    compute = 6 * n_params * tokens_per_gpu / (mfu * peak)
    comm = ring_time(grad_bytes * n_params, p, alpha, bandwidth)
    return {"compute": compute, "comm": comm, "fraction": comm / (compute + comm)}
