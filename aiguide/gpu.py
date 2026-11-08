"""GPU computing without a GPU (chapter: GPU Computing).

Every experiment has an answer known in advance and does not depend on the machine: a Python emulation of the CUDA
thread hierarchy, the number of 32-byte memory sectors a warp touches, the words a tiled matrix multiplication loads
from slow memory, the properties of number formats derived from their bit layout, and tiled attention with an online
softmax that must equal standard attention. Only the profiling section measures time. Requires numpy and torch.
"""
import math
import time

import numpy as np


# ---------------------------------------------- listings
def launch(kernel, grid, block, *args):
    """Run kernel once per thread, like kernel<<<grid, block>>>."""
    for block_idx in range(grid):
        for thread_idx in range(block):
            kernel(block_idx, block, thread_idx, *args)


def add_kernel(block_idx, block_dim, thread_idx, x, y, out, n):
    i = block_idx * block_dim + thread_idx   # global index
    if i < n:                                # last block overhangs
        out[i] = x[i] + y[i]


def warp_sectors(stride, word=4, sector=32, warp=32):
    """Sectors touched when thread t of a warp reads a[t * stride]."""
    addresses = [t * stride * word for t in range(warp)]
    return len({a // sector for a in addresses})


def tiled_matmul(A, B, T):
    """C = A B in T x T tiles; counts loads from slow memory."""
    n = A.shape[0]
    C = np.zeros((n, n))
    loads = 0
    for i in range(0, n, T):
        for j in range(0, n, T):
            acc = np.zeros((T, T))              # stays in fast memory
            for k in range(0, n, T):
                a, b = A[i:i + T, k:k + T], B[k:k + T, j:j + T]
                loads += a.size + b.size
                acc += a @ b
            C[i:i + T, j:j + T] = acc           # one store per tile
    return C, loads


def flash_attention(Q, K, V, block):
    """Exact attention by blocks of keys, with an online softmax."""
    n, d = Q.shape
    m = np.full(n, -np.inf)                     # running row maxima
    s = np.zeros(n)                             # running sums
    O = np.zeros((n, d))
    for j in range(0, K.shape[0], block):
        S = Q @ K[j:j + block].T / math.sqrt(d)
        m_new = np.maximum(m, S.max(axis=1))
        scale = np.exp(m - m_new)               # rescale the old part
        P = np.exp(S - m_new[:, None])
        s = s * scale + P.sum(axis=1)
        O = O * scale[:, None] + P @ V[j:j + block]
        m = m_new
    return O / s[:, None]


# ---------------------------------------------- helpers (not printed)
def vector_add(n: int, block: int = 256, seed: int = 0) -> dict:
    """Run add_kernel through the emulated launch; grid = ceil(n / block)."""
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    out = np.full(n, np.nan)
    grid = (n + block - 1) // block
    launch(add_kernel, grid, block, x, y, out, n)
    return {"grid": grid, "threads": grid * block, "idle": grid * block - n, "max_err": float(np.max(np.abs(out - (x + y))))}


def coalescing_table(strides=(1, 2, 4, 8, 16, 32)) -> dict:
    """Sectors per warp and load efficiency (useful bytes / bytes fetched) for 4-byte words."""
    out = {}
    for s in strides:
        sec = warp_sectors(s)
        out[s] = {"sectors": sec, "bytes": sec * 32, "efficiency": 32 * 4 / (sec * 32)}
    return out


def matmul_traffic(n: int = 64, tiles=(1, 4, 8, 16, 32), seed: int = 0) -> dict:
    """Words loaded by tiled_matmul for several tile sizes, against the formula 2 n^3 / T, and correctness."""
    rng = np.random.default_rng(seed)
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    ref = A @ B
    out = {}
    for T in tiles:
        C, loads = tiled_matmul(A, B, T)
        out[T] = {"loads": loads, "formula": 2 * n ** 3 // T, "err": float(np.max(np.abs(C - ref))),
                  "fast_words": 3 * T * T, "intensity": 2 * n ** 3 / ((loads + n * n) * 4)}
    return out


GPU_G = {"flops": 300e12, "bandwidth": 2e12}


def linear_layer_intensity(batch: int, d_in: int, d_out: int, bytes_per: int = 2) -> dict:
    """FLOPs, bytes and arithmetic intensity of Y = X W for X (batch, d_in), W (d_in, d_out), each matrix moved once;
    roofline time on GPU G."""
    flops = 2 * batch * d_in * d_out
    nbytes = bytes_per * (batch * d_in + d_in * d_out + batch * d_out)
    t = max(flops / GPU_G["flops"], nbytes / GPU_G["bandwidth"])
    return {"flops": flops, "bytes": nbytes, "intensity": flops / nbytes, "time": t,
            "bound": "compute" if flops / nbytes > GPU_G["flops"] / GPU_G["bandwidth"] else "memory"}


def format_info(exp_bits: int, man_bits: int, ieee: bool = True) -> dict:
    """Machine epsilon, largest finite value, smallest normal and smallest subnormal of a binary format. ieee=False is
    the FP8 E4M3 convention: no infinities, only the all-ones exponent with all-ones mantissa is NaN."""
    bias = 2 ** (exp_bits - 1) - 1
    if ieee:
        max_val = (2 - 2.0 ** -man_bits) * 2.0 ** (2 ** exp_bits - 2 - bias)
    else:
        max_val = (2 - 2 * 2.0 ** -man_bits) * 2.0 ** (2 ** exp_bits - 1 - bias)
    return {"bits": 1 + exp_bits + man_bits, "eps": 2.0 ** -man_bits, "max": max_val, "min_normal": 2.0 ** (1 - bias),
            "min_subnormal": 2.0 ** (1 - bias - man_bits)}


FORMATS = {"FP32": (8, 23, True), "TF32": (8, 10, True), "BF16": (8, 7, True), "FP16": (5, 10, True),
           "FP8 E5M2": (5, 2, True), "FP8 E4M3": (4, 3, False)}


def formats_table() -> dict:
    """format_info for every format, checked against torch.finfo where torch has the dtype."""
    import torch

    dtypes = {"FP32": torch.float32, "BF16": torch.bfloat16, "FP16": torch.float16, "FP8 E5M2": torch.float8_e5m2,
              "FP8 E4M3": torch.float8_e4m3fn}
    out = {}
    for name, (e, m, ieee) in FORMATS.items():
        info = format_info(e, m, ieee)
        if name in dtypes:
            fi = torch.finfo(dtypes[name])
            info["torch"] = {"eps": float(fi.eps), "max": float(fi.max), "min_normal": float(fi.tiny)}
        out[name] = info
    return out


def accumulation_error(sizes=(256, 1024, 4096, 16384), seed: int = 0) -> dict:
    """Relative error of a dot product of BF16-rounded inputs when the running sum is kept in BF16 or in FP32, against
    the exact (float64) dot product of the same rounded inputs."""
    import torch

    out = {}
    for n in sizes:
        g = torch.Generator().manual_seed(seed)
        a = torch.rand(n, generator=g, dtype=torch.float64).to(torch.bfloat16)
        b = torch.rand(n, generator=g, dtype=torch.float64).to(torch.bfloat16)
        prods = (a.double() * b.double())
        exact = float(prods.sum())
        acc16 = torch.zeros((), dtype=torch.bfloat16)
        acc32 = torch.zeros((), dtype=torch.float32)
        for p in prods:
            acc16 = (acc16.double() + p).to(torch.bfloat16)
            acc32 = (acc32.double() + p).to(torch.float32)
        out[n] = {"exact": exact, "bf16": abs(float(acc16) - exact) / exact, "fp32": abs(float(acc32) - exact) / exact}
    return out


def fp8_scaling(n: int = 100000, sigma: float = 1e-4, seed: int = 0) -> dict:
    """Small values (sigma 1e-4, like gradients) cast to FP8 with and without a per-tensor scale that maps the largest
    magnitude to the format's maximum: fraction flushed to zero and median relative error of the non-zero values."""
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float32) * sigma
    out = {}
    for name, dt, fmax in (("E4M3", torch.float8_e4m3fn, 448.0), ("E5M2", torch.float8_e5m2, 57344.0)):
        for scaled in (False, True):
            s = fmax / float(x.abs().max()) if scaled else 1.0
            y = (x * s).to(dt).to(torch.float32) / s
            zero = float((y == 0).float().mean())
            rel = ((y - x).abs() / x.abs())[y != 0]
            out[(name, scaled)] = {"zero": zero, "median_rel": float(rel.median()) if rel.numel() else float("nan"),
                                   "scale": s}
    return out


def attention_reference(Q, K, V):
    S = Q @ K.T / math.sqrt(Q.shape[1])
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return (P / P.sum(axis=1, keepdims=True)) @ V


def attention_check(n: int = 512, d: int = 64, blocks=(32, 128, 512), seed: int = 0) -> dict:
    """Largest difference between flash_attention and standard attention, with large logits to test stability."""
    rng = np.random.default_rng(seed)
    Q, K, V = (rng.standard_normal((n, d)) * 4 for _ in range(3))
    ref = attention_reference(Q, K, V)
    return {b: float(np.max(np.abs(flash_attention(Q, K, V, b) - ref))) for b in blocks}


def attention_traffic(n: int, d: int, block_q: int, block_k: int | None = None) -> dict:
    """Elements read or written in slow memory (HBM). Standard: read Q, K (2nd), write and read S (2n^2), write and
    read P (2n^2), read V (nd), write O (nd). Tiled with query blocks in the outer loop: read each Q block and write each
    O block once (2nd), read all of K and V once per query block (2nd n/block_q)."""
    standard = 4 * n * d + 4 * n * n
    tiled = 2 * n * d + 2 * n * d * math.ceil(n / block_q)
    return {"standard": standard, "tiled": tiled, "ratio": standard / tiled}


# ---------------------------------------------- profiling (machine dependent)
def profile_step(steps: int = 6, d_model: int = 64, T: int = 64, B: int = 16, seed: int = 0) -> dict:
    """Wall-clock time of each training step of a small GPT on the CPU (one thread), and the operator table of
    torch.profiler for one step after warm-up: self CPU time share of the top operators."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from aiguide import pretraining as pt
    from aiguide.mini_gpt import GPT, GPTConfig

    with pt.one_thread():
        torch.manual_seed(seed)
        model = GPT(GPTConfig(pt.V, T, 2, max(1, d_model // 16), d_model))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(seed)
        batch = torch.randint(0, pt.V, (B, T + 1), generator=g)

        def step():
            loss = pt.next_token_loss(model, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()

        times = []
        for _ in range(steps):
            t0 = time.perf_counter()
            step()
            times.append(time.perf_counter() - t0)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            step()
        rows = [(e.key, e.self_cpu_time_total) for e in prof.key_averages()]
    total = sum(t for _, t in rows)
    rows.sort(key=lambda r: -r[1])
    return {"times": times, "top": [(k, t / total) for k, t in rows[:8]], "n_ops": len(rows)}


def amdahl(fraction: float, speedup: float) -> float:
    """Overall speed-up when a part taking `fraction` of the time becomes `speedup` times faster."""
    return 1 / ((1 - fraction) + fraction / speedup)
