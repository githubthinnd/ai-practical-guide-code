"""Worked answers to the [C] exercises of the part "Getting Started and Computational Foundations" (Appendix E).

Each function reproduces numbers printed in book/appendices/solutions/foundations/{vi,en}.tex, reusing the chapter
modules (landscape, scientific, cs_foundations).
"""
import math

from aiguide import cs_foundations as CS, landscape as L, scientific as SC


# ---------------------------------------------- ai-landscape:c2, c3
def base_rate_c2(sens: float = 0.99, spec: float = 0.95, target: float = 0.5, prevalence: float = 0.01) -> dict:
    """PPV at prevalence 0.1% and 10%, and the specificity at which PPV reaches `target` at `prevalence`."""
    out = {p: {"tp": sens * p, "fp": (1 - spec) * (1 - p), "ppv": L.ppv(sens, spec, p)} for p in (0.001, 0.1)}
    # PPV = target  <=>  sens p = target / (1 - target) (1 - spec) (1 - p)
    fpr = sens * prevalence * (1 - target) / (target * (1 - prevalence))
    out["spec_needed"] = 1 - fpr
    return out


def campaign_c3(success: float = 0.1) -> dict:
    r = L.campaign_profit(success=success)
    return {"per_call_model": 0.30 * success * 300 - 5, "per_call_random": 0.10 * success * 300 - 5, **r}


# ---------------------------------------------- python-scientific:c1, c2
def strides_c1(shape=(64, 3, 32, 32), dtype="float32") -> dict:
    import numpy as np
    a = np.zeros(shape, dtype=dtype)
    t = a.transpose(0, 2, 3, 1)
    return {"nbytes": a.nbytes, "strides": a.strides, "t_shape": t.shape, "t_strides": t.strides,
            "shares": bool(np.shares_memory(a, t)), "t_contiguous": bool(t.flags["C_CONTIGUOUS"]),
            "t_base_is_a": t.base is a}


def lse_c2(xs=(-500.0, -501.0, -502.0)) -> dict:
    """Stable log-sum-exp and softmax; what the direct formula gives in float64 and in float32."""
    import numpy as np
    m = max(xs)
    shifted = [math.exp(x - m) for x in xs]
    with np.errstate(all="ignore"):
        e32 = np.exp(np.array(xs, dtype=np.float32))
        direct32_lse = float(np.log(e32.sum()))
        direct32_soft = (e32 / e32.sum()).tolist()
    e64 = [math.exp(x) for x in xs]
    return {"shifted": shifted, "sum": sum(shifted), "lse": SC.logsumexp(list(xs)), "softmax": SC.softmax(list(xs)),
            "exp_m500": math.exp(-500), "direct64_lse": math.log(sum(e64)),
            "direct64_soft": [v / sum(e64) for v in e64], "direct32_lse": direct32_lse, "direct32_soft": direct32_soft,
            "float32_tiny": float(np.finfo(np.float32).smallest_subnormal), "exp_m746": math.exp(-746)}


# ---------------------------------------------- cs-foundations:c1, c2, c3
CHAIN_C1 = (50, 10, 40, 30, 5)
ORDERS_C1 = {"((AB)C)D": (((0, 1), 2), 3), "(A(BC))D": ((0, (1, 2)), 3), "(AB)(CD)": ((0, 1), (2, 3)),
             "A((BC)D)": (0, ((1, 2), 3)), "A(B(CD))": (0, (1, (2, 3)))}


def chain_c1() -> dict:
    return {k: CS.chain_flops(CHAIN_C1, o) for k, o in ORDERS_C1.items()}


def amdahl_c2(serial: float = 0.05, cores=(4, 16, 64), n: int = 16, target: float = 12.0) -> dict:
    p = 1 - serial
    # 1 / (s + (1 - s) / n) >= target  <=>  s <= (1 / target - 1 / n) / (1 - 1 / n)
    s_max = (1 / target - 1 / n) / (1 - 1 / n)
    return {"speedup": {c: CS.amdahl(p, c) for c in cores}, "limit": 1 / serial, "serial_max": s_max,
            "check": CS.amdahl(1 - s_max, n)}


def intensity_c3(n: int = 4096, P: float = 1e13, W: float = 1e12, nbytes: int = 4) -> dict:
    dot = 2 * n / (2 * nbytes * n)                     # 2n FLOPs over two vectors read
    mat = 2 * n ** 3 / (3 * nbytes * n ** 2)           # read A, B, write C once each
    ridge = P / W
    return {"dot": dot, "matmul": mat, "ridge": ridge, "dot_rate": min(P, W * dot), "matmul_rate": min(P, W * mat)}


# ============================================== [N] exercises (Appendix E, advanced)
# ---------------------------------------------- ai-landscape:n1  exact performance of the reflex agent
def reflex_relative_chain(p: float):
    """The reflex agent's vacuum world seen from the agent: state (dirt here, dirt on the other square), ordered
    (0, 0), (0, 1), (1, 0), (1, 1). Returns the 4 x 4 transition matrix (rows sum to 1)."""
    q = 1 - p
    free = [q * q, q * p, p * q, p * p]                  # both squares clean after the action, each re-dirties w.p. p
    return [free, [0.0, 0.0, q, p], free, [0.0, q, 0.0, p]]


def reflex_stationary_closed(p: float) -> dict:
    """Closed-form stationary distribution and long-run number of clean squares of the reflex agent."""
    D = 1 - p + 2 * p ** 2 - p ** 3
    pi = [(1 - p) ** 4 / D, p * (1 - p) / D, p * (2 - p) * (1 - p) ** 2 / D, p ** 2 * (2 - p) / D]
    return {"D": D, "pi": pi, "perf": (2 - p) * (1 - p) * (1 - p + p * p) / D}


def reflex_stationary_numeric(p: float) -> dict:
    """Stationary distribution of reflex_relative_chain by a linear solve, and the performance it implies."""
    import numpy as np
    P = np.array(reflex_relative_chain(p))
    A = np.vstack([P.T - np.eye(4), np.ones(4)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(4), 1.0], rcond=None)[0]
    dirty = np.array([0, 1, 1, 2])
    return {"P": P, "pi": pi, "perf": float(2 - pi @ dirty)}


# ---------------------------------------------- ai-landscape:n2  sample size for a proportion
def sample_size(p: float, h: float, z: float = 1.96) -> dict:
    n = z * z * p * (1 - p) / h ** 2
    return {"n": n, "n_ceil": math.ceil(n)}


# ---------------------------------------------- cs-foundations:n1  present-key lookup cost, exactly
def present_key_cost_exact(n: int, m: int):
    """Average number of keys compared when looking up a stored key, averaged over the target key (uniform among the
    n stored keys) and over all m**n equally likely slot assignments; keys are appended in insertion order.
    Returned as a Fraction."""
    import itertools
    from fractions import Fraction
    total = Fraction(0)
    for slots in itertools.product(range(m), repeat=n):
        for i in range(n):                                 # key i is compared after every earlier key in its slot
            total += 1 + sum(1 for j in range(i) if slots[j] == slots[i])
    return total / (n * m ** n)


# ---------------------------------------------- cs-foundations:n2  unlimited retries
def charges_limit(q: float = 0.05, r: float = 0.1, T_values=(1, 2, 5, 10, 50)) -> dict:
    s = (1 - q) * (1 - r)
    finite = {T: (1 - q) * sum((1 - s) ** t for t in range(T)) for T in T_values}
    return {"s": s, "finite": finite, "limit": (1 - q) / s, "formula": 1 / (1 - r)}


def charges_simulated(q: float, r: float, n: int = 200_000, seed: int = 0) -> float:
    """Mean number of charges per request with unlimited retries (no idempotency key)."""
    import random
    rng = random.Random(seed)
    charges = 0
    for _ in range(n):
        while True:
            if rng.random() < q:                           # request lost: nothing charged, retry
                continue
            charges += 1
            if rng.random() >= r:                          # response arrives: stop
                break
    return charges / n


# ---------------------------------------------- python-scientific:n1  rounding error of summation
def summation_errors(n: int = 2 ** 16, seed: int = 0) -> dict:
    """Relative error of float32 sequential and pairwise summation of n uniform(0, 1) numbers against math.fsum of the
    same float32 values; and the first-order bounds (n - 1) eps / 2 and ceil(log2 n) eps / 2 with eps = 2**-23."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.random(n).astype(np.float32)
    exact = math.fsum(float(v) for v in x)
    s = np.float32(0.0)
    for v in x:
        s = np.float32(s + v)

    def pairwise(a):
        if len(a) == 1:
            return a[0]
        h = len(a) // 2
        return np.float32(pairwise(a[:h]) + pairwise(a[h:]))

    pw = pairwise(list(x))
    eps = 2.0 ** -23
    return {"seq": abs(float(s) - exact) / exact, "pair": abs(float(pw) - exact) / exact,
            "bound_seq": (n - 1) * eps / 2, "bound_pair": math.ceil(math.log2(n)) * eps / 2, "eps": eps}

