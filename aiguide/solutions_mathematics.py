"""Worked answers to the [C] exercises of the part "Mathematics for AI" (Appendix E).

Each function reproduces numbers printed in book/appendices/solutions/mathematics/{vi,en}.tex, reusing the chapter
modules (linear_algebra, calculus, probability, statistics).
"""
import math

from aiguide import calculus as C, linear_algebra as LA, probability as P, statistics as ST


# ---------------------------------------------- linear-algebra:c1, c2
def vectors_c1(u=(1, 2, 2), v=(2, 0, 1)) -> dict:
    u, v = list(u), list(v)
    return {"dot": LA.dot(u, v), "l1": LA.norm(u, 1), "l2": LA.norm(u, 2), "linf": LA.norm(u, math.inf),
            "norm_v": LA.norm(v, 2), "cos": LA.cosine(u, v)}


M_C2 = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]
NULL_C2 = [-1, -1, 1]


def rank_null_c2() -> dict:
    r = LA.rank(M_C2)
    residual = [LA.dot(row, NULL_C2) for row in M_C2]
    return {"rank": r, "nullity": len(M_C2[0]) - r, "residual": residual}


# ---------------------------------------------- calculus-optimization:c1, c2
def f_c1(x, y):
    return x * x * y + y ** 3 - 3 * y


def grad_c1(x, y):
    return (2 * x * y, x * x + 3 * y * y - 3)


def hess_c1(x, y):
    return [[2 * y, 2 * x], [2 * x, 6 * y]]


def stationary_c1() -> dict:
    """All stationary points of f (2xy = 0 and x^2 + 3y^2 = 3) with the eigenvalues of the Hessian."""
    import numpy as np
    pts = [(0.0, 1.0), (0.0, -1.0), (math.sqrt(3), 0.0), (-math.sqrt(3), 0.0)]
    out = []
    for x, y in pts:
        ev = sorted(np.linalg.eigvalsh(np.array(hess_c1(x, y))).tolist())
        kind = "min" if ev[0] > 0 else "max" if ev[1] < 0 else "saddle"
        out.append({"point": (x, y), "grad": grad_c1(x, y), "eig": ev, "kind": kind, "f": f_c1(x, y)})
    at11 = sorted(np.linalg.eigvalsh(np.array(hess_c1(1, 1))).tolist())
    return {"grad11": grad_c1(1, 1), "hess11": hess_c1(1, 1), "eig11": at11, "points": out}


def backprop_c2(w=2.0, b=1.0, x=3.0, y=5.0) -> dict:
    """Forward and backward pass of L = (w x + b - y)^2 by hand and with the chapter's Value class."""
    z = w * x + b
    r = z - y
    L = r * r
    dr = 2 * r
    vw, vb, vx = C.Value(w), C.Value(b), C.Value(x)
    out = (vw * vx + vb - y) ** 2
    out.backward()
    return {"z": z, "r": r, "L": L, "dL_dr": dr, "dL_dz": dr, "dL_dw": dr * x, "dL_db": dr, "dL_dx": dr * w,
            "value": {"L": out.data, "w": vw.grad, "b": vb.grad, "x": vx.grad}}


# ---------------------------------------------- probability:c1, c2
def bayes_c1(prior=0.2, sens=0.98, fpr=0.01, population=10_000) -> dict:
    nf = P.natural_frequencies(population, prior, sens, 1 - fpr)
    return {"tp": prior * sens, "fp": (1 - prior) * fpr, "posterior": P.posterior(prior, sens, 1 - fpr), **nf,
            "flagged": nf["sick_pos"] + nf["healthy_pos"]}


def moments_c2(values=(-1, 0, 2), probs=(0.2, 0.5, 0.3), copies: int = 50) -> dict:
    mean, var = P.moments(list(values), list(probs))
    second = sum(v * v * p for v, p in zip(values, probs))
    return {"mean": mean, "second": second, "var": var, "sum_mean": copies * mean, "sum_var": copies * var,
            "sum_sd": math.sqrt(copies * var)}


# ---------------------------------------------- statistics-information:c1, c2
def ci_c1(k: int = 30, n: int = 500) -> dict:
    p = k / n
    return {"p_hat": p, "se": ST.prop_se(p, n), "wald": ST.wald_ci(k, n), "wilson": ST.wilson_ci(k, n),
            "z": ST.Z.inv_cdf(0.975)}


def entropy_c2(p=(0.25, 0.25, 0.5), q_true=(0.9, 0.5, 0.1, 0.99)) -> dict:
    losses = [-math.log(q) for q in q_true]
    return {"entropy_bits": ST.entropy(list(p), 2), "losses": losses, "total": sum(losses),
            "mean": sum(losses) / len(losses),
            "mean_via_cross_entropy": sum(ST.cross_entropy([1.0], [q]) for q in q_true) / len(q_true)}


# ============================================== [N] exercises (Appendix E, advanced)
# ---------------------------------------------- linear-algebra:n1, n2
def pythagoras_lstsq(m: int = 8, n: int = 3, trials: int = 5, seed: int = 0) -> float:
    """Largest violation of ||Ax - b||^2 = ||Ax_hat - b||^2 + ||A(x - x_hat)||^2 over random A, b, x."""
    import numpy as np
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        A, b = rng.normal(size=(m, n)), rng.normal(size=m)
        xh = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(5):
            x = rng.normal(size=n)
            lhs = np.sum((A @ x - b) ** 2)
            rhs = np.sum((A @ xh - b) ** 2) + np.sum((A @ (x - xh)) ** 2)
            worst = max(worst, abs(lhs - rhs) / lhs)
    return worst


def symmetric_eigen_check(n: int = 6, trials: int = 20, seed: int = 0) -> dict:
    """Largest imaginary part of the eigenvalues of random real symmetric matrices (general eig solver) and largest
    |u.v| between unit eigenvectors of distinct eigenvalues."""
    import numpy as np
    rng = np.random.default_rng(seed)
    imag, dot = 0.0, 0.0
    for _ in range(trials):
        B = rng.normal(size=(n, n))
        A = B + B.T
        w, V = np.linalg.eig(A)
        imag = max(imag, float(np.abs(w.imag).max()))
        V = np.real(V) / np.linalg.norm(np.real(V), axis=0)
        G = np.abs(V.T @ V - np.eye(n))
        dot = max(dot, float(G.max()))
    return {"imag": imag, "dot": dot}


# ---------------------------------------------- calculus-optimization:n1  descent lemma
def descent_example(lams=(1.0, 10.0), x0=(1.0, 1.0), eta: float = 0.15) -> dict:
    """f(x) = 1/2 sum lam_i x_i^2 (the chapter's flat bowl): one gradient step against the descent-lemma bound."""
    L = max(lams)
    f = lambda x: 0.5 * sum(l * v * v for l, v in zip(lams, x))
    g = [l * v for l, v in zip(lams, x0)]
    g2 = sum(v * v for v in g)
    x1 = [v - eta * gi for v, gi in zip(x0, g)]
    return {"f0": f(x0), "g2": g2, "f1": f(x1), "bound": f(x0) - eta * (1 - L * eta / 2) * g2, "x1": x1, "L": L}


def descent_lemma_random(trials: int = 200, seed: int = 0) -> float:
    """Smallest slack bound - f(x - eta grad) for the softplus sum f(x) = sum log(1 + exp(a_i.x)), whose Hessian has
    eigenvalues in [0, ||A||^2 / 4], at random points and step sizes eta < 2 / L. Nonnegative if the lemma holds."""
    import numpy as np
    rng = np.random.default_rng(seed)
    worst = math.inf
    for _ in range(trials):
        A = rng.normal(size=(6, 3))
        L = np.linalg.norm(A, 2) ** 2 / 4
        f = lambda x: float(np.sum(np.logaddexp(0, A @ x)))
        x = rng.normal(size=3) * 2
        g = A.T @ (1 / (1 + np.exp(-(A @ x))))
        eta = rng.uniform(0.01, 1.99) / L
        bound = f(x) - eta * (1 - L * eta / 2) * float(g @ g)
        worst = min(worst, bound - f(x - eta * g))
    return worst


# ---------------------------------------------- calculus-optimization:n2  Newton's method
def newton_ratios(x0: float = 0.5, steps: int = 4) -> list:
    """f(x) = x - ln x: e_{k+1} / e_k^2 for Newton's method (exactly 1, since 1 - x_{k+1} = (1 - x_k)^2)."""
    xs = C.newton_1d(lambda x: 1 - 1 / x, lambda x: 1 / x ** 2, x0, steps)
    e = [abs(1 - x) for x in xs]
    return [e[k + 1] / e[k] ** 2 for k in range(len(e) - 1)]


def newton_generic(x0: float = 1.0, steps: int = 5) -> dict:
    """f(x) = exp(x) - 2x (minimum at ln 2, f'' = exp > 0, f''' = exp bounded): e_{k+1} / e_k^2 tends to
    f'''(x*) / (2 f''(x*)) = 1/2."""
    xstar = math.log(2)
    xs = C.newton_1d(lambda x: math.exp(x) - 2, lambda x: math.exp(x), x0, steps)
    e = [abs(x - xstar) for x in xs]
    return {"errors": e, "ratios": [e[k + 1] / e[k] ** 2 for k in range(len(e) - 1) if e[k] > 1e-7]}


# ---------------------------------------------- probability:n1, n2
def poisson_loglik(lam: float, xs) -> float:
    return sum(x * math.log(lam) - lam - math.lgamma(x + 1) for x in xs)


def poisson_mle_grid(n: int = 30, lam: float = 3.0, seed: int = 0) -> dict:
    """A Poisson(lam) sample; the maximizer of the log-likelihood on a fine grid against the sample mean."""
    import numpy as np
    rng = np.random.default_rng(seed)
    xs = rng.poisson(lam, n).tolist()
    grid = np.linspace(0.01, 10, 99901)
    ll = [poisson_loglik(g, xs) for g in grid]
    return {"mean": sum(xs) / n, "argmax": float(grid[int(np.argmax(ll))]), "xs": xs}


def expfam_moments(kind: str, eta: float, h: float = 1e-4) -> dict:
    """A'(eta), A''(eta) by central differences of A(eta) = log sum_x h(x) exp(eta T(x)), against E[T], Var[T]."""
    if kind == "bernoulli":
        support, logh = [0, 1], [0.0, 0.0]
    else:                                                  # Poisson, truncated where the mass is negligible
        support = list(range(200))
        logh = [-math.lgamma(x + 1) for x in support]

    def A(e):
        m = max(lh + e * x for lh, x in zip(logh, support))
        return m + math.log(sum(math.exp(lh + e * x - m) for lh, x in zip(logh, support)))

    a = A(eta)
    p = [math.exp(lh + eta * x - a) for lh, x in zip(logh, support)]
    mean = sum(pi * x for pi, x in zip(p, support))
    var = sum(pi * (x - mean) ** 2 for pi, x in zip(p, support))
    return {"A1": (A(eta + h) - A(eta - h)) / (2 * h), "A2": (A(eta + h) - 2 * a + A(eta - h)) / h ** 2,
            "mean": mean, "var": var}


# ---------------------------------------------- statistics-information:n2  Wilson interval
def wilson_by_quadratic(k: int, n: int, z: float) -> tuple:
    """Roots of (1 + z^2/n) p^2 - (2 p_hat + z^2/n) p + p_hat^2 = 0."""
    ph = k / n
    a, b, c = 1 + z * z / n, -(2 * ph + z * z / n), ph * ph
    disc = b * b - 4 * a * c
    return ((-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a), disc)


# ================================================================ [A] exercises (reference answers)
# ---------------------------------------------- linear-algebra:a1  collinear advertising spend
def collinear_ads(n: int = 200, offline_sd: float = 0.05, seed: int = 0) -> dict:
    """Revenue = 200 + 3 * online + noise; total = online + 50 + tiny noise (offline spend almost constant).
    OLS on [1, online, total]: singular values, condition numbers, the near-null direction, the unstable coefficients
    and their stable sum, bootstrap refits, and the fit without the redundant column."""
    import numpy as np
    rng = np.random.default_rng(seed)
    online = rng.uniform(10, 100, n)
    total = online + 50 + rng.normal(0, offline_sd, n)
    revenue = 200 + 3 * online + rng.normal(0, 20, n)
    X = np.c_[np.ones(n), online, total]
    beta = np.linalg.lstsq(X, revenue, rcond=None)[0]
    _, s, Vt = np.linalg.svd(X)
    v = Vt[-1] / Vt[-1][1]                                   # scaled so that the 'online' entry is 1
    Z = X[:, 1:]
    Zs = (Z - Z.mean(0)) / Z.std(0)
    boots = []
    for b in (1, 2, 3):
        idx = np.random.default_rng(b).choice(n, n)
        boots.append(np.linalg.lstsq(X[idx], revenue[idx], rcond=None)[0])
    return {"beta": beta, "sum": float(beta[1] + beta[2]), "sv": s, "cond": float(s[0] / s[-1]),
            "cond_std": float(np.linalg.cond(Zs)), "corr": float(np.corrcoef(online, total)[0, 1]), "null": v,
            "boots": boots, "reduced": np.linalg.lstsq(X[:, :2], revenue, rcond=None)[0]}


# ---------------------------------------------- linear-algebra:a2  SVD compression of a grayscale image
def synthetic_image(size: int = 256, seed: int = 0):
    """A deterministic grayscale test image in [0, 1]: smooth shading, a disk, stripes, a square and pixel noise."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    img = 0.3 + 0.3 * x * y + 0.15 * np.sin(6 * np.pi * x) * np.cos(4 * np.pi * y)
    img += 0.25 * ((x - 0.35) ** 2 + (y - 0.4) ** 2 < 0.04)
    img += 0.2 * ((np.abs(x - 0.75) < 0.12) & (np.abs(y - 0.7) < 0.12))
    img += 0.1 * (np.sin(40 * np.pi * (x + y)) > 0) * (x > 0.5) * (y < 0.4)
    img += 0.02 * rng.standard_normal((size, size))
    return np.clip(img, 0, 1)


def svd_compression(ks=(5, 20, 50), size: int = 256, seed: int = 0) -> dict:
    """Storage k (m + n + 1) against m n, the measured relative Frobenius error of the rank-k truncation, and the
    Eckart-Young prediction sqrt(sum_{i>k} s_i^2 / sum_i s_i^2)."""
    import numpy as np
    A = synthetic_image(size, seed)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    m, n = A.shape
    out = {"s": s, "shape": (m, n)}
    for k in ks:
        Ak = (U[:, :k] * s[:k]) @ Vt[:k]
        out[k] = {"store": k * (m + n + 1), "ratio": k * (m + n + 1) / (m * n),
                  "err": float(np.linalg.norm(A - Ak) / np.linalg.norm(A)),
                  "eckart_young": float(np.sqrt((s[k:] ** 2).sum() / (s ** 2).sum()))}
    return out


# ---------------------------------------------- linear-algebra:a3  multi-head attention scores with einsum
def einsum_attention(B: int = 2, H: int = 3, T: int = 4, d: int = 5, seed: int = 0) -> dict:
    """scores[b, h, t, s] = sum_d Q[b, h, t, d] K[b, h, s, d] / sqrt(d) by np.einsum, by the chapter's pure-Python
    einsum (per batch and head), and by Q @ K^T."""
    import numpy as np
    rng = np.random.default_rng(seed)
    Q, K = rng.standard_normal((B, H, T, d)), rng.standard_normal((B, H, T, d))
    e = np.einsum("bhtd,bhsd->bhts", Q, K) / math.sqrt(d)
    m = Q @ K.swapaxes(-1, -2) / math.sqrt(d)
    mine = np.array([[LA.einsum("td,sd->ts", Q[b, h].tolist(), K[b, h].tolist()) for h in range(H)]
                     for b in range(B)]) / math.sqrt(d)
    return {"shape": e.shape, "diff_matmul": float(np.abs(e - m).max()), "diff_chapter": float(np.abs(e - mine).max())}


# ---------------------------------------------- calculus-optimization:a1  a feature measured in dollars
def badly_scaled_gd(n: int = 1000, steps: int = 10000, seed: int = 0) -> dict:
    """Least squares with an intercept, a revenue in dollars (5e7 to 1.5e8) and two features of order 1. Eigenvalues of the
    Hessian X^T X / n before and after standardization, gradient descent at eta above 2 / lambda_max (diverges), at
    eta = 1 / lambda_max for `steps` steps (stalls), and on standardized features at eta* = 2 / (lambda_min + lambda_max)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    price = rng.uniform(5e7, 1.5e8, n)
    x2, x3 = rng.standard_normal(n), rng.standard_normal(n)
    y = 3e-8 * price + x2 - x3 + rng.normal(0, 0.5, n)
    X = np.c_[np.ones(n), price, x2, x3]
    Z = np.c_[np.ones(n), (X[:, 1:] - X[:, 1:].mean(0)) / X[:, 1:].std(0)]

    def gd(A, eta, k):
        w, losses = np.zeros(A.shape[1]), []
        with np.errstate(all="ignore"):
            for _ in range(k):
                r = A @ w - y
                losses.append(float(np.mean(r ** 2) / 2))
                if not np.isfinite(losses[-1]):
                    break
                w = w - eta * A.T @ r / n
        return losses, w

    def opt_loss(A):
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        return float(np.mean((A @ w - y) ** 2) / 2)

    ev, ez = np.linalg.eigvalsh(X.T @ X / n), np.linalg.eigvalsh(Z.T @ Z / n)
    div, _ = gd(X, 2.2 / ev[-1], 5000)
    slow, w_slow = gd(X, 1.0 / ev[-1], steps)
    fast, _ = gd(Z, 2 / (ez[0] + ez[-1]), 50)
    best = opt_loss(Z)
    first = next(t for t, v in enumerate(fast) if v - best <= 1e-6 * (fast[0] - best))
    return {"eig": ev, "kappa": float(ev[-1] / ev[0]), "eig_std": ez, "kappa_std": float(ez[-1] / ez[0]),
            "div_first_nonfinite": len(div) - 1, "div_100": div[100], "slow_start": slow[0], "slow_end": slow[-1],
            "slow_w": w_slow, "opt": best, "opt_raw": opt_loss(X), "std_steps": first,
            "contraction": 1 - ev[0] / ev[-1], "eps": float(np.finfo(float).eps)}


# ---------------------------------------------- calculus-optimization:a2  tanh, exp and log for Value
class ValueExt(C.Value):
    """The chapter's Value with three more operations; each records its local derivative."""

    def tanh(self):
        t = math.tanh(self.data)
        return ValueExt(t, (self,), (1 - t * t,))

    def exp(self):
        e = math.exp(self.data)
        return ValueExt(e, (self,), (e,))

    def log(self):
        return ValueExt(math.log(self.data), (self,), (1 / self.data,))


def value_ops_check(points: int = 3, h: float = 1e-5, seed: int = 0) -> dict:
    """Relative error between backward() and central differences for tanh, exp, log at random points in (0.2, 2),
    and for the composition log(1 + exp(tanh(x)))."""
    import random
    rng = random.Random(seed)
    xs = [rng.uniform(0.2, 2.0) for _ in range(points)]
    fns = {"tanh": (lambda v: v.tanh(), math.tanh), "exp": (lambda v: v.exp(), math.exp),
           "log": (lambda v: v.log(), math.log),
           "composite": (lambda v: (1 + v.tanh().exp()).log() if False else ValueExt((1 + v.tanh().exp()).data,
                                                                                    ) if False else None, None)}
    out = {"points": xs}
    for name in ("tanh", "exp", "log", "composite"):
        worst = 0.0
        for x in xs:
            v = ValueExt(x)
            if name == "composite":
                e = v.tanh().exp()
                s = ValueExt(1 + e.data, (e,), (1.0,))           # 1 + e, written with ValueExt to keep .log()
                f = s.log()
                ref = lambda t: math.log(1 + math.exp(math.tanh(t)))
            else:
                f = fns[name][0](v)
                ref = fns[name][1]
            f.backward()
            numeric = (ref(x + h) - ref(x - h)) / (2 * h)
            worst = max(worst, abs(v.grad - numeric) / abs(numeric))
        out[name] = worst
    return out


# ---------------------------------------------- calculus-optimization:a3  condition number and steps
def condition_steps(kappas=(10, 100, 1000), factor: float = 1e-6) -> dict:
    """Steps of gd_quadratic with eta* = 2 / (1 + kappa) from x0 = (1, 1) until the norm shrinks by `factor`, against
    ln(factor) / ln(rho*) and the approximation (kappa + 1) / 2 * ln(1 / factor)."""
    out = {}
    for k in kappas:
        eta = 2 / (1 + k)
        rho = (k - 1) / (k + 1)
        bound = math.log(factor) / math.log(rho)
        norms = C.gd_quadratic((1.0, float(k)), eta, (1.0, 1.0), int(bound) + 10)
        steps = next(t for t, v in enumerate(norms) if v <= factor * norms[0])
        out[k] = {"eta": eta, "rho": rho, "formula": bound, "steps": steps,
                  "approx": (k + 1) / 2 * math.log(1 / factor)}
    return out


# ---------------------------------------------- probability:a1  accuracy on a balanced set is not precision
def defect_ppv(sens: float = 0.99, spec: float = 0.99, prevalence: float = 0.002, per: int = 100_000) -> dict:
    ppv = P.posterior(prevalence, sens, spec)
    defects = per * prevalence
    return {"ppv": ppv, "defects": defects, "caught": defects * sens, "false_alarms": (per - defects) * (1 - spec),
            "ppv_balanced": P.posterior(0.5, sens, spec)}


# ---------------------------------------------- probability:a2  Monte Carlo against the exact answer and the CLT
def revenue_mean_tail_mc(n: int = 100_000, customers: int = 100, seed: int = 0) -> dict:
    """P(mean revenue of 100 customers > 100) by the chapter's monte_carlo, with the exact value and the normal
    approximation, and both distances in standard errors."""
    def sampler(rng):
        total = 0
        for _ in range(customers):
            u = rng.random()
            total += 0 if u < 0.7 else (100 if u < 0.9 else 500)
        return total / customers

    est, se = P.monte_carlo(lambda m: 1.0 if m > 100 else 0.0, sampler, n, seed)
    exact = P.exact_mean_tail((0, 100, 500), (0.7, 0.2, 0.1), customers, 100)
    normal = P.clt_mean_tail(70, 22100, customers, 100)
    return {"est": est, "se": se, "exact": exact, "normal": normal, "z_exact": (est - exact) / se,
            "z_normal": (est - normal) / se}


# ---------------------------------------------- probability:a3  MAP against MLE as n grows
def map_vs_mle(ns=(10, 100, 1000), rate: float = 0.7, a: float = 2, b: float = 2) -> dict:
    out = {}
    for n in ns:
        heads = round(rate * n)
        _, _, mp = P.beta_posterior(a, b, heads, n)
        out[n] = {"map": mp, "gap": heads / n - mp, "gap_formula": (a - 1 - (a + b - 2) * rate) * -1 / (n + a + b - 2)}
    return out


# ---------------------------------------------- statistics-information:a1  a flawed experiment report
def report_issues(metrics: int = 15, alpha: float = 0.05) -> dict:
    return {"fwer": ST.fwer(metrics, alpha), "expected_false": metrics * alpha, "bonferroni": alpha / metrics,
            "peeking": ST.peeking_false_positive_rate()}


# ---------------------------------------------- statistics-information:a2  sample size against the minimum effect
def sample_size_table(base: float = 0.05, effects=(0.0025, 0.005, 0.01), powers=(0.8, 0.9)) -> dict:
    return {(e, pw): ST.sample_size_per_arm(base, base + e, power=pw) for e in effects for pw in powers}


# ---------------------------------------------- statistics-information:a3  paired bootstrap for an AUC difference
def auc(y, score) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    import numpy as np
    from scipy.stats import rankdata
    y = np.asarray(y)
    r = rankdata(score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_bootstrap_auc(n: int = 500, reps: int = 2000, seed: int = 0) -> dict:
    """Two scores on one test set sharing a common noise term (as two models share hard examples). Percentile 95%
    intervals for AUC_A - AUC_B by the paired bootstrap and by independent resampling for each model."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    common = rng.standard_normal(n)
    a = 1.2 * y + common + 0.6 * rng.standard_normal(n)
    b = 1.0 * y + common + 0.6 * rng.standard_normal(n)
    diff = auc(y, a) - auc(y, b)
    g = np.random.default_rng(seed + 1)
    paired, ind, pa, pb = [], [], [], []
    for _ in range(reps):
        i = g.integers(0, n, n)
        j = g.integers(0, n, n)
        if y[i].min() == y[i].max() or y[j].min() == y[j].max():
            continue
        A_i, B_i = auc(y[i], a[i]), auc(y[i], b[i])
        paired.append(A_i - B_i)
        pa.append(A_i)
        pb.append(B_i)
        ind.append(A_i - auc(y[j], b[j]))
    paired, ind = np.array(paired), np.array(ind)
    ci = lambda d: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    return {"auc_a": auc(y, a), "auc_b": auc(y, b), "diff": diff, "paired": ci(paired), "independent": ci(ind),
            "sd_paired": float(paired.std()), "sd_independent": float(ind.std()),
            "corr": float(np.corrcoef(pa, pb)[0, 1]), "positives": int(y.sum())}
