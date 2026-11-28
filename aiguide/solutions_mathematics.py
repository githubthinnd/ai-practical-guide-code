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
