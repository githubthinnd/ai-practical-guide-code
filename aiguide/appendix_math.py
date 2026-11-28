"""Numerical checks for Appendix B "Mathematical Reference" (book/appendices/math-reference/{vi,en}.tex).

Every identity is evaluated on seeded random matrices and returns its largest absolute residual; every derivative is
compared with central finite differences; every inequality returns its smallest slack (right side minus left side)
over seeded random samples, so a negative value would be a counterexample. Markov, Chebyshev and Jensen are checked on
the empirical distribution of a sample, for which they hold exactly; Hoeffding is checked against exact binomial
tail probabilities.
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- helpers
def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _maxabs(a) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / e.sum()


def logsumexp(z: np.ndarray) -> float:
    m = float(np.max(z))
    return m + math.log(float(np.exp(z - m).sum()))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def num_grad(f, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central differences of a scalar function of an array of any shape; result has the shape of x."""
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[idx] = h
        g[idx] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def num_jac(g, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of a vector function, numerator layout: J[i, j] = d g_i / d x_j (m x d)."""
    x = np.array(x, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((g(x + e) - g(x - e)) / (2 * h))
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------- section 2: linear algebra identities
def identity_residuals(seed: int = 0, n: int = 4, m: int = 3) -> dict[str, float]:
    rng = _rng(seed)
    A, B, C = rng.normal(size=(m, n)), rng.normal(size=(n, m)), rng.normal(size=(m, m))
    S, T = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    x, y = rng.normal(size=n), rng.normal(size=n)
    c = 1.7
    out: dict[str, float] = {}
    out["transpose_product"] = _maxabs((A @ B).T - B.T @ A.T)
    out["inverse_product"] = _maxabs(np.linalg.inv(S @ T) - np.linalg.inv(T) @ np.linalg.inv(S))
    out["inverse_transpose"] = _maxabs(np.linalg.inv(S.T) - np.linalg.inv(S).T)
    out["bilinear_transpose"] = abs(x @ S @ y - y @ S.T @ x)
    out["quadratic_symmetric_part"] = abs(x @ S @ x - 0.5 * x @ (S + S.T) @ x)
    out["trace_cyclic_2"] = abs(np.trace(A @ B) - np.trace(B @ A))
    out["trace_cyclic_3"] = max(abs(np.trace(A @ B @ C) - np.trace(C @ A @ B)),
                                abs(np.trace(A @ B @ C) - np.trace(B @ C @ A)))
    sv = np.linalg.svd(A, compute_uv=False)
    out["frobenius"] = max(abs(np.sum(A ** 2) - np.trace(A.T @ A)), abs(np.sum(A ** 2) - np.sum(sv ** 2)))
    lam = np.linalg.eigvals(S)  # possibly complex
    out["trace_eigen"] = abs(np.trace(S) - np.sum(lam))
    out["det_eigen"] = abs(np.linalg.det(S) - np.prod(lam))
    out["det_product"] = abs(np.linalg.det(S @ T) - np.linalg.det(S) * np.linalg.det(T))
    out["det_scale"] = abs(np.linalg.det(c * S) - c ** n * np.linalg.det(S))
    out["det_inverse"] = abs(np.linalg.det(np.linalg.inv(S)) - 1 / np.linalg.det(S))
    out["det_transpose"] = abs(np.linalg.det(S.T) - np.linalg.det(S))
    # mean and covariance of an affine map, on a large sample: exact for the sample moments
    Sigma = _spd(rng, n)
    X = rng.multivariate_normal(np.zeros(n), Sigma, size=2000)
    bvec = rng.normal(size=m)
    Y = X @ A.T + bvec
    out["affine_mean"] = _maxabs(Y.mean(axis=0) - (A @ X.mean(axis=0) + bvec))
    out["affine_cov"] = _maxabs(np.cov(Y.T) - A @ np.cov(X.T) @ A.T)
    return out


def decomposition_residuals(seed: int = 1, m: int = 6, n: int = 4, k: int = 2) -> dict[str, float]:
    rng = _rng(seed)
    M = rng.normal(size=(n, n))
    A = M + M.T  # symmetric, generally indefinite and invertible
    x = rng.normal(size=n)
    lam, Q = np.linalg.eigh(A)
    out: dict[str, float] = {}
    out["spectral"] = max(_maxabs(Q @ np.diag(lam) @ Q.T - A),
                          _maxabs(sum(l * np.outer(q, q) for l, q in zip(lam, Q.T)) - A),
                          _maxabs(Q.T @ Q - np.eye(n)))
    out["spectral_inverse"] = _maxabs(Q @ np.diag(1 / lam) @ Q.T - np.linalg.inv(A))
    out["spectral_quadratic"] = abs(x @ A @ x - np.sum(lam * (Q.T @ x) ** 2))
    D = rng.normal(size=(m, n))  # full column rank with probability 1
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    out["svd"] = max(_maxabs(U @ np.diag(s) @ Vt - D),
                     _maxabs(np.sort(s ** 2) - np.sort(np.linalg.eigvalsh(D.T @ D))))
    Dk = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
    out["eckart_young"] = abs(np.sum((D - Dk) ** 2) - np.sum(s[k:] ** 2))
    # Eckart-Young optimality: no random rank-k matrix does better
    worst = min(np.sum((D - rng.normal(size=(m, k)) @ rng.normal(size=(k, n))) ** 2) for _ in range(200))
    out["eckart_young_slack"] = float(worst - np.sum(s[k:] ** 2))  # must be >= 0
    out["gram_psd_min_eig"] = float(np.min(np.linalg.eigvalsh(D.T @ D)))  # > 0 for full column rank
    b = rng.normal(size=m)
    xhat = np.linalg.solve(D.T @ D, D.T @ b)
    out["normal_equations"] = max(_maxabs(D.T @ (b - D @ xhat)),
                                  _maxabs(xhat - np.linalg.lstsq(D, b, rcond=None)[0]),
                                  _maxabs(xhat - np.linalg.pinv(D) @ b))
    P = D @ np.linalg.inv(D.T @ D) @ D.T
    out["projection"] = max(_maxabs(P @ P - P), _maxabs(P - P.T), _maxabs(P @ b - D @ xhat))
    out["condition_squared"] = abs(np.linalg.cond(D.T @ D) - np.linalg.cond(D) ** 2) / np.linalg.cond(D) ** 2
    out["condition_def"] = abs(np.linalg.cond(D) - s[0] / s[-1])
    lam_r = 0.3
    out["ridge_min_eig_minus_lambda"] = float(np.min(np.linalg.eigvalsh(D.T @ D + lam_r * np.eye(n))) - lam_r)
    R = np.array([[1.0, 2, 3], [2, 4, 6], [1, 0, 1], [0, 1, 1]])  # rank 2, three columns
    out["rank_nullity"] = abs(np.linalg.matrix_rank(R) + (R.shape[1] - np.linalg.matrix_rank(R)) - R.shape[1])
    null = np.linalg.svd(R)[2][-1]
    out["rank_nullity_null_vector"] = _maxabs(R @ null)
    return out


# ---------------------------------------------------------------- section 3: matrix derivatives
def vector_gradient_errors(seed: int = 2, n: int = 4, m: int = 3) -> dict[str, float]:
    """Max |analytic - finite difference| for every gradient of a scalar function of a vector (column layout)."""
    rng = _rng(seed)
    a, x = rng.normal(size=n), rng.normal(size=n)
    A, Am, b = rng.normal(size=(n, n)), rng.normal(size=(m, n)), rng.normal(size=m)
    Sigma, mu = _spd(rng, n), rng.normal(size=n)
    Si = np.linalg.inv(Sigma)
    out: dict[str, float] = {}
    out["linear"] = _maxabs(num_grad(lambda v: a @ v, x) - a)
    out["quadratic"] = _maxabs(num_grad(lambda v: v @ A @ v, x) - (A + A.T) @ x)
    As = A + A.T
    out["quadratic_symmetric"] = _maxabs(num_grad(lambda v: v @ As @ v, x) - 2 * As @ x)
    H = num_jac(lambda v: (A + A.T) @ v, x)  # Hessian = Jacobian of the gradient
    out["quadratic_hessian"] = _maxabs(H - (A + A.T))
    out["squared_norm"] = _maxabs(num_grad(lambda v: v @ v, x) - 2 * x)
    out["least_squares"] = _maxabs(num_grad(lambda v: np.sum((Am @ v - b) ** 2), x) - 2 * Am.T @ (Am @ x - b))
    out["mahalanobis"] = _maxabs(num_grad(lambda v: (v - mu) @ Si @ (v - mu), x) - 2 * Si @ (x - mu))
    out["logsumexp"] = _maxabs(num_grad(logsumexp, x) - softmax(x))
    p = softmax(x)
    out["logsumexp_hessian"] = _maxabs(num_jac(softmax, x) - (np.diag(p) - np.outer(p, p)))
    out["logsumexp_hessian_min_eig"] = float(np.min(np.linalg.eigvalsh(np.diag(p) - np.outer(p, p))))
    z0 = 0.37
    out["sigmoid"] = abs((sigmoid(z0 + 1e-6) - sigmoid(z0 - 1e-6)) / 2e-6 - sigmoid(z0) * (1 - sigmoid(z0)))
    w = rng.normal(size=n)
    for yv in (0.0, 1.0):
        f = lambda v, yv=yv: math.log1p(math.exp(v @ x)) - yv * (v @ x)
        out[f"logistic_y{int(yv)}"] = _maxabs(num_grad(f, w) - (sigmoid(w @ x) - yv) * x)
    y = 1
    f = lambda z: -math.log(softmax(z)[y])
    e = np.zeros(n)
    e[y] = 1
    out["softmax_cross_entropy"] = _maxabs(num_grad(f, x) - (softmax(x) - e))
    q = softmax(rng.normal(size=n))  # soft target summing to 1
    f = lambda z: -float(q @ np.log(softmax(z)))
    out["softmax_cross_entropy_soft"] = _maxabs(num_grad(f, x) - (softmax(x) - q))
    out["ce_gradient_sum"] = abs(float(np.sum(softmax(x) - e)))
    return out


def jacobian_errors(seed: int = 3, n: int = 4, m: int = 3) -> dict[str, float]:
    """Jacobians in numerator layout (m x d) and both forms of the chain rule."""
    rng = _rng(seed)
    A, x = rng.normal(size=(m, n)), rng.normal(size=n)
    out: dict[str, float] = {}
    out["linear_map"] = _maxabs(num_jac(lambda v: A @ v, x) - A)
    out["linear_map_shape"] = float(num_jac(lambda v: A @ v, x).shape != (m, n))
    out["elementwise"] = _maxabs(num_jac(np.tanh, x) - np.diag(1 - np.tanh(x) ** 2))
    p = softmax(x)
    J = num_jac(softmax, x)
    out["softmax"] = _maxabs(J - (np.diag(p) - np.outer(p, p)))
    out["softmax_row_sums"] = _maxabs((np.diag(p) - np.outer(p, p)).sum(axis=0))
    # chain rule: g(h(x)) with h: R^n -> R^m, g: R^m -> R^m
    B = rng.normal(size=(m, m))
    h = lambda v: np.tanh(A @ v)
    g = lambda u: B @ u + u ** 2
    Jh = np.diag(1 - np.tanh(A @ x) ** 2) @ A
    Jg = B + np.diag(2 * h(x))
    out["chain_jacobian"] = _maxabs(num_jac(lambda v: g(h(v)), x) - Jg @ Jh)
    c = rng.normal(size=m)
    f = lambda u: float(np.sum(np.sin(u)) + c @ u)
    grad_f = np.cos(h(x)) + c
    out["chain_gradient"] = _maxabs(num_grad(lambda v: f(h(v)), x) - Jh.T @ grad_f)
    return out


def matrix_gradient_errors(seed: int = 4, n: int = 3, m: int = 4, batch: int = 5) -> dict[str, float]:
    """Derivatives of scalar functions of a matrix W, laid out with the shape of W."""
    rng = _rng(seed)
    W = rng.normal(size=(m, n))
    A = rng.normal(size=(n, m))
    a, b = rng.normal(size=m), rng.normal(size=n)
    Asq = rng.normal(size=(m, m))
    X, Y = rng.normal(size=(batch, m)), rng.normal(size=(batch, n))
    out: dict[str, float] = {}
    out["trace_AW"] = _maxabs(num_grad(lambda V: np.trace(A @ V), W) - A.T)
    out["bilinear"] = _maxabs(num_grad(lambda V: a @ V @ b, W) - np.outer(a, b))
    out["frobenius"] = _maxabs(num_grad(lambda V: np.sum(V ** 2), W) - 2 * W)
    out["least_squares"] = _maxabs(num_grad(lambda V: np.sum((X @ V - Y) ** 2), W) - 2 * X.T @ (X @ W - Y))
    out["trace_quadratic"] = _maxabs(num_grad(lambda V: np.trace(V.T @ Asq @ V), W) - (Asq + Asq.T) @ W)
    Wsq = rng.normal(size=(n, n)) + 3 * np.eye(n)
    sign, _ = np.linalg.slogdet(Wsq)
    if sign < 0:
        Wsq[0] *= -1
    out["logdet_positive"] = float(np.linalg.det(Wsq) > 0)
    out["logdet"] = _maxabs(num_grad(lambda V: math.log(np.linalg.det(V)), Wsq) - np.linalg.inv(Wsq).T)
    Sigma = _spd(rng, n)
    out["logdet_spd"] = _maxabs(num_grad(lambda V: math.log(np.linalg.det(V)), Sigma) - np.linalg.inv(Sigma))
    out["det"] = _maxabs(num_grad(np.linalg.det, Wsq) - np.linalg.det(Wsq) * np.linalg.inv(Wsq).T)
    # linear layer Z = H W^T + 1 b^T (rows are samples, W is out x in), loss L = sum(C * Z) + 0.5 * ||Z||^2
    Win, Hin, bias = rng.normal(size=(n, m)), rng.normal(size=(batch, m)), rng.normal(size=n)
    Cw = rng.normal(size=(batch, n))
    loss = lambda Hh, Ww, bb: float(np.sum(Cw * (Hh @ Ww.T + bb)) + 0.5 * np.sum((Hh @ Ww.T + bb) ** 2))
    G = Cw + (Hin @ Win.T + bias)  # dL/dZ
    out["layer_W"] = _maxabs(num_grad(lambda V: loss(Hin, V, bias), Win) - G.T @ Hin)
    out["layer_H"] = _maxabs(num_grad(lambda V: loss(V, Win, bias), Hin) - G @ Win)
    out["layer_b"] = _maxabs(num_grad(lambda V: loss(Hin, Win, V), bias) - G.T @ np.ones(batch))
    return out


# ---------------------------------------------------------------- section 4: inequalities
def inequality_slacks(seed: int = 5, trials: int = 2000) -> dict[str, float]:
    """Smallest (right side - left side) over random cases; every value must be >= 0 (up to rounding)."""
    rng = _rng(seed)
    out: dict[str, float] = {k: math.inf for k in (
        "cauchy_schwarz", "covariance_cs", "triangle", "reverse_triangle", "jensen_convex", "jensen_log",
        "gibbs", "cross_entropy", "markov", "chebyshev", "union", "rayleigh_low", "rayleigh_high",
        "lse_low", "lse_high", "convex_two_point", "condition_bound")}
    for _ in range(trials):
        d = int(rng.integers(2, 8))
        u, v = rng.normal(size=d) * rng.exponential(), rng.normal(size=d)
        out["cauchy_schwarz"] = min(out["cauchy_schwarz"], np.linalg.norm(u) * np.linalg.norm(v) - abs(u @ v))
        out["triangle"] = min(out["triangle"], np.linalg.norm(u) + np.linalg.norm(v) - np.linalg.norm(u + v))
        out["reverse_triangle"] = min(out["reverse_triangle"],
                                      np.linalg.norm(u - v) - abs(np.linalg.norm(u) - np.linalg.norm(v)))
        # sample (empirical) distributions: the inequalities hold exactly for them
        s = rng.lognormal(size=30)
        t = s + rng.normal(size=30)
        cov = np.mean((s - s.mean()) * (t - t.mean()))
        out["covariance_cs"] = min(out["covariance_cs"], math.sqrt(s.var() * t.var()) - abs(cov))
        out["jensen_convex"] = min(out["jensen_convex"], np.mean(np.exp(t)) - math.exp(t.mean()))
        out["jensen_log"] = min(out["jensen_log"], math.log(s.mean()) - np.mean(np.log(s)))
        a = float(rng.uniform(0.1, 3.0))
        out["markov"] = min(out["markov"], s.mean() / a - np.mean(s >= a))
        eps = float(rng.uniform(0.1, 3.0))
        out["chebyshev"] = min(out["chebyshev"], t.var() / eps ** 2 - np.mean(np.abs(t - t.mean()) >= eps))
        p, q = rng.dirichlet(np.ones(d)), rng.dirichlet(np.ones(d))
        kl = float(np.sum(p * np.log(p / q)))
        out["gibbs"] = min(out["gibbs"], kl)
        out["cross_entropy"] = min(out["cross_entropy"], -np.sum(p * np.log(q)) + np.sum(p * np.log(p)))
        # union bound on a finite uniform space of 50 points with 3 random events
        events = rng.random(size=(3, 50)) < rng.uniform(0.05, 0.6, size=(3, 1))
        out["union"] = min(out["union"], events.mean(axis=1).sum() - events.any(axis=0).mean())
        M = rng.normal(size=(d, d))
        S = M + M.T
        lam = np.linalg.eigvalsh(S)
        quad = v @ S @ v
        out["rayleigh_low"] = min(out["rayleigh_low"], quad - lam[0] * (v @ v))
        out["rayleigh_high"] = min(out["rayleigh_high"], lam[-1] * (v @ v) - quad)
        z = rng.normal(size=d) * 5
        lse = logsumexp(z)
        out["lse_low"] = min(out["lse_low"], lse - z.max())
        out["lse_high"] = min(out["lse_high"], z.max() + math.log(d) - lse)
        tt = float(rng.uniform())
        f = lambda w: float(np.sum(np.exp(w)) + w @ w)  # convex
        out["convex_two_point"] = min(out["convex_two_point"], tt * f(u) + (1 - tt) * f(v) - f(tt * u + (1 - tt) * v))
        # perturbation bound ||dx||/||x|| <= kappa ||db||/||b|| for square invertible M
        bb = rng.normal(size=d)
        db = rng.normal(size=d) * 1e-3
        x0 = np.linalg.solve(M, bb)
        dx = np.linalg.solve(M, bb + db) - x0
        lhs = np.linalg.norm(dx) / np.linalg.norm(x0)
        rhs = np.linalg.cond(M) * np.linalg.norm(db) / np.linalg.norm(bb)
        out["condition_bound"] = min(out["condition_bound"], (rhs - lhs) / rhs)
    return {k: float(v) for k, v in out.items()}


def binomial_two_sided_tail(n: int, p: float, eps: float) -> float:
    """Exact P(|S/n - p| >= eps) for S ~ Binomial(n, p)."""
    total = 0.0
    for k in range(n + 1):
        if abs(k / n - p) >= eps - 1e-12:
            total += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                              + (k * math.log(p) if k else 0.0) + ((n - k) * math.log1p(-p) if n - k else 0.0))
    return total


def hoeffding_bound(n: int, eps: float, a: float = 0.0, b: float = 1.0) -> float:
    return 2 * math.exp(-2 * n * eps ** 2 / (b - a) ** 2)


def chebyshev_bound(n: int, eps: float, var: float) -> float:
    return var / (n * eps ** 2)


def hoeffding_slack(ns=(10, 50, 100, 500, 1000), ps=(0.05, 0.3, 0.5, 0.8), epss=(0.05, 0.1, 0.2)) -> float:
    return min(hoeffding_bound(n, e) - binomial_two_sided_tail(n, p, e) for n in ns for p in ps for e in epss)


def tail_comparison(p: float = 0.5, eps: float = 0.1, ns=(100, 1000)) -> list[dict]:
    """Exact tail of a Bernoulli mean against the Chebyshev and Hoeffding bounds (printed in Section 4)."""
    return [{"n": n, "exact": binomial_two_sided_tail(n, p, eps), "chebyshev": chebyshev_bound(n, eps, p * (1 - p)),
             "hoeffding": hoeffding_bound(n, eps)} for n in ns]


def hoeffding_sample_size(eps: float, delta: float) -> int:
    """Smallest n with 2 exp(-2 n eps^2) <= delta, for variables in [0, 1]."""
    return math.ceil(math.log(2 / delta) / (2 * eps ** 2))
