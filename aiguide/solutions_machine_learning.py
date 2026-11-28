"""Small helpers for the worked answers of Appendix E, part Machine Learning.

Everything else in those answers is computed by the chapters' own modules (learning_theory, linear_models,
evaluation, features, kernels, trees, probmodels, unsupervised, timeseries); only formulas that no chapter
module implements live here. Pure standard library.
"""
import math


def finite_class_epsilon(h_size: int, delta: float, n: int) -> float:
    """Deviation guaranteed by the finite-class bound with n examples: sqrt(ln(2|H|/delta) / (2n))."""
    return math.sqrt(math.log(2 * h_size / delta) / (2 * n))


def residuals(x: list[float], y: list[float], w: list[float]) -> list[float]:
    """y - (w[0] + w[1] x) for a simple linear fit."""
    return [t - (w[0] + w[1] * xi) for xi, t in zip(x, y)]


def normal_pdf(x: float, mean: float, var: float) -> float:
    return math.exp(-(x - mean) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def gmm_free_params(k: int, d: int) -> int:
    """Free parameters of a K-component Gaussian mixture with full covariances in d dimensions."""
    return k * d + k * d * (d + 1) // 2 + (k - 1)


def silhouette_point(point: float, own: list[float], other: list[float]) -> tuple[float, float, float]:
    """(a, b, s) of a 1-D point given its own cluster (which contains it) and the single other cluster."""
    a = sum(abs(point - q) for q in own if q != point) / (len(own) - 1)
    b = sum(abs(point - q) for q in other) / len(other)
    return a, b, (b - a) / max(a, b)


def ar1_forecast_variance(phi: float, sigma: float, h: float) -> float:
    """sigma^2 (1 - phi^(2h)) / (1 - phi^2); h = inf gives the limit; phi = 1 gives the random walk h sigma^2."""
    if phi == 1:
        return h * sigma ** 2
    if math.isinf(h):
        return sigma ** 2 / (1 - phi ** 2)
    return sigma ** 2 * (1 - phi ** (2 * h)) / (1 - phi ** 2)


# ---------------------------------------------------------------- helpers for the [N] answers
def logistic_gd(xs: list[float], ys: list[int], lr: float, steps: int, lam: float = 0.0,
                record: tuple[int, ...] = ()) -> dict[int, tuple[float, float, float, float]]:
    """Gradient descent on the average log loss + (lam/2) w^2 (intercept not penalized), from theta = 0.
    Returns {t: (b, w, log loss, penalized loss)} for every t in record."""
    from aiguide import linear_models as LM
    X = [[float(v)] for v in xs]
    th, out = [0.0, 0.0], {}
    for t in range(1, steps + 1):
        g = LM.logistic_grad(X, ys, th)
        g[1] += lam * th[1]
        th = [th[0] - lr * g[0], th[1] - lr * g[1]]
        if t in record:
            loss = LM.logistic_loss(X, ys, th)
            out[t] = (th[0], th[1], loss, loss + 0.5 * lam * th[1] ** 2)
    return out


def lasso_objective(x: list[float], y: list[float], b: float, w: float, lam: float) -> float:
    """(1/2) sum (y - b - w x)^2 + lam |w|."""
    return 0.5 * sum((t - b - w * v) ** 2 for v, t in zip(x, y)) + lam * abs(w)


def trapezoid_area(points: list[tuple[float, float]]) -> float:
    """Area under the polyline through (x, y) points sorted by x (straight segments)."""
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(points, points[1:]))


def beta_posterior_mean(a: float, b: float, k: int, n: int) -> float:
    """Mean of Beta(a + k, b + n - k)."""
    return (a + k) / (a + b + n)


def hyperplane_distance(w: list[float], b: float, x0: list[float]) -> float:
    return abs(sum(wi * xi for wi, xi in zip(w, x0)) + b) / math.sqrt(sum(wi * wi for wi in w))


def exp_loss_weights(F: list[float], y: list[int]) -> list[float]:
    """Normalized weights exp(-y_i F_i) / sum_j exp(-y_j F_j)."""
    e = [math.exp(-yi * fi) for fi, yi in zip(F, y)]
    s = sum(e)
    return [v / s for v in e]


def sse_1d(points: list[float]) -> float:
    m = sum(points) / len(points)
    return sum((p - m) ** 2 for p in points)


def ward_cost(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return len(a) * len(b) / (len(a) + len(b)) * (ma - mb) ** 2


def ses_weights(alpha: float, t: int) -> tuple[list[float], float]:
    """Weights alpha (1 - alpha)^j of y_{t-j}, j = 0..t-1, and the weight (1 - alpha)^t of l_0."""
    return [alpha * (1 - alpha) ** j for j in range(t)], (1 - alpha) ** t


def expected_pinball_exp1(a: float, q: float) -> float:
    """E[L_q(Y, a)] for Y ~ Exp(1), a >= 0: q e^{-a} + (1 - q)(a - 1 + e^{-a})."""
    return q * math.exp(-a) + (1 - q) * (a - 1 + math.exp(-a))
