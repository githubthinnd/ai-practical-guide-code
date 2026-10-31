"""Linear models from scratch (chapter: Linear models for regression and classification).

Pure standard library on purpose: every formula of the chapter is visible as plain Python.
Matrices are lists of rows; vectors are lists. The design matrix never includes the bias
column; functions that fit an intercept add it themselves.
"""
import math

from aiguide.numerics import softmax


# ---------------------------------------------------------------- linear algebra helpers
def add_bias(X: list[list[float]]) -> list[list[float]]:
    """Prepend a column of ones so that w[0] is the intercept."""
    return [[1.0, *row] for row in X]


def matvec(A: list[list[float]], v: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def gram(A: list[list[float]]) -> list[list[float]]:
    """Return A^T A."""
    cols = list(zip(*A))
    return [[sum(a * b for a, b in zip(ci, cj)) for cj in cols] for ci in cols]


def at_vec(A: list[list[float]], v: list[float]) -> list[float]:
    """Return A^T v."""
    return [sum(a * b for a, b in zip(col, v)) for col in zip(*A)]


def solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [list(row) + [bi] for row, bi in zip(A, b)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[p][k]) < 1e-12:
            raise ValueError("matrix is singular or nearly singular")
        M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            M[i] = [a - f * c for a, c in zip(M[i], M[k])]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


# ---------------------------------------------------------------- linear regression
def ols(X: list[list[float]], y: list[float]) -> list[float]:
    """Least squares via the normal equations (X^T X) w = X^T y, intercept included."""
    Xb = add_bias(X)
    return solve(gram(Xb), at_vec(Xb, y))


def mse(X: list[list[float]], y: list[float], w: list[float]) -> float:
    r = [p - t for p, t in zip(matvec(add_bias(X), w), y)]
    return sum(e * e for e in r) / len(y)


def gd_mse(X, y, lr: float, steps: int) -> tuple[list[float], list[float]]:
    """Batch gradient descent on L(w) = (1/n)||X w - y||^2 starting from w = 0.

    Returns the final weights and the loss before every step (history[0] is L(0)).
    """
    Xb, n = add_bias(X), len(y)
    w = [0.0] * len(Xb[0])
    history = []
    for _ in range(steps):
        r = [p - t for p, t in zip(matvec(Xb, w), y)]
        history.append(sum(e * e for e in r) / n)
        grad = [2.0 / n * g for g in at_vec(Xb, r)]
        w = [wi - lr * gi for wi, gi in zip(w, grad)]
    return w, history


def ridge(X, y, lam: float) -> list[float]:
    """Minimize sum_i (y_i - b - w.x_i)^2 + lam ||w||^2; the intercept b is NOT penalized.

    Center X and y, solve (Xc^T Xc + lam I) w = Xc^T yc, then b = mean(y) - w.mean(X).
    """
    n, d = len(X), len(X[0])
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[r[j] - xm[j] for j in range(d)] for r in X]
    yc = [t - ym for t in y]
    A = gram(Xc)
    for j in range(d):
        A[j][j] += lam
    w = solve(A, at_vec(Xc, yc))
    return [ym - sum(wj * mj for wj, mj in zip(w, xm)), *w]


def soft_threshold(z: float, t: float) -> float:
    return math.copysign(max(abs(z) - t, 0.0), z)


def lasso_1d(x: list[float], y: list[float], lam: float) -> list[float]:
    """Exact lasso for one feature: minimize (1/2) sum (y - b - w x)^2 + lam |w|."""
    n = len(x)
    xm, ym = sum(x) / n, sum(y) / n
    sxy = sum((a - xm) * (b - ym) for a, b in zip(x, y))
    sxx = sum((a - xm) ** 2 for a in x)
    w = soft_threshold(sxy, lam) / sxx
    return [ym - w * xm, w]


# ---------------------------------------------------------------- logistic regression
def sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logistic_loss(X, y, w) -> float:
    """Average negative log-likelihood (log loss) of a logistic model."""
    total = 0.0
    for z, t in zip(matvec(add_bias(X), w), y):
        # log(1 + e^z) - t z, written to avoid overflow for large |z|
        total += max(z, 0.0) + math.log1p(math.exp(-abs(z))) - t * z
    return total / len(y)


def logistic_grad(X, y, w) -> list[float]:
    """Gradient of the average log loss: (1/n) X^T (p - y)."""
    Xb = add_bias(X)
    r = [sigmoid(z) - t for z, t in zip(matvec(Xb, w), y)]
    return [g / len(y) for g in at_vec(Xb, r)]


def logistic_newton(X, y, steps: int = 25) -> list[float]:
    """Maximum likelihood by Newton's method: w <- w - H^{-1} g, H = (1/n) X^T S X."""
    Xb, n = add_bias(X), len(y)
    w = [0.0] * len(Xb[0])
    for _ in range(steps):
        p = [sigmoid(z) for z in matvec(Xb, w)]
        g = logistic_grad(X, y, w)
        H = [[sum(r[i] * r[j] * pi * (1 - pi) for r, pi in zip(Xb, p)) / n
              for j in range(len(w))] for i in range(len(w))]
        step = solve(H, g)
        w = [wi - si for wi, si in zip(w, step)]
    return w


# ---------------------------------------------------------------- softmax and GLM
def cross_entropy(z: list[float], label: int) -> float:
    """-log softmax(z)[label]."""
    return -math.log(softmax(z)[label])


def softmax_grad(z: list[float], label: int) -> list[float]:
    """Gradient of the cross-entropy w.r.t. the logits: softmax(z) - onehot(label)."""
    return [p - (1.0 if k == label else 0.0) for k, p in enumerate(softmax(z))]


def poisson_mean(b: float, w: float, x: float) -> float:
    """Poisson GLM with log link: E[y | x] = exp(b + w x)."""
    return math.exp(b + w * x)
