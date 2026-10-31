"""Python for scientific computing and reproducible experiments (chapter: Python for Scientific
Computing and Reproducible Experiments).

The pure-Python functions come first; functions that need NumPy import it inside, so the module can be
imported without NumPy.
"""
import csv
import hashlib
import io
import math
import time


# ---------------------------------------------------------------- reproducibility
def fingerprint(rows: list[dict]) -> str:
    """SHA-256 of a table written as CSV: any change to any value changes the fingerprint."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()


def run_cells(order: list[int]) -> dict:
    """Run three notebook 'cells' in the given order and return the resulting variables."""
    cells = {1: "x = 1", 2: "y = x + 1", 3: "x = 10"}
    env: dict = {}
    for i in order:
        exec(cells[i], {}, env)
    return env


# ---------------------------------------------------------------- floating point
def naive_variance(xs: list[float]) -> float:
    """E[x^2] - E[x]^2 in one pass: subtracts two large, nearly equal numbers."""
    n = len(xs)
    return sum(x * x for x in xs) / n - (sum(xs) / n) ** 2


def two_pass_variance(xs: list[float]) -> float:
    """Subtract the mean first, then average the squared deviations."""
    n = len(xs)
    m = sum(xs) / n
    return sum((x - m) ** 2 for x in xs) / n


def logsumexp(xs: list[float]) -> float:
    """log(sum(exp(x))) computed as m + log(sum(exp(x - m))) with m = max(x): no overflow."""
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(xs: list[float]) -> list[float]:
    """Stable softmax: subtracting the maximum does not change the result but keeps exp() <= 1."""
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def softmax_naive(xs: list[float]) -> list[float]:
    e = [math.exp(x) if x < 709 else math.inf for x in xs]      # math.exp raises past ~709.78
    s = sum(e)
    return [v / s if s != math.inf else math.nan for v in e]


# ---------------------------------------------------------------- vectorization
def sum_of_squares_loop(xs) -> float:
    total = 0.0
    for x in xs:
        total += x * x
    return total


def time_sum_of_squares(n: int = 1_000_000, repeat: int = 5) -> tuple[float, float]:
    """Best-of-`repeat` wall time (seconds) of a Python loop and of NumPy for the same sum."""
    import numpy as np

    x = np.arange(n, dtype=np.float64) / n
    xs = x.tolist()
    loop = min(_timed(lambda: sum_of_squares_loop(xs)) for _ in range(repeat))
    vec = min(_timed(lambda: float(np.dot(x, x))) for _ in range(repeat))
    return loop, vec


def _timed(f) -> float:
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


# ---------------------------------------------------------------- visualization
ANSCOMBE_X = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ANSCOMBE = {
    "I": (ANSCOMBE_X, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (ANSCOMBE_X, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (ANSCOMBE_X, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}


def summary(xs: list[float], ys: list[float]) -> dict:
    """Mean, sample variance, correlation and least-squares line of a scatter plot."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return {"mean_x": mx, "var_x": sxx / (n - 1), "mean_y": my, "var_y": syy / (n - 1),
            "corr": sxy / math.sqrt(sxx * syy), "slope": slope, "intercept": my - slope * mx}


# ---------------------------------------------------------------- determinism
def add_left_to_right(xs: list[float]) -> float:
    """Plain left-to-right addition: the result depends on the order of the terms."""
    total = 0.0
    for x in xs:
        total += x
    return total
