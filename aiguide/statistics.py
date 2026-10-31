"""Statistical inference and information theory (chapter: Statistical inference and information theory).

Pure standard library (statistics.NormalDist for the normal distribution). Where possible the
examples compute an exact answer (for instance the exact coverage of an interval, summing over every
binomial outcome) and use simulation only as a cross-check.
"""
import math
import random
from statistics import NormalDist

Z = NormalDist()


# ---------------------------------------------------------------- estimation and intervals
def prop_se(p_hat: float, n: int) -> float:
    """Estimated standard error of a sample proportion."""
    return math.sqrt(p_hat * (1 - p_hat) / n)


def wald_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The textbook interval p_hat +- z * SE."""
    z = Z.inv_cdf(0.5 + level / 2)
    p = k / n
    h = z * prop_se(p, n)
    return p - h, p + h


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval: invert the score test instead of plugging p_hat into the SE."""
    z = Z.inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def exact_coverage(ci, n: int, p: float) -> float:
    """Probability that the interval built from k ~ Binomial(n, p) contains p (sum over every k)."""
    total = 0.0
    for k in range(n + 1):
        lo, hi = ci(k, n)
        if lo <= p <= hi:
            total += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    return total


def sampling_distribution(p: float, n: int, reps: int, seed: int = 0) -> tuple[float, float]:
    """Mean and standard deviation of p_hat over `reps` samples of size n (simulation check)."""
    rng = random.Random(seed)
    est = [sum(rng.random() < p for _ in range(n)) / n for _ in range(reps)]
    m = sum(est) / reps
    return m, math.sqrt(sum((e - m) ** 2 for e in est) / (reps - 1))


def median(xs: list[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def bootstrap_ci(data: list[float], stat, reps: int = 2000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap: resample the data with replacement, take quantiles of the statistic."""
    rng = random.Random(seed)
    vals = sorted(stat(rng.choices(data, k=len(data))) for _ in range(reps))
    a = (1 - level) / 2
    return vals[int(a * reps)], vals[int((1 - a) * reps) - 1]


def bootstrap_median_coverage(n: int = 40, mu: float = 5.0, sigma: float = 1.0, trials: int = 300,
                              reps: int = 500, seed: int = 0) -> float:
    """How often the bootstrap interval of the median of a log-normal sample contains exp(mu)."""
    rng = random.Random(seed)
    truth = math.exp(mu)
    hits = 0
    for t in range(trials):
        data = [rng.lognormvariate(mu, sigma) for _ in range(n)]
        lo, hi = bootstrap_ci(data, median, reps=reps, seed=seed + 1 + t)
        hits += lo <= truth <= hi
    return hits / trials


# ---------------------------------------------------------------- hypothesis tests
def z_test_prop(k: int, n: int, p0: float) -> tuple[float, float]:
    """One-sided test of H0: p = p0 against p > p0. Returns (z, p-value)."""
    z = (k / n - p0) / math.sqrt(p0 * (1 - p0) / n)
    return z, 1 - Z.cdf(z)


def prob_h0_given_significant(prior_real: float, alpha: float, power: float) -> float:
    """Among results with p < alpha, the fraction where the null hypothesis is actually true."""
    false_pos = (1 - prior_real) * alpha
    true_pos = prior_real * power
    return false_pos / (false_pos + true_pos)


def fwer(m: int, alpha: float) -> float:
    """Probability of at least one false positive in m independent tests of true null hypotheses."""
    return 1 - (1 - alpha) ** m


def benjamini_hochberg(pvals: list[float], q: float = 0.05) -> list[int]:
    """Indices (0-based, in input order) rejected by the Benjamini-Hochberg step-up procedure."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    k = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= rank / m * q:
            k = rank
    return sorted(order[:k])


# ---------------------------------------------------------------- A/B tests
def two_prop_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Two-sided z-test with pooled variance. Returns (difference p2 - p1, z, p-value)."""
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    return p2 - p1, z, 2 * (1 - Z.cdf(abs(z)))


def sample_size_per_arm(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm for a two-sided two-proportion test (normal approximation)."""
    za = Z.inv_cdf(1 - alpha / 2)
    zb = Z.inv_cdf(power)
    return math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)


def peeking_false_positive_rate(p: float = 0.05, batch: int = 1000, looks: int = 10,
                                experiments: int = 2000, seed: int = 0) -> tuple[float, float]:
    """A/A tests (no real difference). Returns the false positive rate when testing only once at
    the end, and when stopping at the first of `looks` interim tests with p < 0.05."""
    rng = random.Random(seed)
    once = early = 0
    for _ in range(experiments):
        k1 = k2 = n = 0
        stopped = False
        for _ in range(looks):
            k1 += rng.binomialvariate(batch, p)
            k2 += rng.binomialvariate(batch, p)
            n += batch
            if not stopped and two_prop_test(k1, n, k2, n)[2] < 0.05:
                stopped = True
        early += stopped
        once += two_prop_test(k1, n, k2, n)[2] < 0.05
    return once / experiments, early / experiments


# ---------------------------------------------------------------- information theory
def entropy(p: list[float], base: float = 2.0) -> float:
    return -sum(pi * math.log(pi, base) for pi in p if pi > 0)


def cross_entropy(p: list[float], q: list[float], base: float = math.e) -> float:
    """H(p, q) = -sum p log q: the average code length when data from p are coded with q."""
    return -sum(pi * math.log(qi, base) for pi, qi in zip(p, q) if pi > 0)


def kl(p: list[float], q: list[float], base: float = math.e) -> float:
    return sum(pi * math.log(pi / qi, base) for pi, qi in zip(p, q) if pi > 0)


def mutual_information(joint: list[list[float]], base: float = 2.0) -> float:
    """I(X; Y) from a joint probability table joint[x][y]."""
    px = [sum(row) for row in joint]
    py = [sum(col) for col in zip(*joint)]
    return sum(pxy * math.log(pxy / (px[i] * py[j]), base)
               for i, row in enumerate(joint) for j, pxy in enumerate(row) if pxy > 0)


def correlation(pairs: list[tuple[float, float, float]]) -> float:
    """Correlation of X and Y from (x, y, probability) triples."""
    ex = sum(x * w for x, _, w in pairs)
    ey = sum(y * w for _, y, w in pairs)
    cov = sum((x - ex) * (y - ey) * w for x, y, w in pairs)
    vx = sum((x - ex) ** 2 * w for x, _, w in pairs)
    vy = sum((y - ey) ** 2 * w for _, y, w in pairs)
    return cov / math.sqrt(vx * vy)


# ---------------------------------------------------------------- additions (kept at the end so
# the line ranges quoted in the book do not move)
COVERAGE_GRID = [i / 100 for i in range(1, 100)]


def coverage_curve(ci, n: int, ps: list[float] = COVERAGE_GRID) -> list[float]:
    """Exact coverage of an interval procedure at every true p in `ps` (the chapter's figure)."""
    return [exact_coverage(ci, n, p) for p in ps]


def clustered_bootstrap_coverage(customers: int = 20, per_customer: int = 10, trials: int = 200,
                                 reps: int = 400, seed: int = 0) -> tuple[float, float]:
    """Coverage of the 95% bootstrap interval for a mean when observations come in clusters.

    Each customer has a random level ~ N(0, 1) and each of their transactions adds noise ~ N(0, 1),
    so the true mean is 0 and transactions of the same customer are correlated. Returns the coverage
    when resampling transactions (wrong) and when resampling whole customers (right)."""
    rng = random.Random(seed)
    naive = cluster = 0
    for t in range(trials):
        groups = []
        for _ in range(customers):
            level = rng.gauss(0, 1)
            groups.append([level + rng.gauss(0, 1) for _ in range(per_customer)])
        flat = [x for g in groups for x in g]
        lo, hi = bootstrap_ci(flat, lambda xs: sum(xs) / len(xs), reps=reps, seed=seed + 1 + t)
        naive += lo <= 0 <= hi
        # Equal cluster sizes: the mean of resampled customers is the mean of their means.
        means = [sum(g) / per_customer for g in groups]
        lo, hi = bootstrap_ci(means, lambda xs: sum(xs) / len(xs), reps=reps, seed=seed + 1 + t)
        cluster += lo <= 0 <= hi
    return naive / trials, cluster / trials
