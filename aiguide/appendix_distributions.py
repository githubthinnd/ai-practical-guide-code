"""Appendix C (Tables of probability distributions): the book's parameterisations, mapped to SciPy.

The formulas printed in book/appendices/distributions/{vi,en}.tex are transcribed in FORMULAS below and checked against
scipy.stats in code/tests/test_appendix_distributions.py. The function to_scipy is printed in the appendix as a listing.
"""
import math

import numpy as np
from scipy import special, stats


def to_scipy(name: str, **q):
    """Frozen scipy.stats distribution for the parameters used in the book."""
    make = {
        "bernoulli": lambda: stats.bernoulli(q["p"]),
        "binomial": lambda: stats.binom(q["n"], q["p"]),
        "geometric": lambda: stats.geom(q["p"]),              # support 1, 2, ...: number of trials
        "negbinomial": lambda: stats.nbinom(q["r"], q["p"]),  # failures before the r-th success
        "poisson": lambda: stats.poisson(q["lam"]),
        "uniform": lambda: stats.uniform(loc=q["a"], scale=q["b"] - q["a"]),
        "normal": lambda: stats.norm(loc=q["mu"], scale=math.sqrt(q["var"])),  # scale = sigma
        "exponential": lambda: stats.expon(scale=1 / q["r"]),                  # scale = 1 / rate
        "gamma": lambda: stats.gamma(q["alpha"], scale=1 / q["beta"]),         # 2nd positional = loc!
        "beta": lambda: stats.beta(q["a"], q["b"]),
        "laplace": lambda: stats.laplace(loc=q["mu"], scale=q["b"]),
        "student_t": lambda: stats.t(q["nu"]),
        "chi2": lambda: stats.chi2(q["k"]),
        "lognormal": lambda: stats.lognorm(math.sqrt(q["var"]), scale=math.exp(q["mu"])),
    }
    return make[name]()


def nb_mean_dispersion(mu: float, k: float):
    """Negative binomial with mean mu and variance mu + mu^2 / k: r = k, p = k / (k + mu)."""
    return stats.nbinom(k, k / (k + mu))


# ---------------------------------------------------------------- formulas printed in the tables
lg, psi = special.gammaln, special.digamma


def _lbeta(a, b):
    return lg(a) + lg(b) - lg(a + b)


# Each entry: pmf/pdf (as printed), mean, variance, entropy (None where the table prints "---").
FORMULAS = {
    "bernoulli": dict(
        pmf=lambda x, p: p ** x * (1 - p) ** (1 - x),
        mean=lambda p: p, var=lambda p: p * (1 - p),
        entropy=lambda p: -p * math.log(p) - (1 - p) * math.log(1 - p)),
    "binomial": dict(
        pmf=lambda k, n, p: math.comb(n, k) * p ** k * (1 - p) ** (n - k),
        mean=lambda n, p: n * p, var=lambda n, p: n * p * (1 - p), entropy=None),
    "geometric": dict(
        pmf=lambda k, p: (1 - p) ** (k - 1) * p,
        mean=lambda p: 1 / p, var=lambda p: (1 - p) / p ** 2,
        entropy=lambda p: (-(1 - p) * math.log(1 - p) - p * math.log(p)) / p),
    "negbinomial": dict(
        pmf=lambda k, r, p: math.exp(lg(k + r) - lg(k + 1) - lg(r)) * p ** r * (1 - p) ** k,  # = C(k+r-1, k)
        mean=lambda r, p: r * (1 - p) / p, var=lambda r, p: r * (1 - p) / p ** 2, entropy=None),
    "poisson": dict(
        pmf=lambda k, lam: math.exp(-lam) * lam ** k / math.factorial(k),
        mean=lambda lam: lam, var=lambda lam: lam, entropy=None),
    "uniform": dict(
        pdf=lambda x, a, b: 1 / (b - a) if a <= x <= b else 0.0,
        mean=lambda a, b: (a + b) / 2, var=lambda a, b: (b - a) ** 2 / 12,
        entropy=lambda a, b: math.log(b - a)),
    "normal": dict(
        pdf=lambda x, mu, var: math.exp(-(x - mu) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var),
        mean=lambda mu, var: mu, var=lambda mu, var: var,
        entropy=lambda mu, var: 0.5 * math.log(2 * math.pi * math.e * var)),
    "exponential": dict(
        pdf=lambda x, r: r * math.exp(-r * x) if x >= 0 else 0.0,
        mean=lambda r: 1 / r, var=lambda r: 1 / r ** 2, entropy=lambda r: 1 - math.log(r)),
    "gamma": dict(
        pdf=lambda x, alpha, beta: math.exp(alpha * math.log(beta) - lg(alpha) + (alpha - 1) * math.log(x) - beta * x)
        if x > 0 else 0.0,
        mean=lambda alpha, beta: alpha / beta, var=lambda alpha, beta: alpha / beta ** 2,
        entropy=lambda alpha, beta: alpha - math.log(beta) + lg(alpha) + (1 - alpha) * psi(alpha)),
    "beta": dict(
        pdf=lambda x, a, b: math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - _lbeta(a, b))
        if 0 < x < 1 else 0.0,
        mean=lambda a, b: a / (a + b), var=lambda a, b: a * b / ((a + b) ** 2 * (a + b + 1)),
        entropy=lambda a, b: _lbeta(a, b) - (a - 1) * psi(a) - (b - 1) * psi(b) + (a + b - 2) * psi(a + b)),
    "laplace": dict(
        pdf=lambda x, mu, b: math.exp(-abs(x - mu) / b) / (2 * b),
        mean=lambda mu, b: mu, var=lambda mu, b: 2 * b ** 2, entropy=lambda mu, b: 1 + math.log(2 * b)),
    "student_t": dict(
        pdf=lambda x, nu: math.exp(lg((nu + 1) / 2) - lg(nu / 2)) / math.sqrt(nu * math.pi)
        * (1 + x * x / nu) ** (-(nu + 1) / 2),
        mean=lambda nu: 0.0 if nu > 1 else math.nan,
        var=lambda nu: nu / (nu - 2) if nu > 2 else (math.inf if nu > 1 else math.nan),
        entropy=lambda nu: (nu + 1) / 2 * (psi((nu + 1) / 2) - psi(nu / 2)) + math.log(math.sqrt(nu))
        + _lbeta(nu / 2, 0.5)),
    "chi2": dict(
        pdf=lambda x, k: math.exp((k / 2 - 1) * math.log(x) - x / 2 - (k / 2) * math.log(2) - lg(k / 2))
        if x > 0 else 0.0,
        mean=lambda k: k, var=lambda k: 2 * k,
        entropy=lambda k: k / 2 + math.log(2) + lg(k / 2) + (1 - k / 2) * psi(k / 2)),
    "lognormal": dict(
        pdf=lambda x, mu, var: math.exp(-(math.log(x) - mu) ** 2 / (2 * var)) / (x * math.sqrt(2 * math.pi * var))
        if x > 0 else 0.0,
        mean=lambda mu, var: math.exp(mu + var / 2),
        var=lambda mu, var: (math.exp(var) - 1) * math.exp(2 * mu + var),
        entropy=lambda mu, var: mu + 0.5 * math.log(2 * math.pi * math.e * var)),
}


# Multivariate entries (vector parameters).
def categorical_entropy(pi):
    return -sum(p * math.log(p) for p in pi if p > 0)


def multinomial_pmf(x, n, pi):
    if sum(x) != n:
        return 0.0
    return math.exp(lg(n + 1) - sum(lg(xi + 1) for xi in x) + sum(xi * math.log(p) for xi, p in zip(x, pi)))


def multinomial_moments(n, pi):
    pi = np.asarray(pi, float)
    cov = -n * np.outer(pi, pi)
    np.fill_diagonal(cov, n * pi * (1 - pi))
    return n * pi, cov


def mvn_logpdf(x, mu, cov):
    x, mu, cov = (np.asarray(v, float) for v in (x, mu, cov))
    d = x - mu
    return -0.5 * (np.linalg.slogdet(2 * np.pi * cov)[1] + d @ np.linalg.solve(cov, d))


def mvn_entropy(cov):
    return 0.5 * np.linalg.slogdet(2 * np.pi * np.e * np.asarray(cov, float))[1]


def dirichlet_logpdf(x, alpha):
    a0 = sum(alpha)
    return lg(a0) - sum(lg(a) for a in alpha) + sum((a - 1) * math.log(xi) for a, xi in zip(alpha, x))


def dirichlet_moments(alpha):
    a = np.asarray(alpha, float)
    a0 = a.sum()
    return a / a0, a * (a0 - a) / (a0 ** 2 * (a0 + 1))


def dirichlet_entropy(alpha):
    a = np.asarray(alpha, float)
    a0, k = a.sum(), len(a)
    log_b = lg(a).sum() - lg(a0)
    return log_b + (a0 - k) * psi(a0) - ((a - 1) * psi(a)).sum()


# ---------------------------------------------------------------- conjugate updates (table of conjugate pairs)
def beta_bernoulli(a, b, x):
    k = sum(x)
    return a + k, b + len(x) - k


def beta_geometric(a, b, x):          # x_i = number of trials until the first success (x_i >= 1)
    return a + len(x), b + sum(x) - len(x)


def beta_negbinomial(a, b, x, r):     # x_i = failures before the r-th success, r known
    return a + len(x) * r, b + sum(x)


def gamma_poisson(alpha, beta, x):
    return alpha + sum(x), beta + len(x)


def gamma_exponential(alpha, beta, x):
    return alpha + len(x), beta + sum(x)


def dirichlet_multinomial(alpha, counts):
    return [a + c for a, c in zip(alpha, counts)]


def normal_known_variance(mu0, tau2, sigma2, x):
    """Posterior N(mu_n, tau_n^2) of the mean when the noise variance sigma2 is known."""
    prec = 1 / tau2 + len(x) / sigma2
    return (mu0 / tau2 + sum(x) / sigma2) / prec, 1 / prec


def gamma_normal_precision(alpha, beta, x, mu):
    """Posterior Gamma of the precision 1 / sigma^2 when the mean mu is known."""
    return alpha + len(x) / 2, beta + 0.5 * sum((xi - mu) ** 2 for xi in x)


# ---------------------------------------------------------------- worked examples
def nb_vs_poisson(mu=10, k=5, threshold=20) -> dict:
    """Overdispersed daily sales: NB(mean mu, dispersion k) against Poisson(mu)."""
    nb, po = nb_mean_dispersion(mu, k), stats.poisson(mu)
    return {"var": mu + mu ** 2 / k, "r": k, "p": k / (k + mu), "nb_var": float(nb.var()),
            "nb_p0": float(nb.pmf(0)), "po_p0": float(po.pmf(0)),
            "nb_tail": float(nb.sf(threshold - 1)), "po_tail": float(po.sf(threshold - 1))}


def gamma_poisson_example(alpha=2, beta=1, lam=3, n=7, seed=0) -> dict:
    """Seeded Gamma-Poisson update, the 95% credible interval, and the SciPy positional trap."""
    x = np.random.default_rng(seed).poisson(lam, size=n).tolist()
    a, b = gamma_poisson(alpha, beta, x)
    post = stats.gamma(a, scale=1 / b)
    lo, hi = post.interval(0.95)
    return {"x": x, "sum": sum(x), "a": a, "b": b, "mean": a / b, "lo": float(lo), "hi": float(hi),
            "wrong_loc_mean": float(stats.gamma(a, b).mean()),        # b read as loc
            "wrong_scale_mean": float(stats.gamma(a, scale=b).mean())}  # b read as scale
