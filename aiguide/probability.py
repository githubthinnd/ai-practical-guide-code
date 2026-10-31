"""Probability for machine learning (chapter: Probability for Machine Learning).

Pure standard library. Whenever a probability can be computed exactly (by enumerating outcomes or
summing a probability mass function), the chapter prints the exact value and uses simulation only
as a cross-check.
"""
import math
import random
from statistics import NormalDist

Z = NormalDist()


# ---------------------------------------------------------------- Bayes' theorem
def posterior(prior: float, sensitivity: float, specificity: float) -> float:
    """P(condition | positive test) by Bayes' theorem."""
    true_pos = prior * sensitivity
    false_pos = (1 - prior) * (1 - specificity)
    return true_pos / (true_pos + false_pos)


def natural_frequencies(population: int, prior: float, sensitivity: float,
                        specificity: float) -> dict[str, float]:
    """The same computation as counts out of a population (the 'natural frequency' format)."""
    sick = population * prior
    healthy = population - sick
    return {"sick": sick, "sick_pos": sick * sensitivity,
            "healthy": healthy, "healthy_pos": healthy * (1 - specificity)}


def chain_rule(conditionals: list[float]) -> float:
    """Joint probability of a sequence as the product of its conditional probabilities."""
    return math.prod(conditionals)


# ---------------------------------------------------------------- expectation and variance
def moments(values: list[float], probs: list[float]) -> tuple[float, float]:
    """Mean and variance of a discrete random variable."""
    mean = sum(v * p for v, p in zip(values, probs))
    second = sum(v * v * p for v, p in zip(values, probs))
    return mean, second - mean ** 2


def dot_product_variance(d: int, samples: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Sample variance of q.k for q, k with d independent N(0, 1) components, before and after
    dividing by sqrt(d) (the scaling of attention scores)."""
    rng = random.Random(seed)
    raw = []
    for _ in range(samples):
        raw.append(sum(rng.gauss(0, 1) * rng.gauss(0, 1) for _ in range(d)))
    m = sum(raw) / samples
    var = sum((s - m) ** 2 for s in raw) / (samples - 1)
    return var, var / d


# ---------------------------------------------------------------- distributions
def binomial_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def poisson_tail(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam)."""
    return 1 - sum(poisson_pmf(i, lam) for i in range(k))


def normal_conditional(mu: tuple[float, float], cov: tuple[tuple[float, float], ...],
                       x1: float) -> tuple[float, float]:
    """Mean and variance of X2 given X1 = x1 for a bivariate normal distribution."""
    s11, s12, s22 = cov[0][0], cov[0][1], cov[1][1]
    return mu[1] + s12 / s11 * (x1 - mu[0]), s22 - s12 ** 2 / s11


def bernoulli_natural(p: float) -> tuple[float, float, float]:
    """Exponential-family form of Bernoulli(p): natural parameter eta = logit(p), log-partition
    A(eta) = log(1 + e^eta), and A'(eta) = sigmoid(eta), which equals the mean p."""
    eta = math.log(p / (1 - p))
    return eta, math.log1p(math.exp(eta)), 1 / (1 + math.exp(-eta))


# ---------------------------------------------------------------- limit theorems
def exact_mean_tail(values: tuple[float, float, float], probs: tuple[float, float, float],
                    n: int, threshold: float) -> float:
    """Exact P(mean of n i.i.d. draws > threshold) for a variable with three values, by summing
    the multinomial distribution of the counts."""
    total = 0.0
    for a in range(n + 1):
        for b in range(n - a + 1):
            c = n - a - b
            s = a * values[0] + b * values[1] + c * values[2]
            if s > threshold * n:
                total += (math.comb(n, a) * math.comb(n - a, b)
                          * probs[0] ** a * probs[1] ** b * probs[2] ** c)
    return total


def clt_mean_tail(mean: float, var: float, n: int, threshold: float) -> float:
    """The central limit theorem approximation of the same probability."""
    return 1 - Z.cdf((threshold - mean) / math.sqrt(var / n))


# ---------------------------------------------------------------- MLE and MAP
def bernoulli_log_likelihood(p: float, heads: int, n: int) -> float:
    return heads * math.log(p) + (n - heads) * math.log(1 - p)


def gaussian_mle(xs: list[float]) -> tuple[float, float]:
    """Maximum likelihood mean and variance (the variance divides by n, not n - 1)."""
    n = len(xs)
    mu = sum(xs) / n
    return mu, sum((x - mu) ** 2 for x in xs) / n


def beta_posterior(a: float, b: float, heads: int, n: int) -> tuple[float, float, float]:
    """Beta(a, b) prior with `heads` successes in n Bernoulli trials. Returns the posterior
    parameters (a', b') and the MAP estimate (a' - 1) / (a' + b' - 2)."""
    a2, b2 = a + heads, b + n - heads
    return a2, b2, (a2 - 1) / (a2 + b2 - 2)


# ---------------------------------------------------------------- Monte Carlo
def sample_exponential(rate: float, rng: random.Random) -> float:
    """Inverse-CDF sampling: if U ~ Uniform(0, 1), then -log(1 - U) / rate ~ Exponential(rate)."""
    return -math.log(1 - rng.random()) / rate


def box_muller(rng: random.Random) -> tuple[float, float]:
    """Two independent N(0, 1) values from two independent Uniform(0, 1) values."""
    u1, u2 = 1 - rng.random(), rng.random()          # u1 in (0, 1] so that log(u1) is finite
    r = math.sqrt(-2 * math.log(u1))
    return r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2)


def monte_carlo(f, sampler, n: int, seed: int = 0) -> tuple[float, float]:
    """Estimate E[f(X)] by the mean of f over n samples; return (estimate, standard error)."""
    rng = random.Random(seed)
    vals = [f(sampler(rng)) for _ in range(n)]
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    return m, sd / math.sqrt(n)
