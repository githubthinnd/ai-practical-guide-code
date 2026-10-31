"""Numerical stability (chapter: Python for scientific computing).

Written with the standard library so it runs everywhere; the NumPy version is in chapter 2.
"""
import math


def logsumexp(xs: list[float]) -> float:
    """Compute log(sum(exp(x))) without overflow by subtracting the maximum first."""
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(xs: list[float]) -> list[float]:
    """Numerically stable softmax: exp(x - logsumexp(x))."""
    lse = logsumexp(xs)
    return [math.exp(x - lse) for x in xs]
