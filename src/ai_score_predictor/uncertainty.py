"""How sure can we be? A 95% range for the hidden success rate, in pure Python.

The predictor returns one number, the mean of a Beta distribution. With its prior
strength M = 2 that distribution is Beta(1 + right, 1 + wrong). This module reads the
range from the same distribution.
"""
from math import comb

from .predictor import M


def beta_cdf(x, a, b):
    """P(rate <= x) for Beta(a, b) with whole numbers a and b.

    Known identity: this equals the chance of at least `a` successes in a + b - 1
    tries that each succeed with probability x.
    """
    n = a + b - 1
    return sum(comb(n, j) * x**j * (1 - x) ** (n - j) for j in range(a, n + 1))


def beta_quantile(q, a, b):
    """The x where beta_cdf reaches q, found by halving the search range."""
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        if beta_cdf(middle, a, b) < q:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def credible_interval(right, total, level=0.95):
    """Range that holds the hidden success rate with probability `level`, given the
    flat prior and independent answers. It is not a range for one single answer."""
    if not 0 <= right <= total:
        raise ValueError("right must be between 0 and total")
    a = int(M / 2) + right
    b = int(M / 2) + total - right
    tail = (1 - level) / 2
    return beta_quantile(tail, a, b), beta_quantile(1 - tail, a, b)
