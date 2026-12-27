"""Expected Brier score without simulation, for a system with a known hidden rate.

After n answers, the number of right ones s is Binomial(n, rate). So we can add up all
possible s instead of drawing random data. This shows exactly where shrinkage helps.
"""
from math import comb

from .metrics import BUDGETS, area_under_learning_curve


def shrunk_mean(right, total, strength):
    """Prior mean 0.5 with `strength` imaginary answers. Strength 2 is the repo's predictor,
    strength 0 is the empirical mean."""
    if strength + total == 0:
        return 0.5
    return (strength / 2 + right) / (strength + total)


def expected_brier(rate, n, strength):
    """Unavoidable part rate * (1 - rate), plus the average squared error of the estimate."""
    error = sum(
        comb(n, s) * rate**s * (1 - rate) ** (n - s) * (shrunk_mean(s, n, strength) - rate) ** 2
        for s in range(n + 1)
    )
    return rate * (1 - rate) + error


def expected_alc(rate, strength):
    return area_under_learning_curve({n: expected_brier(rate, n, strength) for n in BUDGETS})
