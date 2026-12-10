"""Metrics for the probability baseline; inputs are one probability and label per row."""
from math import isfinite


def _validated(probabilities, outcomes):
    probabilities = list(probabilities)
    outcomes = list(outcomes)
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("Provide equally sized, non-empty probability and outcome lists")
    pairs = []
    for probability, outcome in zip(probabilities, outcomes):
        probability = float(probability)
        if not isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("Each probability must be finite and between 0 and 1")
        if outcome not in (0, 1, False, True):
            raise ValueError("Each outcome must be binary")
        pairs.append((probability, int(outcome)))
    return pairs


def brier_score(probabilities, outcomes):
    """Mean squared error of predicted probabilities against binary outcomes."""
    pairs = _validated(probabilities, outcomes)
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def expected_calibration_error(probabilities, outcomes, bins=10):
    """Equal-width ECE with bins [left, right), except that the last includes 1."""
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    pairs = _validated(probabilities, outcomes)
    total = len(pairs)
    error = 0.0
    for index in range(bins):
        left, right = index / bins, (index + 1) / bins
        members = [(p, y) for p, y in pairs
                   if left <= p < right or (index == bins - 1 and p == 1.0)]
        if members:
            confidence = sum(p for p, _ in members) / len(members)
            accuracy = sum(y for _, y in members) / len(members)
            error += len(members) / total * abs(confidence - accuracy)
    return error


def probability_report(probabilities, outcomes, bins=10):
    """Return headline proper-score and calibration metrics without hiding sample size."""
    pairs = _validated(probabilities, outcomes)
    ps, ys = zip(*pairs)
    return {
        "n": len(pairs),
        "brier_score": brier_score(ps, ys),
        "expected_calibration_error": expected_calibration_error(ps, ys, bins=bins),
        "ece_bins": bins,
    }


# The competition scores Brier at nested label budgets and combines them into an area
# under the learning curve (ALC). Definition as described by the public ProbityX code
# and the organizers' description: trapezoid area of Brier against log2(n + 1),
# normalised by the axis width, which gives these fixed weights.
BUDGETS = (0, 1, 3, 7, 15, 31)
ALC_WEIGHTS = {0: 0.1, 1: 0.2, 3: 0.2, 7: 0.2, 15: 0.2, 31: 0.1}


def area_under_learning_curve(score_by_budget):
    """Weighted combination of one score per budget; lower Brier is better."""
    missing = [b for b in BUDGETS if b not in score_by_budget]
    if missing:
        raise ValueError(f"Missing budgets: {missing}")
    return sum(ALC_WEIGHTS[b] * float(score_by_budget[b]) for b in BUDGETS)
