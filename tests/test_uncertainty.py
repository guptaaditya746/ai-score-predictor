"""The 95% range and the exact expected Brier, checked against known answers and simulation."""
from math import comb, sqrt

import numpy as np
import pytest

from ai_score_predictor.budget_evaluation import evaluate_budgets
from ai_score_predictor.expected import expected_alc, expected_brier, shrunk_mean
from ai_score_predictor.predictor import predict
from ai_score_predictor.uncertainty import credible_interval


def test_interval_matches_hand_calculation():
    assert credible_interval(0, 0) == pytest.approx((0.025, 0.975))  # flat prior
    # one right answer gives Beta(2, 1), where P(rate <= x) = x * x
    assert credible_interval(1, 1) == pytest.approx((sqrt(0.025), sqrt(0.975)))


def test_interval_shrinks_with_data_and_contains_the_prediction():
    question = [{"name": "m"}, {"benchmark_id": "b"}]
    widths = []
    for right, total in ((3, 4), (12, 16), (48, 64)):
        low, high = credible_interval(right, total)
        answers = [1] * right + [0] * (total - right)
        assert low < predict(question, [(question, a) for a in answers]) < high
        widths.append(high - low)
    assert widths == sorted(widths, reverse=True)


def test_interval_covers_95_percent_when_the_prior_is_true():
    ranges = [credible_interval(s, 7) for s in range(8)]
    rates = np.linspace(0.0005, 0.9995, 1000)
    hit = [sum(comb(7, s) * p**s * (1 - p) ** (7 - s) for s, (a, b) in enumerate(ranges) if a <= p <= b) for p in rates]
    assert np.mean(hit) == pytest.approx(0.95, abs=0.002)


def test_interval_rejects_impossible_counts():
    with pytest.raises(ValueError):
        credible_interval(3, 2)


def test_shrunk_mean_is_the_repo_predictor():
    question = [{"name": "m"}, {"benchmark_id": "b"}]
    assert shrunk_mean(3, 4, 2) == predict(question, [(question, a) for a in (1, 1, 0, 1)])


def test_expected_brier_known_cases():
    assert expected_brier(0.5, 0, 2) == pytest.approx(0.25)
    # empirical mean: unavoidable part plus p(1-p)/n
    assert expected_brier(0.3, 7, 0) == pytest.approx(0.21 + 0.21 / 7)


def test_expected_alc_agrees_with_the_simulated_evaluator():
    rng = np.random.default_rng(0)
    rows = [{"model_id": f"m{m}", "benchmark_id": "b", "item_id": i, "correct": int(rng.random() < 0.7)}
            for m in range(300) for i in range(80)]
    simulated = evaluate_budgets(rows, predict, min_items=80)["mean_alc_brier"]
    assert simulated == pytest.approx(expected_alc(0.7, 2), abs=0.006)


def test_shrinkage_loses_for_very_easy_benchmarks():
    """The method's known weak spot, kept here so nobody claims it always wins."""
    assert expected_alc(0.97, 2) > expected_alc(0.97, 0)
    assert expected_alc(0.7, 2) < expected_alc(0.7, 0)
