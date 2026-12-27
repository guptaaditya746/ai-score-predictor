"""Checks of the predictors, the metric and the budget evaluation."""
import pytest

from ai_score_predictor.baselines import empirical_mean
from ai_score_predictor.budget_evaluation import evaluate_budgets
from ai_score_predictor.metrics import ALC_WEIGHTS, area_under_learning_curve, brier_score
from ai_score_predictor.predictor import predict
from ai_score_predictor.synthetic import make_synthetic_rows

S, I = {"name": "m"}, {"benchmark_id": "b"}  # noqa: E741


def test_beta_binomial_shrinks_toward_half():
    assert predict([S, I], []) == 0.5
    assert predict([S, I], [([S, I], 1)]) == pytest.approx(2 / 3)


def test_empirical_mean_is_unsmoothed():
    assert empirical_mean([S, I], [([S, I], 0)]) == 0.0
    assert empirical_mean([S, I], []) == 0.5


def test_alc_weights_sum_to_one():
    assert sum(ALC_WEIGHTS.values()) == pytest.approx(1.0)
    assert area_under_learning_curve({b: 0.2 for b in ALC_WEIGHTS}) == pytest.approx(0.2)


def test_brier():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0


def test_budget_evaluation_runs_on_synthetic_rows():
    rows = make_synthetic_rows(models=1, benchmarks=1, items=80, seed=1)
    result = evaluate_budgets(rows, predict, seed=1, min_items=80)
    assert result["n_pairs"] == 1
    assert 0.0 <= result["mean_alc_brier"] <= 1.0


def test_budget_evaluation_rejects_duplicate_items():
    rows = make_synthetic_rows(models=1, benchmarks=1, items=80) * 2
    with pytest.raises(ValueError):
        evaluate_budgets(rows, predict, min_items=80)
