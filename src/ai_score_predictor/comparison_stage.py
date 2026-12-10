"""Kedro nodes for the synthetic budget comparison."""
from .baselines import constant_half, empirical_mean
from .budget_evaluation import compare_predictors
from .predictor import predict
from .synthetic import make_synthetic_rows


def run_comparison(settings):
    rows = make_synthetic_rows(
        models=settings["models"], benchmarks=settings["benchmarks"],
        items=settings["items"], seed=settings["seed"],
    )
    results = compare_predictors(
        rows,
        {"constant_0.5": constant_half, "empirical_mean": empirical_mean, "beta_binomial": predict},
        seed=settings["seed"],
        min_items=settings.get("min_items", 8),
    )
    return {
        "mean_alc_brier": {name: r["mean_alc_brier"] for name, r in results.items()},
        "details": results,
        "warning": "synthetic data; shows the protocol working, not how any AI system performs",
    }
