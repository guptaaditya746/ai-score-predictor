"""Offline learning-curve evaluation modelled on the competition's description.

For each model-benchmark pair with enough items: split its items into an acquisition
pool and an evaluation pool (seeded 50/50), stream acquisition items in a fixed random
order, reveal the first n labels for n in the budgets, and score predictions on the
evaluation items only. Pair scores are averaged with equal weight.

This follows the published description but is not the official evaluator: its exact
split, acquisition policy and data are not reproduced, so numbers are only comparable
between predictors run here, never with the leaderboard.
"""
import random

from .metrics import BUDGETS, area_under_learning_curve, brier_score, expected_calibration_error


def evaluate_budgets(rows, predictor, seed=0, min_items=8, budgets=BUDGETS):
    """Return per-pair and averaged Brier, ECE and ALC. Rows need model_id,
    benchmark_id, item_id and binary correct; item_id must be unique within a pair."""
    groups = {}
    for row in rows:
        for key in ("model_id", "benchmark_id", "item_id", "correct"):
            if key not in row:
                raise ValueError(f"Every row needs {key}")
        if row["correct"] not in (0, 1, False, True):
            raise ValueError("correct must be a binary label")
        groups.setdefault((str(row["model_id"]), str(row["benchmark_id"])), []).append(row)

    pair_results = {}
    for (model, benchmark), members in sorted(groups.items()):
        ids = [str(r["item_id"]) for r in members]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate item_id in pair {model}/{benchmark}")
        if len(members) < int(min_items):
            continue
        rng = random.Random(f"{seed}|{model}|{benchmark}")
        ordered = sorted(members, key=lambda r: str(r["item_id"]))
        rng.shuffle(ordered)
        half = len(ordered) // 2
        acquisition, evaluation = ordered[:half], ordered[half:]
        if max(budgets) > len(acquisition):
            continue  # not enough acquisition items to reveal the largest budget
        subject = {"name": model}
        item = {"benchmark_id": benchmark}
        brier_by_budget, ece_by_budget = {}, {}
        for budget in budgets:
            labeled = [[[subject, item], int(r["correct"])] for r in acquisition[:budget]]
            probabilities = [float(predictor([subject, item], labeled)) for _ in evaluation]
            outcomes = [int(r["correct"]) for r in evaluation]
            brier_by_budget[budget] = brier_score(probabilities, outcomes)
            ece_by_budget[budget] = expected_calibration_error(probabilities, outcomes)
        pair_results[f"{model}/{benchmark}"] = {
            "n_evaluation_items": len(evaluation),
            "brier_by_budget": brier_by_budget,
            "ece_by_budget": ece_by_budget,
            "alc_brier": area_under_learning_curve(brier_by_budget),
        }
    if not pair_results:
        raise ValueError("No pair had enough items; lower min_items or add data")
    n = len(pair_results)
    return {
        "n_pairs": n,
        "mean_alc_brier": sum(p["alc_brier"] for p in pair_results.values()) / n,
        "mean_brier_by_budget": {
            b: sum(p["brier_by_budget"][b] for p in pair_results.values()) / n for b in budgets
        },
        "pairs": pair_results,
        "protocol": "offline approximation of the described learning-curve protocol; not the official evaluator",
    }


def compare_predictors(rows, predictors, **options):
    """Run several named predictors on identical splits; lower ALC Brier is better."""
    return {name: evaluate_budgets(rows, fn, **options) for name, fn in predictors.items()}
