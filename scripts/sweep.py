"""Sweep the synthetic budget comparison over seeds and sizes (pure Python, CPU).

Usage: python scripts/sweep.py [--out results.json]
Every number comes from SYNTHETIC rows with a hidden success rate drawn from 0.15-0.85,
so it shows how the predictors behave under the offline protocol, not how any real AI
system performs. Lower ALC Brier is better.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ai_score_predictor.baselines import constant_half, empirical_mean  # noqa: E402
from ai_score_predictor.budget_evaluation import compare_predictors  # noqa: E402
from ai_score_predictor.predictor import predict  # noqa: E402
from ai_score_predictor.synthetic import make_synthetic_rows  # noqa: E402

PREDICTORS = {"constant_0.5": constant_half, "empirical_mean": empirical_mean, "beta_binomial": predict}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sweep.json")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    results = []
    for models, benchmarks in ((2, 2), (4, 4), (8, 4)):
        for items in (80, 160, 400):
            wins = {name: 0 for name in PREDICTORS}
            totals = {name: 0.0 for name in PREDICTORS}
            per_seed = {name: [] for name in PREDICTORS}
            for seed in range(args.seeds):
                rows = make_synthetic_rows(models=models, benchmarks=benchmarks, items=items, seed=seed)
                scored = compare_predictors(rows, PREDICTORS, seed=seed, min_items=items)
                alc = {name: r["mean_alc_brier"] for name, r in scored.items()}
                wins[min(alc, key=alc.get)] += 1
                for name, value in alc.items():
                    totals[name] += value
                    per_seed[name].append(value)
            row = {"models": models, "benchmarks": benchmarks, "items": items, "seeds": args.seeds,
                   "mean_alc_brier": {n: totals[n] / args.seeds for n in PREDICTORS}, "wins": wins,
                   "per_seed_alc_brier": per_seed}
            results.append(row)
            cells = "  ".join(f"{n}={row['mean_alc_brier'][n]:.4f}(wins {wins[n]})" for n in PREDICTORS)
            print(f"models={models} benchmarks={benchmarks} items={items}: {cells}", flush=True)
    pathlib.Path(args.out).write_text(json.dumps(results, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
