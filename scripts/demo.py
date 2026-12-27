"""From a few right/wrong answers to a predicted score. MADE-UP data, CPU, a few seconds.

Usage:
  python scripts/demo.py                  # one made-up AI system, then 200 of them
  python scripts/demo.py --answers 1101   # your own answers: 1 = right, 0 = wrong

The first form writes demo.json and demo.png to demo_output/ (change it with --out).
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ai_score_predictor.baselines import constant_half, empirical_mean  # noqa: E402
from ai_score_predictor.budget_evaluation import compare_predictors  # noqa: E402
from ai_score_predictor.metrics import BUDGETS, brier_score  # noqa: E402
from ai_score_predictor.predictor import predict  # noqa: E402
from ai_score_predictor.synthetic import make_synthetic_rows  # noqa: E402
from ai_score_predictor.uncertainty import credible_interval  # noqa: E402

PREDICTORS = {"constant_0.5": constant_half, "empirical_mean": empirical_mean, "beta_binomial": predict}
QUESTION = [{"name": "made-up-system"}, {"benchmark_id": "made-up-benchmark"}]
SEED = 0  # the first seed we tried; not picked for a nice picture


def describe(answers):
    """Every predictor's estimate after these answers, plus the 95% range."""
    labeled = [(QUESTION, answer) for answer in answers]
    low, high = credible_interval(sum(answers), len(answers))
    return {"answers": len(answers), "right": sum(answers), "low": low, "high": high,
            **{name: function(QUESTION, labeled) for name, function in PREDICTORS.items()}}


def one_system():
    """Reveal 31 answers one by one; score each estimate on answers never shown."""
    rows = make_synthetic_rows(models=1, benchmarks=1, items=431, seed=SEED)
    answers = [row["correct"] for row in rows]
    shown, unseen = answers[: max(BUDGETS)], answers[max(BUDGETS):]
    steps = []
    for n in range(len(shown) + 1):
        step = describe(shown[:n])
        step["brier"] = {name: brier_score([step[name]] * len(unseen), unseen) for name in PREDICTORS}
        steps.append(step)
    return {"shown": "".join(map(str, shown)), "unseen_items": len(unseen),
            "unseen_share_right": sum(unseen) / len(unseen), "steps": steps}


def many_systems():
    """The same game for 200 made-up system-benchmark pairs, with the repo's evaluator."""
    rows = make_synthetic_rows(models=50, benchmarks=4, items=160, seed=SEED)
    scored = compare_predictors(rows, PREDICTORS, seed=SEED, min_items=160)
    return {"pairs": scored["beta_binomial"]["n_pairs"],
            "mean_alc_brier": {name: r["mean_alc_brier"] for name, r in scored.items()},
            "mean_brier_by_budget": {name: r["mean_brier_by_budget"] for name, r in scored.items()}}


def draw(one, many, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figure_style import COLOURS, LABELS, MARKERS, finish

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    steps = one["steps"]
    n = [s["answers"] for s in steps]
    left.fill_between(n, [s["low"] for s in steps], [s["high"] for s in steps],
                      color=COLOURS["beta_binomial"], alpha=0.15, lw=0, label="95% range")
    for name in PREDICTORS:
        left.plot(n, [s[name] for s in steps], color=COLOURS[name], lw=2, label=LABELS[name],
                  marker=MARKERS[name], markevery=list(BUDGETS), ms=7)
    left.axhline(one["unseen_share_right"], color="#333333", lw=1.2, ls="--",
                 label=f"share right on {one['unseen_items']} unseen questions")
    left.set(title="One made-up AI system", xlabel="answers seen", ylabel="predicted share of right answers",
             ylim=(-0.03, 1.03))
    left.legend(fontsize=8.5, frameon=False, loc="lower right", ncol=1)
    positions = range(len(BUDGETS))
    for name in PREDICTORS:
        right.plot(positions, [many["mean_brier_by_budget"][name][b] for b in BUDGETS], color=COLOURS[name],
                   marker=MARKERS[name], ms=7, lw=2, label=LABELS[name])
    right.set(title=f"Average over {many['pairs']} made-up system-benchmark pairs", xlabel="answers seen",
              ylabel="Brier score (lower is better)")
    right.set_xticks(list(positions), [str(b) for b in BUDGETS])
    right.legend(fontsize=8.5, frameon=False)
    finish(figure, path, "MADE-UP data (hidden success rates between 0.15 and 0.85), not real AI systems.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", help="your own answers, for example 1101")
    parser.add_argument("--out", default="demo_output")
    args = parser.parse_args()
    if args.answers is not None:
        if set(args.answers) - {"0", "1"}:
            parser.error("--answers may contain only 0 and 1")
        step = describe([int(c) for c in args.answers])
        print(f"{step['right']} of {step['answers']} right: predicted {step['beta_binomial']:.1%}, "
              f"95% range {step['low']:.0%} to {step['high']:.0%} (empirical mean {step['empirical_mean']:.1%})")
        return
    one, many = one_system(), many_systems()
    print("MADE-UP DATA. One made-up AI system, answers revealed one by one:\n")
    print(f"{'seen':>4} {'right':>5} {'empirical mean':>15} {'Beta-Binomial':>14} {'95% range':>12}")
    for budget in BUDGETS:
        s = one["steps"][budget]
        print(f"{s['answers']:>4} {s['right']:>5} {s['empirical_mean']:>15.1%} {s['beta_binomial']:>14.1%} "
              f"{s['low']:>6.0%}-{s['high']:.0%}")
    print(f"\nShare right on {one['unseen_items']} unseen questions: {one['unseen_share_right']:.1%}")
    print(f"\nAverage Brier ALC over {many['pairs']} made-up system-benchmark pairs (lower is better):")
    for name, value in many["mean_alc_brier"].items():
        print(f"  {name:15s} {value:.4f}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"warning": "made-up data; says nothing about real AI systems", "seed": SEED,
              "one_system": one, "many_systems": many}
    (out / "demo.json").write_text(json.dumps(result, indent=1) + "\n")
    draw(one, many, out / "demo.png")
    print(f"\nWrote {out / 'demo.json'} and {out / 'demo.png'}")


if __name__ == "__main__":
    main()
