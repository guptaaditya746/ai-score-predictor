"""Rebuild every result file and chart in NOTES.md, except the sweep and the demo.

Usage: python scripts/make_results.py     (CPU, under a minute; reads results/sweep.json)
Everything here is synthetic or exact arithmetic. Nothing describes a real AI system.
"""
import contextlib
import io
import json
import pathlib
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_score_predictor.expected import expected_alc, expected_brier  # noqa: E402
from ai_score_predictor.metrics import BUDGETS  # noqa: E402
from ai_score_predictor.real_data import run as replay_run  # noqa: E402
from ai_score_predictor.refinement import study  # noqa: E402
from ai_score_predictor.synthetic_irt import irt_rows  # noqa: E402
from ai_score_predictor.uncertainty import credible_interval  # noqa: E402
from figure_style import COLOURS, LABELS, MARKERS, finish  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
T_19 = 2.093  # 97.5% point of Student's t with 19 degrees of freedom (20 seeds)
SWEEP_RATES = np.linspace(0.15, 0.85, 141)  # the range used by synthetic.py


def save(name, data):
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")


def sweep_intervals():
    """Paired differences: both predictors saw the same data in each seed."""
    rows = []
    for cell in json.loads((RESULTS / "sweep.json").read_text()):
        scores = {k: np.array(v) for k, v in cell["per_seed_alc_brier"].items()}
        assert len(scores["beta_binomial"]) == 20
        row = {k: cell[k] for k in ("models", "benchmarks", "items", "wins", "mean_alc_brier")}
        for other in ("constant_0.5", "empirical_mean"):
            d = scores["beta_binomial"] - scores[other]
            half = T_19 * d.std(ddof=1) / np.sqrt(20)
            row[f"minus_{other}"] = {"mean": d.mean(), "low": d.mean() - half, "high": d.mean() + half,
                                     "seeds_better": int((d < 0).sum())}
        rows.append(row)
    save("sweep_intervals", rows)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    names = [f"{r['models']} x {r['benchmarks']}, {r['items']} items" for r in rows]
    for axis, other in zip(axes, ("constant_0.5", "empirical_mean")):
        d = [r[f"minus_{other}"] for r in rows]
        axis.axvline(0, color="#333333", lw=1.2)
        axis.errorbar([x["mean"] for x in d], range(9), xerr=[x["high"] - x["mean"] for x in d], fmt="o",
                      color=COLOURS["beta_binomial"], ms=7, lw=2)
        axis.set(title=f"Beta-Binomial minus {LABELS[other]}", xlabel="difference in Brier ALC (left of 0 = better)")
    axes[0].set_yticks(range(9), names)
    axes[0].invert_yaxis()
    finish(figure, FIGURES / "sweep_intervals.png", "SYNTHETIC data. Dots: mean of 20 seeds. Lines: 95% paired t intervals.")


def beta_picture():
    x = np.linspace(0, 1, 401)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for axis, (right, n) in zip(axes, ((0, 0), (3, 4), (23, 31))):
        density = x**right * (1 - x) ** (n - right)
        density /= density.mean()
        low, high = credible_interval(right, n)
        inside = (x >= low) & (x <= high)
        axis.plot(x, density, color=COLOURS["beta_binomial"], lw=2)
        axis.fill_between(x[inside], density[inside], color=COLOURS["beta_binomial"], alpha=0.2, lw=0)
        mean = (right + 1) / (n + 2)
        axis.axvline(mean, color="#333333", lw=1.2, ls="--")
        axis.set(title=f"{right} right of {n}: predict {mean:.0%}" if n else "Before any answer: predict 50%",
                 xlabel=f"hidden success rate (95% range {low:.0%} to {high:.0%})")
    axes[0].set_ylabel("how believable")
    finish(figure, FIGURES / "beta_updates.png", "Exact curves for example counts. Dashed: the prediction. Shaded: 95% range.")


def budget_curve():
    means = {}
    for name, strength in (("empirical_mean", 0), ("beta_binomial", 2)):
        means[name] = {n: float(np.mean([expected_brier(p, n, strength) for p in SWEEP_RATES])) for n in BUDGETS}
    means["constant_0.5"] = dict.fromkeys(BUDGETS, 0.25)
    floor = float(np.mean(SWEEP_RATES * (1 - SWEEP_RATES)))
    alc = {name: float(np.mean([expected_alc(p, s) for p in SWEEP_RATES]))
           for name, s in (("empirical_mean", 0), ("beta_binomial", 2))}
    save("expected_by_budget", {"hidden_rates": "uniform 0.15 to 0.85", "brier_by_budget": means, "alc": alc,
                                "floor_if_the_hidden_rate_were_known": floor})
    figure, axis = plt.subplots(figsize=(9, 4.6))
    x = range(len(BUDGETS))
    for name in ("constant_0.5", "empirical_mean", "beta_binomial"):
        axis.plot(x, list(means[name].values()), color=COLOURS[name], marker=MARKERS[name], ms=7, lw=2, label=LABELS[name])
    axis.fill_between(x, list(means["beta_binomial"].values()), 0.2, color=COLOURS["beta_binomial"], alpha=0.12, lw=0)
    axis.axhline(floor, color="#333333", ls="--", lw=1.2, label=f"best possible ({floor:.3f}): hidden rate known")
    axis.set_xticks(list(x), [str(b) for b in BUDGETS])
    axis.set(title="The budget curve: expected Brier after 0 to 31 answers", xlabel="answers seen",
             ylabel="expected Brier (lower is better)", ylim=(0.2, None))
    axis.legend(frameon=False, fontsize=9)
    finish(figure, FIGURES / "budget_curve.png",
           "Exact, hidden rates 0.15 to 0.85. The ALC is the average height of a curve (axis starts at 0.20).")


def where_it_wins():
    rates = np.round(np.linspace(0, 1, 201), 3)
    curves = {"constant_0.5": [float(p * (1 - p) + (p - 0.5) ** 2) for p in rates],
              "empirical_mean": [expected_alc(p, 0) for p in rates],
              "beta_binomial": [expected_alc(p, 2) for p in rates]}
    best = [min(curves, key=lambda k: curves[k][i]) for i in range(len(rates))]
    upper = [(p, b) for p, b in zip(rates, best) if p >= 0.5]
    save("where_it_wins", {
        "hidden_rate": rates.tolist(), "expected_alc": curves,
        "constant_best_from_0.5_up_to": max(p for p, b in upper if b == "constant_0.5"),
        "beta_binomial_best_up_to": max(p for p, b in upper if b == "beta_binomial"),
        "note": "symmetric around 0.5; exact values on a grid of 0.005"})
    figure, axis = plt.subplots(figsize=(9, 4.6))
    for name, y in curves.items():
        axis.plot(rates, y, color=COLOURS[name], lw=2, marker=MARKERS[name], markevery=20, ms=7, label=LABELS[name])
    axis.axvspan(0.15, 0.85, color="#999999", alpha=0.1, lw=0, label="range used in our synthetic data")
    axis.set(title="Who wins depends on the hidden success rate", xlabel="hidden success rate of the AI system",
             ylabel="expected Brier ALC (lower is better)")
    axis.legend(frameon=False, fontsize=9, loc="lower center")
    finish(figure, FIGURES / "where_it_wins.png", "Exact arithmetic, no simulation and no real AI system.")


def prior_strength():
    strengths = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48]
    worlds = {"0.15 to 0.85 (our synthetic data)": SWEEP_RATES, "0.80 to 1.00 (easy benchmarks)": np.linspace(0.8, 1, 41)}
    table = {w: [float(np.mean([expected_alc(p, m) for p in rates])) for m in strengths] for w, rates in worlds.items()}
    save("prior_strength", {"strength": strengths, "expected_alc": table,
                            "best_strength": {w: strengths[int(np.argmin(v))] for w, v in table.items()}})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for axis, (world, values) in zip(axes, table.items()):
        axis.plot(range(len(strengths)), values, color=COLOURS["beta_binomial"], marker="o", ms=6, lw=2)
        axis.plot(strengths.index(2), values[strengths.index(2)], "o", ms=13, mfc="none", mec="#333333", mew=1.5,
                  label="our setting, 2")
        axis.set_xticks(range(len(strengths)), [f"{m:g}" for m in strengths])
        axis.set(title=f"Hidden rates {world}", xlabel="prior strength (imaginary answers)",
                 ylabel="expected Brier ALC (lower is better)")
        axis.legend(frameon=False)
    finish(figure, FIGURES / "prior_strength.png", "Exact arithmetic. Strength 0 is the empirical mean. The two vertical axes differ.")


def coverage():
    """How often does the 95% range contain the hidden rate?"""
    from math import comb
    table = {}
    for n in BUDGETS:
        ranges = [credible_interval(s, n) for s in range(n + 1)]
        table[n] = {}
        for label, rates in (("rates_0_to_1", np.linspace(0.0005, 0.9995, 1000)), ("rates_0.15_to_0.85", SWEEP_RATES)):
            table[n][label] = float(np.mean([sum(comb(n, s) * p**s * (1 - p) ** (n - s) for s, (low, high) in
                                                enumerate(ranges) if low <= p <= high) for p in rates]))
    save("interval_coverage", table)


def item_choice():
    """Three small simulations (100 synthetic benchmarks each) with paired bootstrap intervals."""
    out = {}
    weights = np.random.default_rng(746).multinomial(100, np.full(100, 0.01), size=6000) / 100
    for kind in ("factors", "design", "temper"):
        result = study(kind)
        gain = result["pairs"][:, 0] - result["pairs"][:, 1]
        low, high = np.quantile(weights @ gain, [0.05 / 6, 1 - 0.05 / 6])
        out[kind] = {"names": result["names"], "mean_alc_brier": result["pairs"].mean(0).tolist(),
                     "gain": gain.mean(), "low": low, "high": high, "interval": "98.33%, paired bootstrap",
                     "benchmarks": 100, "context": result["context"]}
    save("item_choice", out)
    titles = {"factors": "Learn from similar systems\ninstead of their plain mean", "design": "Ask the most informative\nitems, not random ones",
              "temper": "Average over uncertainty\ninstead of one best guess"}
    figure, axis = plt.subplots(figsize=(9, 3.8))
    axis.axvline(0, color="#333333", lw=1.2)
    for i, kind in enumerate(out):
        r = out[kind]
        axis.errorbar(r["gain"], i, xerr=[[r["gain"] - r["low"]], [r["high"] - r["gain"]]], fmt="o", ms=8, lw=2,
                      color=COLOURS["beta_binomial"])
        axis.annotate(f"{r['gain']:+.4f}", (r["gain"], i), xytext=(4, 9), textcoords="offset points", fontsize=9)
    axis.set_yticks(range(3), [titles[k] for k in out])
    axis.set_ylim(2.5, -0.6)
    axis.set(title="Three extra ideas in simulated worlds", xlabel="Brier ALC saved (right of 0 = better)")
    finish(figure, FIGURES / "item_choice.png", "SYNTHETIC data, 100 made-up benchmarks each. Lines: 98.33% paired bootstrap intervals.")


def known_answer_replay():
    """Run the real-data replay code on a made-up world where we know what should win."""
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        summary = replay_run(folder, rows=irt_rows())
    save("known_answer_replay", {"warning": "made-up Rasch world, not measurement-db", **summary})


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for step in (sweep_intervals, beta_picture, budget_curve, where_it_wins, prior_strength, coverage, item_choice,
                 known_answer_replay):
        step()
        print("done:", step.__name__, flush=True)


if __name__ == "__main__":
    main()
