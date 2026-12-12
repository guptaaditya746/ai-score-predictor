# AI Score Predictor

## The problem

Testing an AI on thousands of questions can take a lot of time and money. Can we predict whether it will answer a new question correctly after seeing only a few of its previous results?

The Predictive AI Evaluation Competition asks participants to estimate the chance that an AI system answers a particular task correctly. Predictors use information about the system and task, and can learn from a limited number of revealed results.

## Example

Imagine an AI answered seven out of ten biology questions correctly. Given what we know about the model and a new question, how likely is it to answer that question correctly? A useful predictor gives a probability, such as 70%, rather than pretending certainty.

## Baseline

This Kedro project includes a Beta-Binomial probability predictor and a leave-one-out scoring flow. The prior pulls estimates based on very few answers toward 50%, reducing overconfidence. A synthetic example is provided so the flow has an understandable starting point.

The competition scores Brier at several label budgets (0, 1, 3, 7, 15 and 31 revealed answers) and combines them into one area-under-the-learning-curve number. `kedro run --pipeline=budget_comparison` approximates that on synthetic data and compares the Beta-Binomial predictor with a constant 0.5 and the plain empirical mean (the official baseline's behaviour). `submission/build_zip.py` packages the predictor as the `model.py` entry the official baseline repository describes.

This is a learning baseline. It is not the official evaluator, and it has only been run on synthetic data, so no competition score is claimed.

## Study conclusion

**Closed (12 Dec 2026).** Beta-Binomial shrinkage beat constant 0.5 and the empirical mean in 9/9 synthetic cells. It was never tested on real data: the measurement-db replay is built and tested but was never executed.

![Study conclusion: four panels of measured results](https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/docs/figures/study_conclusion.png)

Full write-up, including what run 3 was expected to show (expectations, not measurements): [STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).

## Results: synthetic budget sweep

**Setup.** Offline protocol, synthetic ground truth: hidden per-(model, benchmark) success rates ~ U(0.15, 0.85); 3 grid sizes (2×2, 4×4, 8×4 models × benchmarks) × 3 item budgets (80, 160, 400 per benchmark); 20 seeds per cell. Metric: ALC Brier (lower is better). Predictors: constant 0.5, empirical mean, Beta-Binomial with shrinkage.

| Grid | Items | Const 0.5 | Empirical mean | Beta-Binomial | BB wins |
| --- | --- | --- | --- | --- | --- |
| 2×2 | 80 / 160 / 400 | 0.250 | 0.272 / 0.293 / 0.273 | **0.233 / 0.242 / 0.232** | 15 / 13 / 16 of 20 |
| 4×4 | 80 / 160 / 400 | 0.250 | 0.277 / 0.279 / 0.281 | **0.234 / 0.236 / 0.236** | 19 / 18 / 18 of 20 |
| 8×4 | 80 / 160 / 400 | 0.250 | 0.278 / 0.282 / 0.278 | **0.235 / 0.237 / 0.235** | 20 / 19 / 20 of 20 |

![Mean ALC Brier against items per benchmark for three predictors in three synthetic grids, with 95% bands over seeds](docs/figures/budget_sweep.png)

- **Shrinkage wins in 9/9 cells**, by 0.008–0.018 Brier against the constant baseline.
- **The naive estimator is worse than guessing.** The empirical mean loses to constant 0.5 everywhere (over-confident on few items).
- **The win grows more reliable with grid size** (13–16/20 on 2×2 → 19–20/20 on 8×4): more cells give the prior more to pool.
- **Flat in item budget**: 80 → 400 items barely moves any curve, so the gain comes from pooling across cells, not from more items.

**Limits.** Synthetic data only; nothing here is measured on real AI systems. Related: arXiv 2612.00540 (item difficulty + hierarchical shrinkage), which compares against a hierarchical mean rather than Beta-Binomial.

**Reproduce.** `python scripts/sweep.py --out sweep.json`, then `cluster/plot_results.py` in physics-through-ai-eyes. Same numbers on the cluster run 20261211-201417.

## Published participant solution and sources

The [ProbityX submission](https://github.com/omuili/probityx-aims-2026) describes the Beta-Binomial approach. Its public repository uses the MIT License; the adapted predictor retains its source and license notice.

- [Official competition](https://competition.measurementdb.org/)
- [Official baseline predictors](https://github.com/aims-foundations/paiec_baseline)
- Attribution and licenses: [NOTICE.md](NOTICE.md)

## Run

Install the Kedro project, then run `kedro run` for the one-row example, `kedro run --pipeline=baseline_evaluation` for the leave-one-out example, or `kedro run --pipeline=budget_comparison` for the budget comparison. Read [implementation details](docs/implementation.md) before substituting official data.
