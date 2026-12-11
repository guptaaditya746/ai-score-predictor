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

## Synthetic budget sweep

![Mean ALC Brier against items per benchmark for constant 0.5, the empirical mean and the Beta-Binomial predictor, in three synthetic set-ups](docs/figures/budget_sweep.png)

On synthetic data only (hidden success rates drawn from 0.15 to 0.85, 20 seeds per point), the Beta-Binomial predictor has the lowest mean ALC Brier in all nine set-ups: about 0.233 to 0.242, against 0.250 for a constant 0.5 and 0.272 to 0.293 for the plain empirical mean. It wins 13 to 20 of the 20 seeds. The gap is widest and steadiest with more models and benchmarks. This shows how the predictors behave under the offline protocol; it says nothing about real AI systems. Re-draw with `python scripts/sweep.py --out sweep.json` and `cluster/plot_results.py` in the physics-through-ai-eyes repository.

## Published participant solution and sources

The [ProbityX submission](https://github.com/omuili/probityx-aims-2026) describes the Beta-Binomial approach. Its public repository uses the MIT License; the adapted predictor retains its source and license notice.

- [Official competition](https://competition.measurementdb.org/)
- [Official baseline predictors](https://github.com/aims-foundations/paiec_baseline)
- Attribution and licenses: [NOTICE.md](NOTICE.md)

## Run

Install the Kedro project, then run `kedro run` for the one-row example, `kedro run --pipeline=baseline_evaluation` for the leave-one-out example, or `kedro run --pipeline=budget_comparison` for the budget comparison. Read [implementation details](docs/implementation.md) before substituting official data.
