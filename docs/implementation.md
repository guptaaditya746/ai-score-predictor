# Implementation

## What the baseline does

- `src/ai_score_predictor/predictor.py` estimates correctness with a Beta-Binomial mean and prior strength (M=2).
- `src/ai_score_predictor/evaluation.py` predicts each recorded row from the other rows belonging to the same model and benchmark.
- `src/ai_score_predictor/metrics.py` reports Brier score and equal-width expected calibration error.
- `src/ai_score_predictor/pipeline_registry.py` exposes the example and `baseline_evaluation` Kedro pipelines.

The leave-one-out flow is an educational offline check. It is not the competition's streamed test-time adaptation protocol. The configuration rows are synthetic and must not be presented as benchmark results.

## Learning-curve comparison

- `budget_evaluation.py` splits each model-benchmark pair's items into acquisition and evaluation halves, reveals the first 0, 1, 3, 7, 15 or 31 acquisition labels, scores the evaluation half, and averages pairs equally. `metrics.area_under_learning_curve` applies the weights 0.1/0.2/0.2/0.2/0.2/0.1, which equal the trapezoid area of Brier against log2(n+1) described by the public ProbityX code.
- `baselines.py` holds the constant 0.5 and unsmoothed empirical-mean predictors for comparison.
- `synthetic.py` generates demonstration rows. The split rule, random policy and data differ from the official platform, so results are comparable only between predictors run here.
- `submission/build_zip.py` writes `model.py` (a copy of `predictor.py` with the MIT notice) into a ZIP. Validate it with the official `check_submission_zip.py`.
- The duplicate root-level `predictor.py` and `pipeline.py` were removed; the package version is the single source.

## Use

From the repository root:

```bash
pip install -e .
kedro run
kedro run --pipeline=baseline_evaluation
```

For real data, create rows with `model_id`, `benchmark_id`, and binary `correct` fields. Confirm the official competition schema and split protocol first. Never include a row's outcome in the data used to predict that same row.

## Attribution

The Beta-Binomial estimator is adapted from [ProbityX](https://github.com/omuili/probityx-aims-2026), whose repository is MIT-licensed. Its attribution and license notice remain in `src/ai_score_predictor/predictor.py`. The [official baseline predictors](https://github.com/aims-foundations/paiec_baseline) are the reference for competition data and scoring.
