# Implementation

## What the baseline does

- `src/ai_score_predictor/predictor.py` estimates correctness with a Beta-Binomial mean and prior strength (M=2).
- `src/ai_score_predictor/evaluation.py` predicts each recorded row from the other rows belonging to the same model and benchmark.
- `src/ai_score_predictor/metrics.py` reports Brier score and equal-width expected calibration error.
- `src/ai_score_predictor/pipeline_registry.py` exposes the example and `baseline_evaluation` Kedro pipelines.

The leave-one-out flow is an educational offline check. It is not the competition's streamed test-time adaptation protocol. The configuration rows are synthetic and must not be presented as benchmark results.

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
