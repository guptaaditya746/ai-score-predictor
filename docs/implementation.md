# Implementation status

A Kedro pipeline prepares sample observations, applies the Beta-Binomial predictor adapted from ProbityX, and produces an in-memory report. Example inputs are configured in `conf/base/parameters.yml`.

Install with `pip install -e .`, then use `kedro run` from the repository root. The Kedro project has not yet been executed or benchmarked. The example uses synthetic observations and does not reproduce an official evaluation result.

Source and license notice are preserved in `src/ai_score_predictor/predictor.py`.
