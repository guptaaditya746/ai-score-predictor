# Data and evaluation plan

This note describes the next steps for the learning baseline. It is not a report of competition results.

## What goes in

Use the official competition data and follow its terms. Keep downloaded data under `data/01_raw/`; do not commit private, restricted, or large benchmark files. The baseline should need one row per model-task observation, with:

| Field | Meaning |
| --- | --- |
| `model_id` | Stable identifier for the evaluated AI system |
| `task_id` | Stable identifier for the evaluated task |
| `correct` | Whether the model's answer was correct |
| `revealed` | Whether this outcome is available to the predictor |
| `prediction_id` | Identifier for the outcome whose probability is requested |

The official data schema takes priority if its names or layout differ. Add an explicit mapping step rather than silently changing source data.

## Learning flow

1. Read the competition data and check required columns.
2. Split by the competition's prescribed groups. Keep every held-out outcome out of fitting and tuning.
3. Build a simple frequency estimate from revealed outcomes.
4. Apply Beta-Binomial shrinkage so estimates based on very few observations move toward a prior instead of becoming overconfident.
5. Produce one probability per requested prediction and preserve its identifier.
6. Score predictions with the official metric and compare with the official baseline.

## Probability checks

Predictions must be numeric, finite, and between 0 and 1. Each requested identifier should appear exactly once. Report calibration and the official metric separately: a predictor can rank cases well while giving poorly calibrated probabilities.

## Reproducibility

Record the data version, split definition, prior parameters, and metric implementation alongside each result. Do not describe a locally chosen split or an unverified score as an official leaderboard result.

## Attribution

The Beta-Binomial idea is adapted for study from the published [ProbityX solution](https://github.com/omuili/probityx-aims-2026). This repository is a small learning implementation, not a byte-for-byte copy or a verified reproduction. The [official baseline predictors](https://github.com/aims-foundations/paiec_baseline) and competition rules are the references for data format and evaluation.
