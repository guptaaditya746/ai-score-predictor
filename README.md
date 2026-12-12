<h1 align="center">AI Score Predictor</h1>

<p align="center"><i>Predict how often an AI system will answer correctly, after seeing only a few of its answers.</i></p>

<p align="center"><img alt="NeurIPS 2026: PAIEC" src="https://img.shields.io/badge/NeurIPS%202026-PAIEC-4c6ef5"> <img alt="status: concluded" src="https://img.shields.io/badge/status-concluded-lightgrey"> <img alt="tests: 32 passed" src="https://img.shields.io/badge/tests-32%20passed-2ea44f"> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/budget_sweep.png" alt="Brier ALC against items per benchmark for three predictors in three synthetic grids" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** Beta-Binomial shrinkage beats a constant 0.5 and the plain empirical mean in all 9 synthetic settings.
The empirical mean is worse than guessing 0.5. The data is synthetic only: the replay on real competition data
is built but was never run.

## Results

Synthetic ground truth, 20 seeds per cell, Brier ALC over budgets 0–31 (lower is better).

| Grid (models × benchmarks) | Constant 0.5 | Empirical mean | Beta-Binomial | Beta-Binomial wins |
| :-- | --: | --: | --: | :-: |
| 2 × 2 | 0.250 | 0.272–0.293 | **0.232–0.242** | 13–16 of 20 |
| 4 × 4 | 0.250 | 0.277–0.281 | **0.234–0.236** | 18–19 of 20 |
| 8 × 4 | 0.250 | 0.278–0.282 | **0.235–0.237** | 19–20 of 20 |

- **Pooling, not items, drives the gain.** The curves are flat from 80 to 400 items per benchmark, and the win
  grows more reliable with more cells.
- **Real data is the open question.** Participants report about 0.03 Brier ALC over the empirical mean on
  measurement-db; we never checked this ourselves.

## Quick start

```bash
pip install -e .
PYTHONPATH=src python -m pytest -q tests  # 32 tests, CPU only
python scripts/sweep.py --out sweep.json  # the synthetic sweep above
kedro run --pipeline=budget_comparison    # same comparison as a Kedro pipeline
python scripts/replay_real.py --help      # leave-one-benchmark-out replay on measurement-db (gated)
```

## Layout

```
src/ai_score_predictor/   Beta-Binomial predictor, Brier ALC metric, synthetic and real-data replay
scripts/                  synthetic sweep, real-data replay
submission/               model.py packaging for the official interface
docs/                     figures, ideas log, research note
```

## Status

The study is closed. See the [study conclusion](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md)
and [docs/ideas-log.md](docs/ideas-log.md).

> Learning experiments on our own scorers and public data. Not official competition scores; not comparable to leaderboard numbers.

**Sources.** [PAIEC competition](https://competition.measurementdb.org/) ·
[official baselines](https://github.com/aims-foundations/paiec_baseline) ·
[ProbityX](https://github.com/omuili/probityx-aims-2026) (MIT, approach adapted). Attribution in [NOTICE.md](NOTICE.md).
