# Estimating model performance with few labels

Independent evaluation study. How much should one correct answer change a forecast? This independent simulation compares three estimators under a limited question budget.

**Check a prediction by hand.** With one success in one trial the empirical mean gives 1. The symmetric Beta(1,1) prior in src/ai_score_predictor/predictor.py gives (1 + 1)/(1 + 2) = 2/3. Against a subsequent failure those forecasts incur Brier losses of 1 and 4/9. A constant half incurs 1/4. One outcome cannot select a winner. Across many held-out pairs, group forecasts by probability and compare each bin with its success fraction to check calibration. The aggregate Brier score also rewards discrimination. The nine simulated settings say little about shifts between real task families.

From the repository root, run `python -m pytest -q tests/test_core.py` with the project installed and pytest available. These CPU checks exercise the scoring logic. See the runs below for experiment requirements.

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

<p align="center"><i>Predict how often an AI system will answer correctly, after seeing only a few of its answers.</i></p>


<p align="center"><img src="docs/figures/budget_sweep.png" alt="Brier ALC against items per benchmark for three predictors in three synthetic grids" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** On average, Beta-Binomial shrinkage beats a constant 0.5 and the plain empirical mean in all 9 synthetic
settings. In one small setting the gain over 0.5 may be luck. In this synthetic world the empirical mean is even worse
than guessing 0.5; on real data it is probably better (another participant reports 0.237, lower is better). Our data is synthetic only: the replay on real competition data is built but was never run.

**Preparing for an interview?** Read [NOTES.md](NOTES.md): every idea with a picture, results, failures, questions
with answers.

## Results

Synthetic ground truth, 20 seeds per cell, Brier ALC over budgets 0–31 (lower is better).

| Grid (models × benchmarks) | Constant 0.5 | Empirical mean | Beta-Binomial | Beta-Binomial wins |
| :-- | --: | --: | --: | :-: |
| 2 × 2 | 0.250 | 0.272–0.293 | **0.232–0.242** | 13–16 of 20 |
| 4 × 4 | 0.250 | 0.277–0.281 | **0.234–0.236** | 18–19 of 20 |
| 8 × 4 | 0.250 | 0.278–0.282 | **0.235–0.237** | 19–20 of 20 |

- **The gain over the empirical mean is clear** in all 9 settings. Against the constant 0.5 it is clear in 8:
  for 2 × 2 with 160 items the 95% interval still includes zero (−0.018 to +0.002).
- **More models and benchmarks do not make the predictor better, only the comparison more reliable.** Each prediction
  uses only the answers of one system on one benchmark, never those of others. More items do not help either, because
  at most 31 answers are shown.
- **It does not always win.** If a system is right more than about 90% of the time, the plain mean is better. Near 50%,
  the constant 0.5 is better ([chart](docs/figures/where_it_wins.png)).
- **Real data is the open question.** Participants report about 0.03 Brier ALC over the empirical mean on
  measurement-db ([sources](docs/research/2026-12-12-score-prediction.md)); we never checked this ourselves.

Saved numbers and how to rebuild them: [results/](results/README.md).

## See it on one example

A **made-up** AI system answers questions one by one. We see only right (1) or wrong (0), and predict how often it will be
right on questions we have not seen. The first seven answers are `0110111`.

```mermaid
flowchart LR
    A["Imagine 1 right<br/>and 1 wrong answer"] --> B["Add the real answers<br/>5 right, 2 wrong"]
    B --> C["6 right of 9<br/>predict 67%"]
    C --> D["95% range<br/>35% to 91%"]
```

![One made-up system, and the average over 200](results/demo/demo.png)

| Answers seen | Right | Empirical mean | Our prediction | 95% range |
| --: | --: | --: | --: | :-: |
| 0 | 0 | 50% | 50% | 2% to 98% |
| 1 | 0 | **0%** | 33% | 1% to 84% |
| 3 | 2 | 67% | 60% | 19% to 93% |
| 7 | 5 | 71% | 67% | 35% to 91% |
| 15 | 11 | 73% | 71% | 48% to 89% |
| 31 | 19 | 61% | 61% | 44% to 76% |

On 400 unseen questions this system was right **74.5%** of the time.

- **One wrong answer:** the empirical mean says "never right". Shrinkage says 33%, which is less extreme.
- **More answers:** the range gets narrower, and the two methods meet. Shrinkage matters only when data is scarce.
- **An honest surprise:** after 31 answers the prediction is 61%, further from the truth than after 15. The later answers
  were unlucky. The range still contains 74.5%, but only just. This is the first example we drew, not the nicest one.

**What it can tell:** a sensible estimate of the success rate, and how unsure it is.
**What it cannot tell:** which question the system will get wrong, why, or how it does on another benchmark. The range is
only right if the shown questions are a random sample of the ones you care about.

## Try it in one minute

No download, no GPU. It takes about 3 seconds after the install.

```bash
pip install -e ".[plots]"
python scripts/demo.py                  # the example above, then 200 made-up pairs
python scripts/demo.py --answers 1101   # your own answers: 1 = right, 0 = wrong
```

```
3 of 4 right: predicted 66.7%, 95% range 28% to 95% (empirical mean 75.0%)
```

The first command writes a chart and a small result file to `demo_output/`. Average Brier ALC over its 200 made-up pairs:
Beta-Binomial **0.237**, constant 0.5 0.250, empirical mean 0.281 ([saved output](results/demo/demo.json)).

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest -q                 # 44 tests, CPU only
python scripts/sweep.py --out sweep.json  # the synthetic sweep above, 15 seconds
python scripts/make_results.py            # intervals and charts in NOTES.md
kedro run --pipeline=budget_comparison    # one small comparison as a Kedro pipeline
python scripts/replay_real.py --help      # real-data replay (measurement-db, gated)
```

## Layout

```
NOTES.md                  interview notes: ideas, results, limits, questions
src/ai_score_predictor/   predictor, uncertainty, Brier ALC metric, synthetic and real data
scripts/                  demo, synthetic sweep, charts, real-data replay
results/                  saved numbers behind this page (all synthetic)
tests/                    also check that the table above matches results/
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
