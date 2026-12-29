# Ideas log (Predictive AI Evaluation)

## To try

Optional extensions to [the synthetic study](../NOTES.md). Keep the original predictor as a frozen baseline. Start with the existing replay path when real response data are available. Label simulations separately.

### 1. Does shrinkage transfer to unseen model families?

Build a replay matrix that holds out entire model families and, separately, entire benchmarks. Compare the empirical mean, fixed m = 2 prior and a hierarchical prior learned only from training cells. Reuse identical revealed items at every budget, including a common cold-start rule at zero.

**Decision.** Require lower Brier ALC than both baselines with paired intervals across held-out groups. Report budgets 0, 1, 3, 7, 15 and 31 separately and isolate very easy and hard benchmarks.

### 2. Can we choose more informative questions under a fixed budget?

Fit item difficulty and discrimination using training systems. Compare uniform sampling, a fixed difficulty-balanced panel and an adaptive policy that selects the next item from current uncertainty. Simulate sequential reveals on unseen systems with no access to unrevealed answers.

**Decision.** Predict the same full benchmark score for every policy. Require lower Brier ALC than both controls on held-out families. Report selection overhead and worst-family performance. Keep this separate from fixed-order competition replay.

### 3. Can predictions carry reliable uncertainty under distribution shift?

Construct predictive intervals from the fixed prior, a hierarchical model and a residual calibration method trained on separate systems. Stress-test correlated item clusters and changing model mix, then evaluate on a later release cohort if available.

**Decision.** Compare empirical coverage and interval width at a proposed 90% target by budget. Prefer the narrowest method meeting coverage within sampling uncertainty. Report undercoverage for extreme scores and any loss in point accuracy.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Earlier study

The entries below follow the original timeline. Later results supersede earlier plans.

This repo is the baseline. Ideas go here; improved models should live in a separate
comparison so the baseline stays a baseline.

## Tried: worked
| Idea | Result | Note |
| --- | --- | --- |
| Beta-Binomial vs constant 0.5 and empirical mean, synthetic sweep (20 seeds each) | Wins 13-20 of 20 seeds in every size; ALC about 0.233-0.242 vs 0.250 (constant) and 0.27-0.29 (empirical mean) | Synthetic data only; says nothing about real AI systems. The larger the grid, the more often it wins (8x4: 19-20 of 20). |
| Beta-Binomial with a prior | Beats the unsmoothed empirical mean on synthetic data | Synthetic only. |

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Beta-Binomial vs constant 0.5 on one tiny synthetic run (4 pairs, seed 0) | 0.2715 vs 0.2500 (lost) | A single small draw; the 20-seed sweep above shows it usually wins. Lesson: never judge from one seed. |

## Earlier proposals
- Hierarchical Rasch-style shrinkage plus an LLM item-difficulty estimate
  (reported by one participant repo to beat Beta-Binomial locally; verify the source first).
- A separate cold-start model for budget 0, blended toward observed labels at larger budgets.
- Calibration (isotonic/Platt) checked per budget, since the score is Brier.
- Report every budget (0, 1, 3, 7, 15, 31) separately, not just the combined score.

## Research notes (checked 2026-12-11)
- Paper: Patel, Wang, Ahn, Papalexakis, "Predicting LLM Benchmark Performance from Few Labels:
  LLM-Rated Item Difficulty and Hierarchical Shrinkage for Cold-Start Evaluation",
  arXiv:2612.00540 (verified the page exists). Its abstract compares against a
  **hierarchical-mean** baseline (0.194 vs 0.229 ALC; budget-0 Brier 0.245 -> 0.221), **not**
  against Beta-Binomial. Do not describe it as beating Beta-Binomial.
- Participant repo `veseluhha/paiec-2026` (hierarchical Rasch + zero-shot LLM difficulty
  judge; local LOBO ALC 0.2057 vs 0.2131 for its NumPy version). Reported by an outside
  audit, **not checked by us**. Its 0.1765 platform number is not comparable with LOBO.
- Plan: add an item-difficulty arm as a *separate* comparison, evaluated per budget under one
  fixed split; keep this baseline unchanged.

## Working rules (decided 2026-12-11)
- These repos are for private learning, so licences do not block *local* experiments:
  third-party adapters, datasets and published methods may be used on the user's machine.
- Attribution is still kept for anything reused.
- The repos are public, so third-party code, weights and data are **not committed**; scripts
  download them at run time. Results built on borrowed or contaminated parts are labelled
  as learning experiments, never as leaderboard-style numbers.

## Figures (2026-12-11)
- README now shows the synthetic budget sweep with 95% intervals over 20 seeds (`docs/figures/budget_sweep.png`). Beta-Binomial lowest in all nine set-ups, wins 13-20 of 20 seeds. Synthetic only.

## 2026-12-12

| Idea | Outcome | Why / next |
| --- | --- | --- |
| Beta-Binomial vs constant vs empirical mean (synthetic sweep, 20 seeds) | BB wins 9/9 cells; empirical mean worse than constant | Confirmed on the cluster run with identical numbers. Next: real model-benchmark data, and item difficulty (arXiv 2612.00540) |

## Built for run 3 (2026-12-12, CPU-tested only)
- `real_data.py` + `scripts/replay_real.py`: leave-one-benchmark-out replay on measurement-db (gated), 50/50 acquisition/evaluation split per (subject, benchmark), budgets 0–31, Brier ALC, benchmark bootstrap against the empirical mean.
- Methods: constant 0.5, empirical mean, m=2 Beta-Binomial (ours), learned prior (subject macro mean on other benchmarks, strength fitted on other benchmarks), peer item offsets (needs other subjects' labels on the same items; may not exist in the real task).
- Known-answer check (`synthetic_irt.py`, Rasch world): ranking comes out as the world implies (item offset < learned prior < m=2 < empirical); with no shared structure the item term gives nothing. Lesson from writing it: priors and peer counts must be computed once per benchmark, or the replay is quadratic.
- Unknown until the run: measurement-db's column names (discovered by name, printed; `--columns` overrides).

## Refinement R4 • 2026-12-12 • synthetic CPU results

100 independent synthetic benchmarks per study. Failure means the paired
98.33% bootstrap lower endpoint for Brier ALC reduction is at most zero.

- `score_factors` tested whether residual peer factors identify a target's skills. Rank-two SVD plus ridge vs peer means failed, +0.00369 [−0.00506, 0.01272]. The first few observations can make individual fits noisy.
- `score_design` tested whether covering different latent directions reduces that variance. D-optimal acquisition beat random with the same estimator, +0.01851 [0.01243, 0.02470].
- `score_temper` tested nonlinear probability averaging. Gaussian posterior quadrature vs plug-in logits passed narrowly, +0.00045 [0.00004, 0.00087]. This is an oracle-noise instrument study using continuous readings, outside the binary response setting.

These are simulations. Next test misspecified latent rank or response missingness.

## R5 • 2026-12-12 • real replay implemented, fixtures only

R4 factors, design and temper are **estimator demo (synthetic)**. R5 uses
complete peer blocks from score_replay. No synthetic fallback. First four
comparisons need a positive 99.375% paired benchmark interval on Brier ALC
reduction against both comparator and empirical. Fewer than ten eligible
benchmarks is inconclusive. The shared-peer condition limits generalisation.

- `score_completion` tests whether residual rank-two structure improves on peer means.
- `score_active` tests whether D-optimal acquisition beats random for the identical predictor.
- `score_rasch` tests whether peer difficulty with a pooled Gaussian ability prior beats m=2 shrinkage.
- `score_integrate` tests posterior integration vs a grid mode under binary observations.
- `score_reliability` decomposes both Briers at budget 7. Fail if the adjusted lower
  bound on reliability reduction from m=2 vs empirical is nonpositive.

R6 can study sparse peer coverage. Keep the local response cache private.

## R6 • 2026-12-12 • local dependence and peer homophily

The CPU dry run fed `score_replay` a fake measurement-db-shaped tree (`MEASUREMENT_DB_LOCAL`,
random Rasch responses) and all eight score stages ran; no code change was needed here beyond
the local-tree switch.

Locked before any result (10 score slots, 99.5% benchmark intervals, must also beat empirical):

- `score_itemcf`: residual item-item collaborative filtering on top of the Rasch mode tests local
  item dependence beyond one latent trait (λ = 1, untuned).
- `score_peerweight`: a likelihood-weighted mixture of peers (20% flip noise, fixed) tests whether
  models that answered the acquired items like the target also answer the held-out items like it
  (model-family homophily), against uniform smoothed peer means.


## Study closed (2026-12-12)

The study ends here. Run `20261211-201417` is the only executed GPU run; run 3 was built, unit-tested,
dry-run on CPU and smoke-tested on a Kaggle T4, but never executed, because no GPU allocation was
available. Its pre-registered rules stay in `cluster/NEXT_RUN_PLAN.md` (physics repo) as a ready
protocol. What each run-3 experiment was expected to show, with the basis for each expectation, is in
[STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).
Those are expectations, not results. No result in this repo was produced without running it.

## After the study: a check of our own claims (2026-12-28)

Exact arithmetic and the old sweep only; still no real data. Files are in [results/](../results/README.md).

- **Corrected:** the README said "pooling, not items, drives the gain". The predictor pools nothing across models or
  benchmarks. More cells only make the average less noisy.
- **Qualified:** against the constant 0.5, one of the 9 settings (2 x 2, 160 items) has a paired 95% interval that includes zero.
- **New failure:** for hidden success rates above about 0.90 (or below 0.10) the empirical mean beats m = 2 shrinkage.
- **Prior strength:** m = 2 was never tuned. Between 0.15 and 0.85, m = 5 would be 0.003 better. For easy benchmarks
  (0.80 to 1.00), m = 0.5 would be better. The right value depends on the data, so we left m = 2.
