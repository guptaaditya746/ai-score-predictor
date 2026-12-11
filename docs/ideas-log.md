# Ideas log (Predictive AI Evaluation)

This repo is the baseline. Ideas go here; improved models should live in a separate
comparison so the baseline stays a baseline.

## Tried: worked
| Idea | Result | Note |
| --- | --- | --- |
| Beta-Binomial with a prior | Beats the unsmoothed empirical mean on synthetic data | Synthetic only. |

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Beta-Binomial vs constant 0.5 | Did not win on one tiny synthetic run (0.2715 vs 0.2500) | 4 pairs, success rates in 0.15-0.85: a coin flip is a strong guess there. A 3-seed sweep was mixed. Says nothing about real systems. |

## To try
- Hierarchical Rasch-style shrinkage plus an LLM item-difficulty estimate
  (reported by one participant repo to beat Beta-Binomial locally; verify the source first).
- A separate cold-start model for budget 0, blended toward observed labels at larger budgets.
- Calibration (isotonic/Platt) checked per budget, since the score is Brier.
- Report every budget (0, 1, 3, 7, 15, 31) separately, not just the combined score.
