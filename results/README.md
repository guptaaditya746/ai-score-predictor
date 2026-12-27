# Results

Every number in `README.md` and `NOTES.md` comes from a file here. **All of it is synthetic or exact arithmetic.
No file describes a real AI system**, and no third-party questions, answers or data are included.

| File | What it holds | Rebuild with |
|---|---|---|
| `sweep.json` | The main result: 9 settings, 20 seeds each, 3 predictors | `python scripts/sweep.py --out results/sweep.json` (15 s) |
| `sweep_intervals.json` | Paired differences and 95% intervals from `sweep.json` | `python scripts/make_results.py` (4 s) |
| `expected_by_budget.json` | Exact expected Brier per number of answers | same |
| `where_it_wins.json` | Exact expected score per hidden success rate | same |
| `prior_strength.json` | Exact expected score per prior strength | same |
| `interval_coverage.json` | How often the 95% range contains the hidden rate | same |
| `item_choice.json` | Three extra ideas, 100 simulated benchmarks each | same |
| `known_answer_replay.json` | The real-data replay code, run on a made-up world | same |
| `demo/` | Output of the demo | `python scripts/demo.py --out results/demo` (3 s) |

**Origin.** `sweep.json` was regenerated on 28 December 2026. Its averages and win counts are identical to the original log
of run `20261211-201417` in [physics-through-ai-eyes](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/runs/20261211-201417/score_sweep.log).
`item_choice.json` repeats refinement R4 of 12 December 2026 and gives the same numbers as `docs/ideas-log.md`.
The other files were first made on 28 December 2026, after the study was closed.
