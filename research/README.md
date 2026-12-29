# Adaptive evaluation

**Can adaptive item choice improve limited-budget predictions?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

A carefully chosen small evaluation subset can estimate larger benchmark scores. Selection must be separated from hidden responses. [Read the reference](https://arxiv.org/abs/2402.14992)

Start with [the existing project entry point](../scripts/replay_real.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | uniform item selection |
| Candidate | uncertainty-based selection |
| Outcome | Brier ALC (lower is better) |
| Independent unit | model family |
| Development grid | exploration fraction · 0.1, 0.25, 0.5 |

Fit item statistics on training systems only. Hold out entire model families and compare against a fixed difficulty-balanced panel.

**Source fields.** model family, benchmark, item ID, reveal order, probability, target and budget. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Compute the existing area over budget-specific squared probability errors. Use paired item pools and include budget zero.

**What could produce a misleading win?** An adaptive policy can leak hidden labels through its acquisition rule. Replay each reveal in chronological order.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
