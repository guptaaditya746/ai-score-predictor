# Adaptive evaluation — working manuscript

## Abstract

A carefully chosen small evaluation subset can estimate larger benchmark scores. Selection must be separated from hidden responses. We propose a paired study of uncertainty-based selection against uniform item selection. The primary question is whether the change improves Brier ALC on unseen groups.

## Methods

Fit item statistics on training systems only. Hold out entire model families and compare against a fixed difficulty-balanced panel. The proposed search varies exploration fraction over 0.1, 0.25, 0.5. We select the best mean development gain, resolving ties by the listed order. Each model family contributes equally to the exploratory estimate.

Compute the existing area over budget-specific squared probability errors. Use paired item pools and include budget zero.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| Brier ALC | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

An adaptive policy can leak hidden labels through its acquisition rule. Replay each reveal in chronological order. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[tinyBenchmarks](https://arxiv.org/abs/2402.14992)
