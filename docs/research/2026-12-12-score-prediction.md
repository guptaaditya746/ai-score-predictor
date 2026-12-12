# Predicting benchmark success from few items

12 December 2026. Web research only. **Bottom line:** the competition's own public training set is the real test data we lack, and two participants already measured Beta-Binomial shrinkage on it. It beats the empirical mean there by about 0.03 Brier ALC. Further gains range from within-noise to about 0.035 when peer labels and an LLM rating are available. Winners are **UNVERIFIED**: the official page lists none.

## 1. Real item-level data

| Source | Licence | Size, models × items |
|---|---|---|
| [measurement-db](https://huggingface.co/datasets/aims-foundations/measurement-db) | Gated. CC BY-SA 4.0 for curation, upstream licence per benchmark | 249 benchmarks. Card: 740 GB, 571,921 observations; participants pin [5.35 GB, 151 usable benchmarks](https://github.com/Agnuxo1/AIMS-PAIEC-2026). Mismatch **UNVERIFIED** |
| [What AI Benchmarks Actually Measure](https://huggingface.co/datasets/madesai/what-ai-benchmarks-actually-measure) | CC BY 4.0 | 53 models × 56 benchmarks, 4.17 M rows, 757 MB |
| [fantastic-bugs](https://huggingface.co/datasets/stair-lab/fantastic-bugs) | MIT | 9 benchmarks, 79–91 models per matrix, 40.8 GB |
| [Open LLM Leaderboard v1 details](https://huggingface.co/open-llm-leaderboard-old) | **UNVERIFIED** | 7,059 datasets. Derived: [>5,000 LLMs × 28,632 items](https://arxiv.org/abs/2407.12844); [4,272 LLMs × 13,232 MMLU items](https://arxiv.org/pdf/2610.05613) |
| [LiveBench model_judgment](https://huggingface.co/datasets/livebench/model_judgment) | Not stated ([open question](https://huggingface.co/datasets/livebench/model_judgment/discussions/2)) | 93,624 rows, 93 models, 18 tasks |
| HELM responses | **UNVERIFIED** | Used as [22 benchmarks × 183 LMs](https://proceedings.mlr.press/v267/truong25c.html) |
| [Epoch AI hub](https://epoch.ai/benchmarks/use-this-data) | CC BY for Epoch's own data; external data keeps its licence | Score CSV; [per-question logs](https://epoch.ai/blog/benchmarking-hub-update) in a viewer. Bulk export **UNVERIFIED** |
| [tinyBenchmarks](https://github.com/felipemaiapolo/tinyBenchmarks), [metabench](https://huggingface.co/datasets/HCAI/metabench) | MIT code; metabench card states none | 100-item sets; 1,610 items. No per-model responses found |
| lm-eval-harness logs | Release **UNVERIFIED** | [102–103 models, 568,900 pairs](https://arxiv.org/pdf/2611.31261) on MGSM and Global MMLU |

## 2. Methods and reported error

- **IRT anchors.** tinyBenchmarks reaches about [2% average error with 100 curated items](https://arxiv.org/html/2402.14992v1). metabench keeps under 3% of items at [1.24% RMSE per benchmark](https://arxiv.org/abs/2407.12844).
- **Adaptive selection.** Fluid Benchmarking reports lower variance on MMLU with [fifty times fewer items](https://arxiv.org/abs/2509.11106); ATLAS reports [up to 90% item reduction](https://arxiv.org/pdf/2511.04689v2).
- **Difficulty from content.** [Amortized calibration](https://arxiv.org/abs/2503.13335) predicts item difficulty from the question text.
- **Matrix completion.** A [rank-2 ALS in logit space](https://arxiv.org/html/2606.24020v1) was the best predictor on an 84 × 133 score matrix.

All calibrate items on other models that took the same benchmark, mostly at 100 items or more. The competition allows 31 labels on an unseen benchmark, so these figures do not transfer directly (my inference, **UNVERIFIED**).

## 3. What the competition published

- **Rules.** Budgets 0, 1, 3, 7, 15, 31 with weights 0.1/0.2/0.2/0.2/0.2/0.1; private test data; no leaderboard or baseline scores on the [official page](https://competition.measurementdb.org/).
- **Baselines.** [paiec_baseline](https://github.com/aims-foundations/paiec_baseline): empirical mean (0.5 with no labels) and an LLM belief-state evaluator. No licence stated.
- **Beta-Binomial on real data.** Prior 0.5, strength 3: [0.206 versus 0.237 for the empirical mean](https://github.com/Agnuxo1/AIMS-PAIEC-2026), 13,200 pairs, better on 133 of 151 benchmarks. S2WISH attributes [33.7 of its 36.3 ×10⁻³ gain](https://github.com/Shashwat-srivastav/s2wish-paiec2026) to plain Beta-Binomial.
- **arXiv 2612.00540.** [ALC 0.194 against 0.229](https://arxiv.org/pdf/2612.00540) for a hierarchical mean on 13 held-out benchmarks. Without the item-level term 0.204; with no label corrections 0.221. The item term needs peers on the same items: with two subjects, 0.214 versus 0.227.
- **Others.** A [Beta prior with 301 prior means, concentration 2](https://arxiv.org/abs/2611.24159) reports 0.200 locally. A [hierarchical response model](https://github.com/doctawho42/PAIEC) beats a calibrated smoothed mean by about 0.010 on public runs and loses by 0.0015 where that mean was tuned; its item-side signals mostly failed to transfer. An [LM reading the system's name](https://arxiv.org/abs/2611.40090) is worth four to eight graded answers before the first label.
- **Noise.** One formative run has an [sd of 0.02–0.04](https://github.com/doctawho42/PAIEC). All scores above are team-reported.
- **Not read.** github.com/maharshi95/paiec (fetch limit).

## 4. Most likely to beat Beta-Binomial

A **hierarchical logit model**: a prior mean learned from training benchmarks instead of 0.5, plus a Rasch-style item offset pooled from other subjects' labels on the same item. Two independent entries measure a gain over shrinkage for it; S2WISH found its refinements within noise. The gain is conditional: whether the platform exposes peer labels is [unverified by a participant](https://github.com/Agnuxo1/AIMS-PAIEC-2026), and without them only the prior helps.

**CPU-only test plan.** Hold out whole benchmarks, replay the six budgets, score Brier ALC per pair, bootstrap by benchmark. Published entries run in [NumPy on a laptop, 12 minutes to 3 hours](https://github.com/doctawho42/PAIEC).

## Ranked experiments

Effects come from the cited entries, not our code. CPU hours are my estimates, **UNVERIFIED**. None needs an H100.

1. **Replay our predictor on measurement-db.** Leave-one-benchmark-out against constant 0.5 and the empirical mean. Expect about −0.03 ALC versus the empirical mean. 1–3 CPU h. Data: measurement-db (gated, CC BY-SA 4.0 plus upstream). Code: ours.
2. **Learn the prior.** Fit prior mean and strength on training benchmarks, per subject where known. Expect −0.002 to −0.010. Under 1 CPU h. Same data; reference code [S2WISH, MIT](https://github.com/Shashwat-srivastav/s2wish-paiec2026).
3. **Add pooled item difficulty.** One logistic offset per item from peers' labels. Expect about −0.010 ALC and −0.03 at budget 31 with many subjects, near zero with two. 1–3 CPU h. Reference code [HettyPatel](https://github.com/HettyPatel/NeurIPS-Predictive-AI), no licence stated, so reimplement.
4. **Check transfer on an independent matrix.** Repeat 1–3 on the 53 × 56 dataset (CC BY 4.0, 757 MB). No gain expected; it tests whether the method ranking holds outside competition data. Under 1 CPU h.
5. **LLM difficulty rating for budget 0.** Expect −0.024 at budget 0, mostly from knowledge benchmarks. 0 GPU h; about [$6 for 18,000 API calls](https://github.com/HettyPatel/NeurIPS-Predictive-AI). Cached ratings there carry no stated licence.
