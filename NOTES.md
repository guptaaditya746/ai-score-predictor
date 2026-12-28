# Interview notes: AI Score Predictor

Short notes for revision. The [README](README.md) shows the project. This file explains it.
**All results are on synthetic (made-up) data.** Every number comes from a file in [results/](results/README.md).

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-including-the-failures) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. Testing an AI system on a full benchmark is slow and costly, so I ask: can a few answers predict its score?
2. The predictor sees 0 to 31 right/wrong answers and gives the chance that the next answer is right.
3. It uses a Beta-Binomial model, which starts at 50% and moves towards the data as answers arrive.
4. On synthetic data it beats the plain average in all 9 settings, and a constant 50% guess clearly in 8 of 9.
5. I never ran it on real benchmark data, and I can show where it loses: on systems that are almost always right.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["Right/wrong answers of<br/>one system on one benchmark"] --> B["Shuffle, split<br/>in two halves"]
    B --> C["Half 1: show the first<br/>0, 1, 3, 7, 15, 31 answers"]
    B --> D["Half 2: hidden"]
    C --> E["Predict one<br/>probability"]
    E --> F["Brier score<br/>on the hidden half"]
    D --> F
    F --> G["One number:<br/>area under the<br/>budget curve"]
```

The hidden half is never shown to the predictor. That is the whole leakage protection. Code: `budget_evaluation.py`.

## 3. Key ideas

### 3a. Beta-Binomial: count, but start with two imaginary answers

```mermaid
flowchart LR
    A["Prior<br/>1 right, 1 wrong<br/>(imaginary)"] --> C["Posterior<br/>1 + right,<br/>1 + wrong"]
    B["Data<br/>right and wrong<br/>answers"] --> C
    C --> D["Prediction<br/>(1 + right) / (2 + all)"]
    C --> E["95% range"]
```

![Belief after 0, 4 and 31 answers](docs/figures/beta_updates.png)

- **Binomial:** the number of right answers out of n, if each is right with the same hidden chance.
- **Beta:** a curve over that hidden chance. High means believable.
- **Why they fit together:** a Beta prior plus right/wrong data gives a Beta again. So "learning" is just adding to two counts. This is called a *conjugate* prior.
- **Example:** 3 of 4 right gives (1 + 3) / (2 + 4) = 67%, not 75%.

### 3b. Shrinkage: pull small samples towards the middle

```mermaid
flowchart LR
    A["Plain average<br/>of the answers"] --> C["Weighted mix"]
    B["Prior mean 50%"] --> C
    C --> D["Few answers:<br/>close to 50%"]
    C --> E["Many answers:<br/>close to the average"]
```

The weight of the data is n / (n + 2).

| Answers seen | Weight of the data | Weight of the prior |
|--:|--:|--:|
| 1 | 33% | 67% |
| 7 | 78% | 22% |
| 31 | 94% | 6% |

This adds a little **bias** (towards 50%) and removes a lot of **variance** (jumping around). With few answers that is a good trade.

### 3c. Prior strength: how many imaginary answers?

![Score for each prior strength](docs/figures/prior_strength.png)

- Our strength is 2 (called `M` in the code). It comes from the ProbityX entry. **I did not tune it.**
- For our synthetic data, 5 would be slightly better: 0.231 instead of 0.234.
- For easy benchmarks (80% to 100% right), 0.5 is best, and strength 2 is even worse than no prior: 0.131 against 0.130.
- **Lesson:** the best prior describes the data you expect. Tuning it on my own made-up data would only learn how I made the data.

### 3d. The 95% range

```mermaid
flowchart LR
    A["Beta curve"] --> B["Cut 2.5% off<br/>each side"]
    B --> C["95% range for the<br/>hidden success rate"]
    C --> D["Not a range for<br/>one single answer"]
```

- After 4 answers with 3 right, the range is 28% to 95%. Four answers say very little.
- **Is the range honest?** If all hidden rates are equally likely, it contains the truth 95% of the time for every budget. In our synthetic data (0.15 to 0.85) it is 95% to 100%, so a little too wide when there are few answers. This is exact arithmetic, see `interval_coverage.json`.
- It assumes the prior fits and the answers are independent. If questions come in groups, the real uncertainty is larger.

### 3e. Brier score: how wrong is a probability?

Brier = average of (prediction − outcome)². The outcome is 1 for right and 0 for wrong. Lower is better.

| You say | The answer is right | The answer is wrong |
|--:|--:|--:|
| 50% | 0.25 | 0.25 |
| 90% | 0.01 | 0.81 |
| 100% | 0.00 | **1.00** |

```mermaid
flowchart LR
    A["Expected Brier"] --> B["Unavoidable luck<br/>rate x (1 - rate)"]
    A --> C["Our error<br/>(prediction - rate)²"]
```

- **It rewards honesty:** you get the best expected score by saying what you really believe. This is called a *proper* score.
- **It has a floor.** Even with the hidden rate known, the average on our synthetic data is 0.209, not 0.
- That explains why the plain average is bad early: after one answer it says 0% or 100% and is often fully wrong.

### 3f. The budget curve and its area (ALC)

![The budget curve](docs/figures/budget_curve.png)

- **Budget** = how many answers we may see: 0, 1, 3, 7, 15 or 31.
- **ALC** (area under the learning curve) = the average height of the curve. The weights are 0.1, 0.2, 0.2, 0.2, 0.2, 0.1. The two ends count half, as in the trapezoid rule.
- The steps are even on a log scale: each budget is about twice the last one. So going from 1 to 3 answers counts as much as going from 15 to 31.
- **After one answer** the plain average has an expected Brier of 0.417, against 0.250 for our predictor. That point does most of the damage. By 31 answers they are almost equal: 0.215 each.

### 3g. Choosing which items to ask

```mermaid
flowchart LR
    A["Answers of 48<br/>other systems"] --> B["Find 2 hidden<br/>skills per item"]
    B --> C["Pick the item that<br/>tells us most"]
    C --> D["See the answer,<br/>predict the rest"]
```

- Random items may all test the same skill. **D-optimal design** picks items that cover different skills, so the estimate is less uncertain.
- In a made-up world with two skills it helped: 0.205 instead of 0.224. See section 4.
- It needs the answers of many other systems on the same items. The main predictor does not use this. Code: `design` in `refinement.py`.

### 3h. Item difficulty and a learned prior (built, never run on real data)

```mermaid
flowchart LR
    A["Same system on<br/>other benchmarks"] --> B["Better prior mean<br/>than 50%"]
    C["Other systems on<br/>the same item"] --> D["Item difficulty"]
    B --> E["One prediction<br/>per item"]
    D --> E
```

- The **learned prior** starts from how the system did on other benchmarks.
- The **item offset** moves the prediction up for easy items and down for hard ones. This is the idea of the **Rasch model**: chance = skill minus difficulty, passed through an S-curve.
- **Leave one benchmark out:** the tested benchmark must not influence the prior. A test checks this.

### 3i. Calibration (ECE)

```mermaid
flowchart LR
    A["All predictions<br/>near 70%"] --> B["How many were<br/>really right?"]
    B --> C["Gap = calibration<br/>error of this group"]
    C --> D["ECE: average gap<br/>over 10 groups"]
```

The evaluator also reports ECE, but I compare methods by Brier. ECE alone can be fooled: saying the overall average every time looks well calibrated and tells you nothing.

## 4. Results, including the failures

### Main result: 9 synthetic settings, 20 seeds each

![Paired differences with intervals](docs/figures/sweep_intervals.png)

| Models × benchmarks, items | Minus constant 0.5 (95% interval) | Minus empirical mean (95% interval) | Best of the three |
|---|---|---|--:|
| 2 × 2, 80 | −0.017 (−0.027 to −0.008) | −0.039 (−0.050 to −0.029) | 15 of 20 |
| 2 × 2, 160 | **−0.008 (−0.018 to +0.002)** | −0.050 (−0.058 to −0.043) | 13 of 20 |
| 2 × 2, 400 | −0.018 (−0.027 to −0.009) | −0.040 (−0.047 to −0.033) | 16 of 20 |
| 4 × 4, 80 | −0.016 (−0.021 to −0.012) | −0.043 (−0.047 to −0.040) | 19 of 20 |
| 4 × 4, 160 | −0.014 (−0.019 to −0.009) | −0.043 (−0.046 to −0.040) | 18 of 20 |
| 4 × 4, 400 | −0.014 (−0.017 to −0.010) | −0.044 (−0.048 to −0.041) | 18 of 20 |
| 8 × 4, 80 | −0.015 (−0.019 to −0.012) | −0.043 (−0.047 to −0.040) | 20 of 20 |
| 8 × 4, 160 | −0.013 (−0.016 to −0.010) | −0.045 (−0.047 to −0.042) | 19 of 20 |
| 8 × 4, 400 | −0.015 (−0.019 to −0.012) | −0.044 (−0.046 to −0.041) | 20 of 20 |

Negative means that Beta-Binomial is better. "Best of the three" counts seeds.

- **Clear against the plain average:** all 9 intervals are below zero, and it was better in all 180 runs.
- **Clear against constant 0.5 in 8 of 9.** For 2 × 2 with 160 items the interval includes zero, so that gain may be luck.
- **How big is it?** In exact arithmetic the constant gets 0.250, our predictor 0.234, and the best possible is 0.209. So it closes about 38% of the gap.
- **More models do not improve the predictor.** They only average out luck, so the intervals get shorter.
- **The nine settings are not nine kinds of world.** All draw hidden rates between 0.15 and 0.85. The next chart shows why this matters.

### Failure 1: shrinkage loses at the extremes

![Who wins depends on the hidden rate](docs/figures/where_it_wins.png)

| Hidden success rate | Best predictor |
|---|---|
| 35% to 65% | Constant 0.5 |
| 10.5% to 35%, and 65% to 89.5% | **Beta-Binomial** |
| Below 10.5% or above 89.5% | Empirical mean |

**Why:** if a system is right 97% of the time, pulling towards 50% is a pull in the wrong direction. The winner in our sweep depends partly on the range I chose for the made-up data.

### Failure 2: one of three extra ideas did not work

![Three extra ideas](docs/figures/item_choice.png)

| Idea (100 made-up benchmarks each) | Before | After | Gain (98.33% interval) | Verdict |
|---|--:|--:|---|---|
| Learn from similar systems (rank-two SVD) instead of the peer average | 0.2276 | 0.2239 | +0.0037 (−0.0051 to +0.0127) | **failed** |
| Ask informative items (D-optimal) instead of random ones | 0.2239 | 0.2054 | +0.0185 (+0.0124 to +0.0247) | helped |
| Average over uncertainty instead of one best guess | 0.2024 | 0.2020 | +0.0005 (+0.0000 to +0.0009) | tiny |

The interval is 98.33% and not 95%, because three ideas were tested. More tests mean more chances to be lucky. This is the Bonferroni correction.
The last idea was tested with continuous readings and known noise, not with right/wrong answers.

### Known-answer test of the real-data code

Before using code on real data, run it in a world where you know who should win. This made-up world has item difficulty and skills that carry over between benchmarks.

| Method (12 made-up benchmarks, 360 pairs) | Brier ALC |
|---|--:|
| Empirical mean | 0.280 |
| Constant 0.5 | 0.250 |
| Beta-Binomial | 0.238 |
| Learned prior | 0.226 |
| Learned prior + item offset | **0.177** |

The order is what the world implies, so the code works as planned. **It does not show that this happens on real data.** The last method also needs the answers of other systems on the same items, which the real task may not give.

### Mistakes I found and fixed

- **A wrong explanation.** The README once said "pooling drives the gain". The predictor uses only one system on one benchmark, so nothing is pooled. More cells only make the average less noisy.
- **One seed misled me.** On one small run Beta-Binomial lost, 0.2715 against 0.2500. Over 20 seeds it wins on average. Never judge from one seed.
- **Broken setup.** After a fresh clone, `kedro run` failed because an empty folder was missing, and the tests failed because some packages were not listed. CI now installs from zero and checks both.

## 5. Limits

- **Synthetic data only.** The replay on real data exists but was never run. Other participants report about 0.03 better than the empirical mean on real data. That is their number, not mine ([sources](docs/research/2026-12-12-score-prediction.md)).
- **My made-up data suits the method:** hidden rates lie evenly around 50%, exactly where the prior points.
- **One number for all items.** The main predictor ignores difficulty, so it cannot say which question will fail.
- **Items must be a random sample.** If the easy questions come first, the prediction is too high.
- **My evaluator is not the official one.** Do not compare these scores with a leaderboard.
- **The basic predictor is adapted** from [ProbityX](https://github.com/omuili/probityx-aims-2026) (MIT), see [NOTICE.md](NOTICE.md). The evaluation, the tests and the analysis are what this repo adds.

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What problem does this solve?**
<details><summary>Model answer</summary>

Running a full benchmark costs time and money. I want to know a system's success rate after only a few answers. The hard part is the start: with one or three answers the plain average jumps to 0% or 100%. So I need an estimate that is careful with little data and still follows the data later.

</details>

**2. Explain Beta-Binomial to someone without statistics.**
<details><summary>Model answer</summary>

I count right and wrong answers, but I start with one imaginary right and one imaginary wrong answer. Before any data I say 50%. After three right out of four, I say four out of six, so 67%. After many answers the two imaginary ones hardly matter.

</details>

**3. Why is a Beta prior convenient?**
<details><summary>Model answer</summary>

It is conjugate to the binomial. Beta(a, b) plus some right and wrong answers is again a Beta: Beta(a + right, b + wrong). So the update is two additions, with no training and no sampling. The mean gives the prediction and the quantiles give the 95% range.

</details>

**4. Why not just use the average?**
<details><summary>Model answer</summary>

It is unbiased, but it varies a lot with few answers. After one answer it says 0% or 100%. The Brier score punishes a confident mistake with 1.0. In our synthetic world its expected Brier after one answer is 0.417, worse than 0.250 for always saying 50%. From seven answers on it is better than 50%.

</details>

**5. When does shrinkage lose?**
<details><summary>Model answer</summary>

When the truth is far from the prior. I computed the expected score exactly for every hidden rate. Above about 90% or below about 10%, the plain average wins, because pulling towards 50% is wrong there. And between 35% and 65% the constant 0.5 wins, because it is already almost right. Shrinkage wins in between.

</details>

**6. How did you choose the prior strength?**
<details><summary>Model answer</summary>

I took 2 from the public entry that I adapted, and I did not tune it. I checked later: for my synthetic data about 5 is best, but the difference is only 0.003. For easy benchmarks 0.5 is best. With real data I would fit the mean and the strength on other benchmarks, never on the one I test. That code exists.

</details>

**7. Why the Brier score and not accuracy?**
<details><summary>Model answer</summary>

I predict a probability, not a yes or no. Accuracy treats 51% and 99% the same. Brier is a proper score, so the best strategy is to report what I really believe. It also has a clear reference: always saying 50% gives exactly 0.25.

</details>

**8. What is the ALC, and why the log scale?**
<details><summary>Model answer</summary>

It is the average height of the curve of Brier score against the number of answers. The budgets 0, 1, 3, 7, 15, 31 are evenly spaced on log2(n + 1), so each doubling of data counts the same. The two ends have weight 0.1 and the others 0.2, which is the trapezoid rule. It rewards being good early, not only at the end.

</details>

**9. How do you prevent leakage?**
<details><summary>Model answer</summary>

Each system-benchmark pair is split into two halves with a fixed seed. Answers are revealed only from the first half and scored only on the second. All predictors get the same split. In the real-data code, the prior and its strength come only from other benchmarks, and one test changes the held-out benchmark and checks that its prior does not move.

</details>

**10. How sure are you that it wins?**
<details><summary>Model answer</summary>

I ran 20 seeds for each of 9 settings and compared the methods on the same data, so I use paired intervals. Against the empirical mean all 9 are clearly better. Against the constant 0.5 it is 8 of 9; in one small setting the interval includes zero. And all of it is synthetic, so it says nothing yet about real systems.

</details>

**11. Why paired differences?**
<details><summary>Model answer</summary>

Some seeds draw difficult worlds for every method. If I compare two separate averages, that shared luck hides the difference. If I subtract the scores within each seed, most of the shared luck cancels, and the interval describes only the difference between the methods.

</details>

**12. What does the 95% range mean?**
<details><summary>Model answer</summary>

Given the flat prior and independent answers, the hidden success rate is inside with 95% probability. It is a credible interval. It is not about one single answer: that is always right or wrong. It is also not a guarantee. If the prior is wrong or the questions are related, the real coverage can be lower.

</details>

**13. How would you make it better?**
<details><summary>Model answer</summary>

First run the replay on real data. Then learn the prior from other benchmarks, so a strong system does not start at 50%. Then add item difficulty from other systems, if their answers are available. In my made-up test world this order improved the score from 0.238 to 0.226 to 0.177, but that world was built with exactly this structure.

</details>

**14. What is D-optimal selection?**
<details><summary>Model answer</summary>

Choose the next item that reduces uncertainty the most. Each item has a small feature vector learned from other systems. I pick the item with the largest information gain given those already chosen, one at a time. In a simulated world with two skills it improved the ALC by 0.0185. It relies on that structure being there, so I would test it on real data before trusting it.

</details>

**15. Why does 8 × 4 win in more seeds than 2 × 2?**
<details><summary>Model answer</summary>

Not because the predictor learns from more models. It uses one system on one benchmark. With 32 pairs instead of 4, the average over pairs is less noisy, so the true small advantage shows in almost every seed. I first explained this wrongly as pooling and corrected it when I read the code again.

</details>

**16. Why did you not use a neural network?**
<details><summary>Model answer</summary>

There are at most 31 yes/no answers per prediction and no features in the basic task. Two counts already contain all the information, if all items are alike. A bigger model only makes sense when it gets more information, such as question text or the answers of other systems.

</details>

**17. How is it tested?**
<details><summary>Model answer</summary>

Known answers and symmetry. The 95% range is checked against a formula I can solve by hand. The exact expected score is checked against simulation. Changing later answers must not change earlier predictions. One test compares the README table with the saved result file. CI runs lint, tests and the demo on Python 3.10 and 3.12.

</details>

**18. What if the answers of an AI system are not independent?**
<details><summary>Model answer</summary>

My method treats every answer as a separate coin flip. If questions come in groups, for example five about the same text, the answers inside a group are alike. Then ten answers carry less information than ten coin flips, and the estimate moves too fast away from 50 percent. A simple repair is a stronger pull to the middle. A better one counts groups instead of single answers. I have not tested either on real data.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Problem<br/>few answers,<br/>predict the score"] --> B["Hard part<br/>small samples<br/>are extreme"]
    B --> C["What I built<br/>predictor, evaluator,<br/>exact analysis"]
    C --> D["Result<br/>beats the average in<br/>9 of 9 synthetic settings"]
    D --> E["Honesty<br/>I know where it loses;<br/>no real data yet"]
```

**60-second pitch** (practise it, then use your own words)

> Testing an AI system on a full benchmark is expensive, so I asked how much a few answers can tell us. The problem is that small samples are extreme: after one wrong
> answer, the plain average says the system is never right. I used a Beta-Binomial model, which starts at fifty percent and moves with the data, and it also says how
> unsure it is. Then I built an evaluation that shows zero to thirty-one answers and scores the prediction on hidden ones. On synthetic data it beat the plain average in
> all nine settings. I also worked out exactly where it fails: for systems that are right more than about ninety percent of the time, the plain average is better. I have not
> run it on real benchmark data yet. The code for that is ready and tested in a made-up world, and it would be my next step.

**CV bullet points** (use only what you can explain)

- Built a Python tool that predicts an AI system's success rate from 0-31 graded answers with a Beta-Binomial model and 95% credible intervals, adapted from a public MIT-licensed entry.
- Designed a leakage-safe evaluation (hidden half, six budgets, Brier learning curve) and compared three predictors over 9 synthetic settings with 20 seeds each; the model beat the empirical mean in all 9.
- Derived the exact expected score per hidden success rate and showed where shrinkage loses (above about 90% or below about 10%).
- Set up a tested package with a 3-second demo and CI on two Python versions, including a test that the published table matches the saved results.

**Be ready for these follow-ups**
- *"So it does not work on real data?"* I do not know yet. I say so on the first page.
- *"What was your part?"* Say openly that you worked with an AI assistant and adapted the basic predictor. Then explain one decision and its reason.
- *"Which result surprised you?"* That a constant 50% beats the plain average on my made-up data (on real data, a participant reports 0.237 for the plain average, which is better than 0.25), and that shrinkage loses on very easy benchmarks.

## 8. Functions to explain line by line

| Function | File in `src/ai_score_predictor/` | Say this |
|---|---|---|
| `predict` | `predictor.py` | Count matching answers, add the two imaginary ones, divide |
| `empirical_mean` | `baselines.py` | The same without the prior; 0.5 if there is no data |
| `brier_score`, `area_under_learning_curve` | `metrics.py` | Mean squared error, then a weighted average over budgets |
| `evaluate_budgets` | `budget_evaluation.py` | Split in halves, reveal n answers, score the hidden half |
| `credible_interval` | `uncertainty.py` | Beta quantiles, found by halving the search range |
| `expected_brier` | `expected.py` | Add up all possible counts instead of simulating |
| `design` | `refinement.py` | Bonus question: greedy choice of informative items |
