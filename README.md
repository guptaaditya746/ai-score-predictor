# AI Score Predictor

## The problem

Testing an AI on thousands of questions can take a lot of time and money. Can we predict whether it will answer a new question correctly after seeing only a few of its previous results?

The Predictive AI Evaluation Competition asks participants to estimate the chance that an AI system answers a particular task correctly. Predictors use information about the system and task, and can learn from a limited number of revealed results.

## Example

Imagine an AI answered seven out of ten biology questions correctly. Given what we know about the model and a new question, how likely is it to answer that question correctly? A useful predictor gives a probability, such as 70%, rather than pretending certainty.

## Baseline

This Kedro project includes a Beta-Binomial probability predictor and a leave-one-out scoring flow. The prior pulls estimates based on very few answers toward 50%, reducing overconfidence. A synthetic example is provided so the flow has an understandable starting point.

This is a learning baseline. It is not a full reproduction of the competition's online evaluation protocol.

## Published participant solution and sources

The [ProbityX submission](https://github.com/omuili/probityx-aims-2026) describes the Beta-Binomial approach. Its public repository uses the MIT License; the adapted predictor retains its source and license notice.

- [Official competition](https://competition.measurementdb.org/)
- [Official baseline predictors](https://github.com/aims-foundations/paiec_baseline)

## Run

Install the Kedro project, then run `kedro run` for the one-row example or `kedro run --pipeline=baseline_evaluation` for the synthetic leave-one-out example. Read [implementation details](docs/implementation.md) before substituting official data.
