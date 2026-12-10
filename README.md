# AI Score Predictor

## The problem

Testing an AI on thousands of questions can take a lot of time and money. Can we predict whether it will answer a new question correctly after seeing only a few of its previous results?

The Predictive AI Evaluation Competition asks participants to estimate the chance that an AI system answers a particular task correctly. Predictors use information about the system and task, and can learn from a limited number of revealed results.

## Example

Imagine an AI answered seven out of ten biology questions correctly. Given what we know about the model and a new question, how likely is it to answer that question correctly? A useful predictor gives a probability, such as 70%, rather than pretending certainty.

## Published participant solution

[ProbityX submission](https://github.com/omuili/probityx-aims-2026) uses a statistical approach called Beta-Binomial shrinkage. Its final ranking is not verified.

## Sources

- [Official competition](https://competition.measurementdb.org/)
- [Official baseline predictors](https://github.com/aims-foundations/paiec_baseline)

## Status

An initial learning baseline is included. See [implementation details](docs/implementation.md) for what it does and what remains unfinished.
