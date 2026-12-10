"""Comparison predictors with the same `predict(input, labeled) -> float` interface.

`empirical_mean` follows the behaviour the official baseline repository documents:
the plain success rate among acquired labels for the same subject and benchmark, and
0.5 when there are none. It is not smoothed, so one failure gives exactly 0.
"""


def constant_half(input, labeled=None):
    return 0.5


def empirical_mean(input, labeled=None):
    subject, item = input
    benchmark = item.get("benchmark_id")
    successes = count = 0
    for (observed_subject, observed_item), label in (labeled or []):
        if observed_subject != subject or observed_item.get("benchmark_id") != benchmark:
            continue
        successes += int(label)
        count += 1
    return successes / count if count else 0.5
