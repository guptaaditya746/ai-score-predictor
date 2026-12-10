"""Kedro wrapper for leave-one-out probability-baseline evaluation."""
from .evaluation import leave_one_out


def evaluate_observations(observations):
    return leave_one_out(observations)
