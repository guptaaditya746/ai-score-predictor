"""Readable stages for a small evaluation example."""
from .predictor import predict


def prepare_observations(data):
    subject = {"name": data["model"]}
    item = {"benchmark_id": data["benchmark"]}
    labeled = [([subject, item], outcome) for outcome in data["outcomes"]]
    return {"input": [subject, item], "labeled": labeled}


def predict_probability(prepared):
    return predict(prepared["input"], prepared["labeled"])


def make_report(probability):
    return {"probability": probability, "percentage": round(probability * 100, 1)}
