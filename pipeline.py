"""A small Kedro pipeline for the probability predictor.

Install: pip install kedro
Run: python pipeline.py

This in-memory example uses synthetic data. It is not a competition result.
The prediction method is adapted from ProbityX, with license notice in predictor.py.
"""
from kedro.io import DataCatalog, MemoryDataset
from kedro.pipeline import Pipeline, node
from kedro.runner import SequentialRunner
from predictor import predict


def prepare_observations(data):
    """Convert simple success/failure labels into the predictor input format."""
    subject = {"name": data["model"]}
    item = {"benchmark_id": data["benchmark"]}
    history = [([subject, item], label) for label in data["outcomes"]]
    return {"input": [subject, item], "labeled": history}


def predict_probability(prepared):
    """Calculate an estimated chance of a correct answer."""
    return predict(prepared["input"], prepared["labeled"])


def make_report(probability):
    return {"probability": probability, "percentage": round(probability * 100, 1)}


def create_pipeline():
    return Pipeline([
        node(prepare_observations, "example_data", "prepared_data", name="prepare"),
        node(predict_probability, "prepared_data", "probability", name="predict"),
        node(make_report, "probability", "report", name="report"),
    ])


if __name__ == "__main__":
    data = {"model": "example-model", "benchmark": "biology", "outcomes": [1, 1, 0, 1]}
    catalog = DataCatalog({"example_data": MemoryDataset(data=data)})
    results = SequentialRunner().run(create_pipeline(), catalog)
    print(results["report"])
