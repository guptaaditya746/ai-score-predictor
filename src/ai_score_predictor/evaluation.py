"""Offline leave-one-out evaluation for the Beta-Binomial baseline."""
from .metrics import probability_report
from .predictor import predict


def leave_one_out(records):
    """Predict each recorded outcome from the other rows in its model/benchmark group.

    This is an educational offline check, not the competition's online evaluation
    protocol. Each input record needs model_id, benchmark_id, and binary correct.
    """
    rows = list(records)
    if len(rows) < 2:
        raise ValueError("At least two labeled rows are required")
    probabilities, outcomes, predictions = [], [], []
    for index, row in enumerate(rows):
        if "model_id" not in row or "benchmark_id" not in row:
            raise ValueError("Every row needs model_id and benchmark_id")
        label = row.get("correct")
        if label not in (0, 1, False, True):
            raise ValueError("correct must be a binary label")
        subject = {"name": str(row["model_id"])}
        item = {"benchmark_id": str(row["benchmark_id"])}
        labeled = []
        for other_index, other in enumerate(rows):
            if other_index == index:
                continue
            if (str(other["model_id"]) == subject["name"]
                    and str(other["benchmark_id"]) == item["benchmark_id"]):
                labeled.append(([subject, item], int(other["correct"])))
        probability = predict([subject, item], labeled)
        probabilities.append(probability)
        outcomes.append(int(label))
        predictions.append({
            "row_index": index,
            "model_id": subject["name"],
            "benchmark_id": item["benchmark_id"],
            "probability_correct": probability,
            "observed_correct": int(label),
        })
    return {
        "metrics": probability_report(probabilities, outcomes),
        "predictions": predictions,
        "protocol": "leave-one-out within model and benchmark; offline example only",
    }
