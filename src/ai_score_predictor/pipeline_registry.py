"""Register the example prediction and leave-one-out evaluation pipelines."""
from kedro.pipeline import Pipeline, node
from .stages import prepare_observations, predict_probability, make_report
from .evaluation_stage import evaluate_observations


def register_pipelines():
    example = Pipeline([
        node(prepare_observations, "params:example", "prepared_data", name="prepare"),
        node(predict_probability, "prepared_data", "probability", name="predict"),
        node(make_report, "probability", "report", name="report"),
    ])
    baseline_evaluation = Pipeline([
        node(evaluate_observations, "params:observations", "evaluation", name="leave_one_out"),
    ])
    return {
        "__default__": example,
        "prediction": example,
        "baseline_evaluation": baseline_evaluation,
    }
