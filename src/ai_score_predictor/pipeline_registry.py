"""Register the project pipelines."""
from kedro.pipeline import Pipeline, node
from .stages import prepare_observations, predict_probability, make_report


def register_pipelines():
    workflow = Pipeline([
        node(prepare_observations, "params:example", "prepared_data", name="prepare"),
        node(predict_probability, "prepared_data", "probability", name="predict"),
        node(make_report, "probability", "report", name="report"),
    ])
    return {"__default__": workflow, "prediction": workflow}
