"""The saved numbers must come from this code, and the README must match the saved numbers."""
import json
import os
import pathlib
import subprocess
import sys

import demo
import pytest

from ai_score_predictor.budget_evaluation import compare_predictors
from ai_score_predictor.synthetic import make_synthetic_rows

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_saved_sweep_is_reproduced():
    cell = json.loads((ROOT / "results" / "sweep.json").read_text())[0]
    rows = make_synthetic_rows(models=2, benchmarks=2, items=80, seed=1)
    scored = compare_predictors(rows, demo.PREDICTORS, seed=1, min_items=80)
    for name, result in scored.items():
        assert result["mean_alc_brier"] == pytest.approx(cell["per_seed_alc_brier"][name][1])


def test_readme_table_matches_saved_sweep():
    readme = (ROOT / "README.md").read_text()
    sweep = json.loads((ROOT / "results" / "sweep.json").read_text())
    for models, benchmarks in ((2, 2), (4, 4), (8, 4)):
        cells = [c for c in sweep if (c["models"], c["benchmarks"]) == (models, benchmarks)]
        line = next(x for x in readme.splitlines() if x.startswith(f"| {models} × {benchmarks} |"))
        for name in ("empirical_mean", "beta_binomial"):
            values = [c["mean_alc_brier"][name] for c in cells]
            assert f"{min(values):.3f}–{max(values):.3f}" in line
        wins = [c["wins"]["beta_binomial"] for c in cells]
        assert f"{min(wins)}–{max(wins)} of 20" in line


def test_demo_matches_saved_output():
    saved = json.loads((ROOT / "results" / "demo" / "demo.json").read_text())
    fresh = demo.one_system()
    assert fresh["shown"] == saved["one_system"]["shown"]
    for budget in (0, 1, 3, 7, 15, 31):
        for key in ("beta_binomial", "low", "high"):
            assert fresh["steps"][budget][key] == pytest.approx(saved["one_system"]["steps"][budget][key])


def test_kedro_runs_from_a_fresh_clone_without_editing_files():
    """conf/local was missing, so every kedro command failed; telemetry also edited pyproject.toml."""
    before = (ROOT / "pyproject.toml").read_bytes()
    env = {k: v for k, v in os.environ.items() if k not in ("DO_NOT_TRACK", "KEDRO_DISABLE_TELEMETRY")}
    done = subprocess.run([sys.executable, "-m", "kedro", "run", "--pipeline=budget_comparison"], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (ROOT / "pyproject.toml").read_bytes() == before
