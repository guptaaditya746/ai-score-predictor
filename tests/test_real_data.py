"""CPU checks for the leave-one-benchmark-out replay, on a known-answer IRT world."""
import numpy as np
import pyarrow as pa
import pytest

from ai_score_predictor import real_data as rd
from ai_score_predictor.synthetic_irt import irt_rows


def test_brier_constant_matches_direct():
    y = np.array([1, 0, 1, 1, 0], dtype=float)
    for p in (0.0, 0.3, 0.5, 0.9):
        assert abs(rd.brier_constant(p, y.mean()) - np.mean((p - y) ** 2)) < 1e-12


def test_column_discovery_and_binary_check():
    t = pa.table({"model_name": ["a", "a", "b"], "question_id": [1, 2, 1], "score": [1.0, 0.0, 1.0]})
    rows, note = rd.table_to_records(t, "x")
    assert len(rows) == 3 and note == "model_name/question_id/score"
    t = pa.table({"model": ["a", "b"], "item_id": [1, 1], "score": [0.3, 0.7]})
    rows, note = rd.table_to_records(t, "x")
    assert rows == [] and "not binary" in note
    t = pa.table({"who": ["a"], "what": [1], "ok": [1]})
    assert rd.table_to_records(t, "x")[0] == []
    assert len(rd.table_to_records(t, "x", columns=["who", "what", "ok"])[0]) == 1


def test_priors_leave_benchmarks_out_exactly():
    pairs = [{"subject": "s", "benchmark": b, "all_mean": v} for b, v in (("A", 0.2), ("B", 0.6), ("C", 1.0))]
    pairs += [{"subject": "t", "benchmark": "A", "all_mean": 0.4}]
    pr = rd.Priors(pairs)
    g = pr.global_mean(("A",))
    assert abs(g - 0.8) < 1e-12
    assert abs(pr.mean("s", ("A",), shrink=0) - 0.8) < 1e-12
    assert abs(pr.mean("s", ("A", "B"), shrink=0) - 1.0) < 1e-12
    assert abs(pr.mean("t", ("A",)) - g) < 1e-12  # unseen subject falls back to the global mean


def test_held_out_benchmark_never_changes_its_own_prior():
    rows = irt_rows(subjects=8, benchmarks=4, items=70, seed=3)
    pairs = rd.build_pairs(rows)
    pr = rd.Priors(pairs)
    before = pr.mean("m0", ("bench00",))
    for p in pairs:
        if p["benchmark"] == "bench00":
            p["all_mean"] = 1.0 - p["all_mean"]
    assert abs(rd.Priors(pairs).mean("m0", ("bench00",)) - before) < 1e-12


def test_replay_ranks_methods_as_the_world_implies(tmp_path):
    summary = rd.run(tmp_path, rows=irt_rows(subjects=30, benchmarks=10, items=80, seed=1))
    m = summary["methods"]
    assert summary["benchmarks"] == 10 and summary["pairs"] == 300
    # with skill shared across benchmarks and difficulty shared across subjects:
    assert m["beta_binomial_m2"]["alc_brier"] < m["empirical_mean"]["alc_brier"]
    assert m["learned_prior"]["alc_brier"] < m["beta_binomial_m2"]["alc_brier"]
    assert m["item_offset"]["alc_brier"] < m["learned_prior"]["alc_brier"]
    assert m["item_offset"]["counts"]
    assert (tmp_path / "replay.json").exists()


def test_no_shared_structure_gives_no_item_gain(tmp_path):
    rows = irt_rows(subjects=20, benchmarks=8, items=80, seed=2, skill_sd=0.0, item_sd=0.0)
    m = rd.run(tmp_path, rows=rows)["methods"]
    assert m["item_offset"]["alc_brier"] > m["learned_prior"]["alc_brier"] - 0.003
