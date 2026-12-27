"""R6: item-item residual CF and the mixture-of-peers predictor on peer blocks."""
import sys

import numpy as np
import pytest

from ai_score_predictor import r6
from ai_score_predictor.r5 import rasch


def _block(rng, peers=24, clusters=False):
    """Row 0 = target, then peers; 64 acquisition + 64 evaluation items."""
    ability = rng.normal(0, 1, peers + 1)
    difficulty = rng.normal(0, 1, 128)
    logits = ability[:, None] - difficulty[None, :]
    if clusters:  # two model families with opposite item-specific skills
        skill = rng.normal(0, 2.5, 128)
        family = np.r_[1, rng.integers(0, 2, peers)] * 2 - 1
        logits = logits + family[:, None] * skill[None, :]
    return (rng.random(logits.shape) < 1 / (1 + np.exp(-logits))).astype(np.uint8)


def test_phi_basic():
    peers = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0]], float)
    c = r6.phi(peers)
    assert c[0, 1] == pytest.approx(1.0) and c.shape == (3, 3)
    assert np.isfinite(r6.phi(np.ones((4, 3)))).all()


def test_itemcf_reduces_to_rasch_without_correlation(monkeypatch):
    rng = np.random.default_rng(0)
    block = _block(rng).astype(float)
    peers, observed = block[1:], block[0, :64]
    rate = (peers.sum(0) + 1) / (len(peers) + 2)
    monkeypatch.setattr(r6, "phi", lambda x: np.zeros((x.shape[1], x.shape[1])))
    mode, adjusted = r6.itemcf(peers, observed, rate)
    assert np.allclose(mode, rasch(rate, observed)[0])
    assert np.allclose(mode, adjusted)


def test_peerweight_finds_family():
    rng = np.random.default_rng(3)
    gains = []
    for _ in range(20):
        block = _block(rng, clusters=True)
        b = r6.target("peerweight", block)
        gains.append(b[-1, 0] - b[-1, 1])  # at 31 acquisitions: uniform minus mixture
    assert np.mean(gains) > 0


def test_peerweight_budget_zero_is_shrunk_uniform():
    rng = np.random.default_rng(4)
    block = _block(rng).astype(float)
    uniform, mixture = r6.peerweight(block[1:], block[0, :64])
    raw = block[1:, 64:].mean(0)
    assert np.allclose(mixture[0], (1 - r6.EPS) * raw + r6.EPS * (1 - raw))
    assert uniform.shape == mixture.shape == (6, 64)


@pytest.mark.parametrize("kind", ["itemcf", "peerweight"])
def test_study_from_cache(tmp_path, kind):
    rng = np.random.default_rng(5)
    folder = tmp_path / "ai-score-predictor" / "real"
    folder.mkdir(parents=True)
    np.savez(folder / "r5_pairs.npz", **{f"{b}_{t}": _block(rng) for b in range(11) for t in range(2)})
    spec = r6.study(kind, tmp_path)
    assert spec["pairs"].shape == (11, 2) and spec["curves"].shape == (11, 6, 2)
    assert np.isfinite(spec["pairs"]).all() and len(spec["empirical"]) == 11
    with pytest.raises(ValueError):
        r6.study("other", tmp_path)


def test_local_measurement_db_tree(tmp_path, monkeypatch):
    """The dry-run switch reads a local tree with the same layout instead of the gated download."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_score_predictor import real_data

    folder = tmp_path / "bench_a" / "formatted_tables"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"subject_id": ["s1", "s1", "s2"], "item_id": ["i1", "i2", "i1"], "correct": [1, 0, 1]}),
                   folder / "responses.parquet")
    monkeypatch.setenv("MEASUREMENT_DB_LOCAL", str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # a local tree must not need the download library
    rows, notes = real_data.load_measurement_db()
    assert len(rows) == 3 and notes["bench_a"]["columns"] == "subject_id/item_id/correct"
