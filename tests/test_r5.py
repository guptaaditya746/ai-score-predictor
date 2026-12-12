import numpy as np
import pytest
from ai_score_predictor.r5 import cache_pairs, murphy, rasch, study, target
from ai_score_predictor.real_data import build_pairs
from ai_score_predictor.synthetic_irt import irt_rows


def test_murphy_identity():
    p = np.array([0.2, 0.2, 0.3, 0.4, 0.4])
    y = np.array([0, 1, 1, 0, 1])
    rel, res, unc, brier = murphy(p, y)
    assert np.isclose(rel - res + unc, brier)


def test_cache_no_self(tmp_path):
    pairs = build_pairs(irt_rows(subjects=5, benchmarks=1, items=128))
    path = tmp_path / "a.npz"
    cache_pairs(pairs, path)
    with np.load(path) as cache:
        assert len(cache.files) == 5
        a = cache["0_0"]
        assert a.shape == (5, 128)
        assert not any(np.array_equal(a[0], x) for x in a[1:])


def test_rasch_symmetry_and_prefix():
    mode, integrated = rasch(np.full(128, 0.5), np.ones(64))
    assert np.allclose(integrated[0], 0.5) and np.all(mode[-1] > 0.5)
    assert np.allclose(
        integrated[:5],
        rasch(np.full(128, 0.5), np.r_[np.ones(15), np.zeros(49)])[1][:5],
    )


@pytest.mark.parametrize(
    "kind", ["active", "completion", "rasch", "integrate", "reliability"]
)
def test_real_protocol_fixture(kind, tmp_path):
    path = tmp_path / "ai-score-predictor" / "real"
    path.mkdir(parents=True)
    cache_pairs(
        build_pairs(irt_rows(subjects=6, benchmarks=10, items=130)),
        path / "r5_pairs.npz",
    )
    r = study(kind, tmp_path)
    assert r["pairs"].shape == (10, 2) and np.isfinite(r["pairs"]).all()


def test_acquisition_labels_do_not_leak():
    a = np.random.default_rng(746).integers(2, size=(8, 128))
    b = a.copy()
    b[0, :64] = 1 - b[0, :64]
    for kind in ("active", "completion", "rasch", "integrate"):
        np.testing.assert_allclose(target(kind, a)[0], target(kind, b)[0])
