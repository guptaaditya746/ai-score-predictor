import numpy as np
from ai_score_predictor.refinement import benchmark, design, predict, study


def test_design_diversifies():
    x = np.zeros((128, 2))
    x[:5, 0] = 2
    x[5:, 1] = 1.9
    idx = design(x)
    assert len(set(idx)) == 31 and max(idx) < 64
    assert idx[0] < 5 <= idx[1]


def test_prefix_only():
    peers = np.random.default_rng(42).integers(2, size=(48, 128))
    a = predict(peers, np.zeros(64), np.arange(64))
    b = predict(peers, np.r_[np.zeros(15), np.ones(49)], np.arange(64))
    np.testing.assert_allclose(a[:5], b[:5])
    np.testing.assert_allclose(a[0], (peers.sum(0)[64:] + 1) / 50)
    assert np.all((b >= 0) & (b <= 1))


def test_temper_reproducible():
    a, b = [benchmark("temper", np.random.default_rng(7)) for _ in range(2)]
    np.testing.assert_allclose(a, b)
    assert a.shape == (6, 2) and np.any(a[:, 0] != a[:, 1])


def test_alc_weights():
    r = study("factors")
    np.testing.assert_allclose(
        r["pairs"], np.average(r["curves"], axis=1, weights=[1, 2, 2, 2, 2, 1])
    )
