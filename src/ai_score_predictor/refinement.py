"""Original synthetic response experiments. Classical SVD, ridge and D-optimal design.
No measurement-db data. Oracle noise variance in the logit experiment.
"""

import numpy as np

BUDGETS = [0, 1, 3, 7, 15, 31]
WEIGHTS = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1]


def logistic(x):
    return 1 / (1 + np.exp(-x))


def design(features):
    """Maximise the determinant gain of a ridge information matrix."""
    available = np.ones(64, dtype=bool)
    inv = np.eye(2)
    order = []
    for _ in range(31):
        gain = ((features[:64] @ inv) * features[:64]).sum(1)
        idx = np.argmax(np.where(available, gain, -np.inf))
        available[idx] = False
        order.append(idx)
        v = inv @ features[idx]
        inv -= np.outer(v, v) / (1 + gain[idx])
    return np.array(order)


def predict(peers, observed, order):
    """Only acquisition outcomes enter the fit. Return six test probability vectors."""
    mean = (peers.sum(0) + 1) / (len(peers) + 2)
    _, _, vt = np.linalg.svd(peers - peers.mean(0), full_matrices=False)
    features = vt[:2].T * np.sqrt(peers.shape[1])
    if order is None:
        order = design(features)
    predictions = []
    for k in BUDGETS:
        idx = order[:k]
        x = features[idx]
        beta = np.linalg.solve(x.T @ x + np.eye(2), x.T @ (observed[idx] - mean[idx]))
        predictions.append(np.clip(mean[64:] + features[64:] @ beta, 0, 1))
    return np.array(predictions)


def benchmark(kind, rng):
    if kind == "temper":
        # N(0,1) ability, k independent N(ability,4) instrument readings.
        skill = rng.normal()
        difficulty = rng.normal(size=64)
        truth = rng.random(64) < logistic(skill - difficulty)
        readings = rng.normal(skill, 2, 31)
        var = 4 / (4 + np.array(BUDGETS))
        mu = np.array([readings[:k].sum() / (4 + k) for k in BUDGETS])
        logits = mu[:, None] - difficulty
        nodes, w = np.polynomial.hermite.hermgauss(20)
        integrated = (
            logistic(logits[:, :, None] + np.sqrt(2 * var[:, None, None]) * nodes)
            @ w
            / np.sqrt(np.pi)
        )
        arms = [logistic(logits), integrated]
    else:
        logits = rng.normal(size=(49, 2)) @ rng.normal(size=(2, 128)) - rng.normal(
            size=128
        )
        y = rng.random(logits.shape) < logistic(logits)
        peers, observed, truth = y[:-1], y[-1, :64], y[-1, 64:]
        random_fit = predict(peers, observed, rng.permutation(64))
        base = (peers[:, 64:].sum(0) + 1) / 50
        arms = (
            [np.broadcast_to(base, random_fit.shape), random_fit]
            if kind == "factors"
            else [random_fit, predict(peers, observed, None)]
        )
    return ((np.array(arms) - truth) ** 2).mean(-1).T


def study(kind, **_):
    names = {
        "factors": ["Peer mean", "Rank two"],
        "design": ["Random", "D-optimal"],
        "temper": ["Plug-in", "Integrated"],
    }
    rng = np.random.default_rng(746)
    curves = np.stack([benchmark(kind, rng) for _ in range(100)])
    return {
        "names": names[kind],
        "metric": "Brier ALC",
        "unit": "synthetic benchmarks",
        "direction": -1,
        "pairs": np.average(curves, axis=1, weights=WEIGHTS),
        "curves": curves,
        "budgets": BUDGETS,
        "context": "Synthetic • Gaussian ability readings, known noise variance"
        if kind == "temper"
        else "Synthetic • 48 peers • 2 latent traits • 64 held-out items",
    }
