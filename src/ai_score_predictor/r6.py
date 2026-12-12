"""R6 peer-structure tests on the runtime measurement-db peer blocks (CC BY-SA 4.0 curation,
upstream terms per benchmark; the local r5_pairs.npz cache is never committed).

Own implementations. Rules: physics-through-ai-eyes cluster/NEXT_RUN_PLAN.md, "R6 lock".
Learning experiment with our own offline protocol; not the official evaluator.

itemcf      Local item dependence beyond Rasch. The R5 Rasch mode (pooled ability, smoothed peer
            item logits) plus item-item residual collaborative filtering: for each held-out item j,
            logit += sum_i c_ij r_i / (lambda + sum_i |c_ij|), r_i = y_i - p_i on the k acquired items,
            c_ij = peer phi correlation of items i and j, lambda = 1 (fixed, not tuned).
peerweight  Model-family homophily. Mixture of peers: weight of peer q proportional to
            prod_i [(1 - eps) if q agrees with the target on acquired item i else eps], eps = 0.2
            (fixed); prediction = sum_q w_q [(1 - eps) y_qj + eps (1 - y_qj)]. Comparator: the uniform
            smoothed peer mean (the R5 "Peer mean" arm). At budget 0 the two differ only by eps.
"""
from collections import defaultdict

import numpy as np

from .r5 import rasch
from .refinement import BUDGETS, WEIGHTS, logistic

LAMBDA = 1.0
EPS = 0.2


def phi(peers):
    """Item-by-item Pearson (phi) correlation over peers; constant items get 0."""
    x = peers - peers.mean(0)
    sd = np.sqrt((x ** 2).mean(0))
    c = (x.T @ x) / len(peers)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = c / np.outer(sd, sd)
    return np.nan_to_num(c, nan=0.0)


def itemcf(peers, observed, rate):
    """(6, 64) Rasch-mode probabilities and (6, 64) residual-CF probabilities for the eval items."""
    mode, _ = rasch(rate, observed)
    offset = np.log(rate / (1 - rate))
    corr = phi(peers)[:64, 64:]  # acquired x eval
    grid = np.linspace(-7, 7, 561)
    adjusted = []
    lp = -(grid ** 2) / 2
    last = 0
    for b, k in enumerate(BUDGETS):
        z = grid[:, None] + offset[last:k]
        lp = lp + (observed[last:k] * z - np.logaddexp(0, z)).sum(1)
        last = k
        theta = grid[lp.argmax()]
        if k == 0:
            adjusted.append(mode[b])
            continue
        p_acq = logistic(theta + offset[:k])
        resid = observed[:k] - p_acq
        c = corr[:k]
        shift = (c * resid[:, None]).sum(0) / (LAMBDA + np.abs(c).sum(0))
        adjusted.append(logistic(theta + offset[64:] + shift))
    return np.array(mode), np.array(adjusted)


def peerweight(peers, observed):
    """(6, 64) uniform smoothed peer means and (6, 64) likelihood-weighted mixture of peers."""
    rate = (peers.sum(0) + 1) / (len(peers) + 2)
    uniform, mixture = [], []
    for k in BUDGETS:
        agree = (peers[:, :k] == observed[:k]).sum(1)
        logw = agree * np.log(1 - EPS) + (k - agree) * np.log(EPS)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        mixture.append(w @ ((1 - EPS) * peers[:, 64:] + EPS * (1 - peers[:, 64:])))
        uniform.append(rate[64:])
    return np.array(uniform), np.array(mixture)


def target(kind, block):
    observed, y = block[0, :64].astype(float), block[0, 64:].astype(float)
    peers = block[1:].astype(float)
    rate = (peers.sum(0) + 1) / (len(peers) + 2)
    emp = np.array([observed[:k].mean() if k else 0.5 for k in BUDGETS])[:, None]
    arms = itemcf(peers, observed, rate) if kind == "itemcf" else peerweight(peers, observed)
    return np.stack([np.mean((np.broadcast_to(p, (6, 64)) - y) ** 2, axis=1) for p in [*arms, emp]], axis=1)


def study(kind, out, **_):
    if kind not in ("itemcf", "peerweight"):
        raise ValueError(kind)
    groups = defaultdict(list)
    path = out / "ai-score-predictor" / "real" / "r5_pairs.npz"
    with np.load(path, allow_pickle=False) as cache:
        for name in cache.files:
            groups[name.split("_")[0]].append(target(kind, cache[name]))
    if not groups:
        return {"n": 0, "unit": "benchmarks", "context": "No complete peer blocks"}
    curves = np.stack([np.mean(g, axis=0) for g in groups.values()])
    alc = np.average(curves, axis=1, weights=WEIGHTS)
    return {"unit": "benchmarks", "direction": -1, "metric": "Brier ALC",
            "names": {"itemcf": ["Rasch mode", "Rasch + item CF"], "peerweight": ["Peer mean", "Peer mixture"]}[kind],
            "pairs": alc[:, :2], "empirical": alc[:, 2], "curves": curves[:, :, :2], "budgets": BUDGETS,
            "context": f"measurement-db • {sum(map(len, groups.values()))} targets • complete peers • local replay"}
