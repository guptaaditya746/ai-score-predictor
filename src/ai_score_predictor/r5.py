"""Item experiments on runtime measurement-db pairs (CC BY-SA 4.0 curation,
upstream terms per benchmark). Own Rasch and Murphy decomposition implementations.
The local peer-information setting is not an official protocol.
"""

from collections import defaultdict

import numpy as np

from .refinement import BUDGETS, WEIGHTS, logistic, predict


def cache_pairs(pairs, path):
    """Bound the dense replay. No text, IDs or labels go into public reports."""
    groups = defaultdict(list)
    for p in pairs:
        groups[p["benchmark"]].append(p)
    arrays = {}
    for b, group in enumerate(groups.values()):
        ordered = sorted(group, key=lambda p: p["subject"])
        if len(ordered) < 5:
            continue
        maps = {}
        for p in ordered:
            maps[p["subject"]] = dict(
                zip(p["acq_items"] + p["eval_items"], np.r_[p["acq_y"], p["eval_y"]])
            )
        count = 0
        for p in ordered:
            if min(len(p["acq_items"]), len(p["eval_items"])) < 64:
                continue
            items = p["acq_items"][:64] + p["eval_items"][:64]
            if len(set(items)) != 128:
                raise ValueError("duplicate or leaked evaluation items")
            peers = []
            for subject, mapping in maps.items():
                if subject != p["subject"] and all(i in mapping for i in items):
                    peers.append([mapping[i] for i in items])
                    if len(peers) == 48:
                        break
            if len(peers) >= 4:
                arrays[f"{b}_{count}"] = np.array(
                    [[maps[p["subject"]][i] for i in items], *peers], dtype=np.uint8
                )
                count += 1
                if count == 8:
                    break
    np.savez(path, **arrays)
    print(
        f"R5 cache {len(arrays)} eligible targets across {len(groups)} candidate benchmarks"
    )


def rasch(rate, observed):
    """Partial pooling to N(0,1) and smoothed peer item logits. Grid posterior."""
    offset = np.log(rate / (1 - rate))
    grid = np.linspace(-7, 7, 561)
    lp = -(grid**2) / 2
    test = logistic(grid[:, None] + offset[64:])
    mode = []
    integrated = []
    last = 0
    for k in BUDGETS:
        z = grid[:, None] + offset[last:k]
        lp += (observed[last:k] * z - np.logaddexp(0, z)).sum(1)
        w = np.exp(lp - lp.max())
        mode.append(test[lp.argmax()])
        integrated.append((w / w.sum()) @ test)
        last = k
    return np.array(mode), np.array(integrated)


def murphy(p, y):
    """Exact finite-sample Brier identity for discrete forecasts."""
    rate = y.mean()
    rel = res = 0.0
    for value in np.unique(p):
        selected = p == value
        avg = y[selected].mean()
        rel += selected.mean() * (value - avg) ** 2
        res += selected.mean() * (avg - rate) ** 2
    return np.array([rel, res, rate * (1 - rate), np.mean((p - y) ** 2)])


def target(kind, block):
    observed, y = block[0, :64], block[0, 64:]
    peers = block[1:].astype(float)
    rate = (peers.sum(0) + 1) / (len(peers) + 2)
    emp = np.array([observed[:k].mean() if k else 0.5 for k in BUDGETS])[:, None]
    beta = np.array([(observed[:k].sum() + 1) / (k + 2) for k in BUDGETS])[:, None]
    if kind == "reliability":
        return np.stack(
            [np.broadcast_to(emp[3], y.shape), np.broadcast_to(beta[3], y.shape), y]
        )
    if kind in ("active", "completion"):
        random = predict(peers, observed, np.arange(64))
        arms = (
            [random, predict(peers, observed, None)]
            if kind == "active"
            else [rate[64:], random]
        )
    else:
        mode, integrated = rasch(rate, observed)
        arms = [beta, mode] if kind == "rasch" else [mode, integrated]
    return np.stack(
        [np.mean((np.broadcast_to(p, (6, 64)) - y) ** 2, axis=1) for p in [*arms, emp]],
        axis=1,
    )


def study(kind, out, **_):
    groups = defaultdict(list)
    path = out / "ai-score-predictor" / "real" / "r5_pairs.npz"
    with np.load(path, allow_pickle=False) as cache:
        for name in cache.files:
            groups[name.split("_")[0]].append(target(kind, cache[name]))
    if not groups:
        return {"n": 0, "unit": "benchmarks", "context": "No complete peer blocks"}
    specs = {
        "unit": "benchmarks",
        "direction": -1,
        "context": f"measurement-db • {sum(map(len, groups.values()))} targets • complete peers • local replay",
    }
    if kind == "reliability":
        components = []
        for group in groups.values():
            a, b, y = np.concatenate(group, axis=1)
            components.append([murphy(p, y) for p in (a, b)])
        stats = np.array(components)
        return dict(
            specs,
            pairs=stats[:, :, 0],
            metric="Reliability loss",
            names=["Empirical", "Beta m=2"],
            diagnostics={
                "columns": ["reliability", "resolution", "uncertainty", "Brier"],
                "methods": stats.mean(0).tolist(),
            },
        )
    curves = np.stack([np.mean(g, axis=0) for g in groups.values()])
    alc = np.average(curves, axis=1, weights=WEIGHTS)
    names = {
        "completion": ["Peer mean", "Rank two"],
        "active": ["Random", "D-optimal"],
        "rasch": ["Beta m=2", "Rasch"],
        "integrate": ["Mode", "Posterior"],
    }
    return dict(
        specs,
        names=names[kind],
        metric="Brier ALC",
        pairs=alc[:, :2],
        empirical=alc[:, 2],
        curves=curves[:, :, :2],
        budgets=BUDGETS,
    )
