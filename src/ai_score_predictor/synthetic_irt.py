"""A known-answer world for the real-data replay: Rasch responses with subject skill that
carries across benchmarks and item difficulty shared by every subject. Test data only."""
import numpy as np


def irt_rows(subjects=30, benchmarks=12, items=80, seed=0, skill_sd=1.2, item_sd=1.5):
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, skill_sd, subjects)
    rows = []
    for b in range(benchmarks):
        level = rng.normal(0, 0.7)
        difficulty = rng.normal(0, item_sd, items)
        for s in range(subjects):
            p = 1 / (1 + np.exp(-(skill[s] + level - difficulty)))
            y = rng.random(items) < p
            rows += [{"subject": f"m{s}", "item": f"b{b}-i{i}", "correct": int(v), "benchmark": f"bench{b:02d}"}
                     for i, v in enumerate(y)]
    return rows
