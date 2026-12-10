"""Synthetic observations so the budget protocol can be demonstrated offline.

Each model-benchmark pair gets a hidden success rate and many items. These rows are
not benchmark data and say nothing about real AI systems.
"""
import random


def make_synthetic_rows(models=2, benchmarks=2, items=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for m in range(int(models)):
        for b in range(int(benchmarks)):
            rate = rng.uniform(0.15, 0.85)
            for i in range(int(items)):
                rows.append({
                    "model_id": f"model-{m}",
                    "benchmark_id": f"benchmark-{b}",
                    "item_id": f"b{b}-item-{i}",
                    "correct": int(rng.random() < rate),
                })
    return rows
