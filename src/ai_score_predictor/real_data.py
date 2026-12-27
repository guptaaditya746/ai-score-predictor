"""Run-3: replay predictors on REAL item-level results (measurement-db), leave-one-benchmark-out.

Data: measurement-db/measurement-db on Hugging Face (gated; curation CC BY-SA 4.0, upstream
licences per benchmark). Downloaded at run time with your own token, never committed.
Only <benchmark>/formatted_tables/responses.parquet is read. Its column names are not public
to us, so they are discovered by name and printed; override with --columns if the guess fails.

Protocol (our offline approximation; NOT the official evaluator): every (subject, benchmark)
pair with >= 2 * 31 binary items is split 50/50 (seeded) into an acquisition and an evaluation
half; the first k acquisition labels are revealed for k in 0, 1, 3, 7, 15, 31; Brier is scored
on the evaluation half; ALC = 0.1/0.2/0.2/0.2/0.2/0.1 weighted sum. The held-out benchmark's
data never enter priors or fitted hyper-parameters ("leave one benchmark out").

Methods
  constant_half     0.5
  empirical_mean    s/k (0.5 at k=0), the organisers' baseline
  beta_binomial_m2  (1 + s) / (2 + k): our current predictor (ProbityX-style, m = 2)
  learned_prior     Beta prior mean = the subject's macro mean on OTHER benchmarks (shrunk to the
                    global mean), prior strength fitted on the other benchmarks by grid search
  item_offset       learned_prior plus a per-item logit offset from OTHER subjects' labels on the
                    same item. Needs peer labels on the held-out benchmark, which the real task may
                    not give (unverified); reported as an upper-bound style variant.
"""
import json
import math
import os
import pathlib
import random
import time

import numpy as np

from .metrics import ALC_WEIGHTS, BUDGETS

REPO = os.environ.get("MEASUREMENT_DB_REPO", "measurement-db/measurement-db")
SUBJECT_COLUMNS = ("subject_id", "subject", "model_id", "model", "model_name", "system_id")
ITEM_COLUMNS = ("item_id", "item", "question_id", "example_id", "sample_id", "instance_id")
SCORE_COLUMNS = ("correct", "is_correct", "score", "outcome", "label", "response", "value", "result")
STRENGTHS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "err": "\033[1;31m", "dim": "\033[2m", "off": "\033[0m"}


# ---------------------------------------------------------------- loading
def pick_column(names, preferred, override=None):
    if override:
        if override not in names:
            raise KeyError(f"column {override!r} not in {names}")
        return override
    lower = {n.lower(): n for n in names}
    for want in preferred:
        if want in lower:
            return lower[want]
    return None


def binarise(values):
    """Binary labels or None if the scores are not (almost all) 0/1."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None
    binary = np.isin(v, (0.0, 1.0)).mean()
    return binary >= 0.99


def table_to_records(table, benchmark, columns=None):
    """(rows, note): rows are dicts subject, item, correct; note says why a table was skipped."""
    names = table.column_names
    override = dict(zip(("subject", "item", "score"), columns)) if columns else {}
    subject = pick_column(names, SUBJECT_COLUMNS, override.get("subject"))
    item = pick_column(names, ITEM_COLUMNS, override.get("item"))
    score = pick_column(names, SCORE_COLUMNS, override.get("score"))
    if not (subject and item and score):
        return [], f"columns not recognised: {names}"
    try:
        scores = np.asarray(table.column(score).to_pylist(), dtype=float)
    except (TypeError, ValueError):
        return [], f"score column {score!r} is not numeric"
    if not binarise(scores):
        return [], f"score column {score!r} is not binary"
    subjects = [str(x) for x in table.column(subject).to_pylist()]
    items = [str(x) for x in table.column(item).to_pylist()]
    merged = {}
    for s, i, y in zip(subjects, items, scores):
        if y != y:
            continue
        merged.setdefault((s, i), []).append(y)  # repeated trials: majority, ties count as 0
    rows = [{"subject": s, "item": i, "correct": int(np.mean(ys) > 0.5), "benchmark": benchmark}
            for (s, i), ys in merged.items()]
    return rows, f"{subject}/{item}/{score}"


def load_measurement_db(cache=None, limit=None, columns=None, revision=None):
    import pyarrow.parquet as pq

    local = os.environ.get("MEASUREMENT_DB_LOCAL")  # CPU dry run of the cluster driver: a FAKE local tree
    if local:
        print(f"{C['warn']}▶ MEASUREMENT_DB_LOCAL={local}: reading a local tree, NOT the gated dataset{C['off']}")
        root = pathlib.Path(local)
    else:
        from huggingface_hub import snapshot_download

        print(f"{C['step']}▶ downloading responses tables of {REPO} (gated: needs your accepted terms + HF_TOKEN){C['off']}")
        root = pathlib.Path(snapshot_download(REPO, repo_type="dataset", revision=revision, cache_dir=cache,
                                              allow_patterns=["*/formatted_tables/responses.parquet"]))
    files = sorted(root.glob("*/formatted_tables/responses.parquet"))[: limit or None]
    rows, notes = [], {}
    for path in files:
        benchmark = path.parts[-3]
        table = pq.read_table(path)
        got, note = table_to_records(table, benchmark, columns)
        notes[benchmark] = {"rows": len(got), "columns": note}
        colour = C["dim"] if got else C["warn"]
        print(f"  {colour}{benchmark:40s} {len(got):9d} binary labels  ({note}){C['off']}")
        rows += got
    return rows, notes


# ---------------------------------------------------------------- pairs
def build_pairs(rows, seed=0, min_items=2 * max(BUDGETS)):
    """Per (subject, benchmark): acquisition order and evaluation half, as arrays."""
    groups = {}
    for r in rows:
        groups.setdefault((r["subject"], r["benchmark"]), []).append((r["item"], r["correct"]))
    pairs = []
    for (subject, benchmark), members in sorted(groups.items()):
        if len(members) < min_items:
            continue
        members.sort()
        random.Random(f"{seed}|{subject}|{benchmark}").shuffle(members)
        half = len(members) // 2
        acq, ev = members[:half], members[half:]
        pairs.append({"subject": subject, "benchmark": benchmark,
                      "acq_items": [m[0] for m in acq], "acq_y": np.array([m[1] for m in acq], dtype=float),
                      "eval_items": [m[0] for m in ev], "eval_y": np.array([m[1] for m in ev], dtype=float),
                      "all_mean": float(np.mean([m[1] for m in members]))})
    return pairs


def brier_constant(p, eval_mean):
    """Mean (p - y)^2 over binary y with mean eval_mean."""
    return p * p - 2 * p * eval_mean + eval_mean


def alc(briers):
    return sum(ALC_WEIGHTS[b] * briers[b] for b in BUDGETS)


def successes(pair, k):
    return float(pair["acq_y"][:k].sum())


# ---------------------------------------------------------------- priors without the held-out benchmark
class Priors:
    """Subject macro means over benchmarks, with any set of benchmarks left out, in O(1)."""

    def __init__(self, pairs):
        self.value = {(p["subject"], p["benchmark"]): p["all_mean"] for p in pairs}
        self.total, self.count = {}, {}
        for (subject, _), v in self.value.items():
            self.total[subject] = self.total.get(subject, 0.0) + v
            self.count[subject] = self.count.get(subject, 0) + 1
        by_benchmark = {}
        for (_, b), v in self.value.items():
            by_benchmark.setdefault(b, []).append(v)
        self.bench_sum = {b: sum(v) for b, v in by_benchmark.items()}
        self.bench_n = {b: len(v) for b, v in by_benchmark.items()}
        self.all_sum, self.all_n = sum(self.value.values()), len(self.value)

    def global_mean(self, exclude):
        s = self.all_sum - sum(self.bench_sum.get(b, 0) for b in exclude)
        n = self.all_n - sum(self.bench_n.get(b, 0) for b in exclude)
        return s / n if n else 0.5

    def mean(self, subject, exclude, shrink=2.0):
        g = self.global_mean(exclude)
        s, n = self.total.get(subject, 0.0), self.count.get(subject, 0)
        for b in exclude:
            if (subject, b) in self.value:
                s -= self.value[(subject, b)]
                n -= 1
        return (s + shrink * g) / (n + shrink)


def beta_prediction(mean, strength, s, k):
    return (mean * strength + s) / (strength + k)


def pair_alc_constant_method(pair, predict):
    m = float(pair["eval_y"].mean())
    return alc({k: brier_constant(predict(successes(pair, k), k), m) for k in BUDGETS})


# ---------------------------------------------------------------- peer item offsets
def benchmark_item_counts(test_pairs):
    """Item -> [successes, count] over every subject of one benchmark."""
    counts = {}
    for p in test_pairs:
        for items, ys in ((p["acq_items"], p["acq_y"]), (p["eval_items"], p["eval_y"])):
            for i, y in zip(items, ys):
                c = counts.setdefault(i, [0.0, 0])
                c[0] += y
                c[1] += 1
    return counts


def peer_rates(counts, pair):
    """The same counts with this subject's own labels removed (leave-subject-out)."""
    own = dict(zip(pair["acq_items"], pair["acq_y"]))
    own.update(zip(pair["eval_items"], pair["eval_y"]))
    rates = {}
    for i, (succ, n) in counts.items():
        if i in own:
            succ, n = succ - own[i], n - 1
        if n > 0:
            rates[i] = (succ + 0.5) / (n + 1)
    return rates


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def _logit_array(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def item_offset_alc(pair, prior_mean, strength, peer):
    """Ability from the Beta posterior, corrected for the revealed items' ease; each eval item
    shifted by its peer difficulty (logit of its peer success rate minus the benchmark centre)."""
    if not peer:
        return None
    centre = float(np.mean(_logit_array(np.array(list(peer.values())))))
    off_eval = np.array([logit(peer[i]) - centre if i in peer else 0.0 for i in pair["eval_items"]])
    off_acq = np.array([logit(peer[i]) - centre if i in peer else 0.0 for i in pair["acq_items"]])
    briers = {}
    for k in BUDGETS:
        theta = logit(beta_prediction(prior_mean, strength, successes(pair, k), k))
        if k:
            easy = float(np.mean(1 / (1 + np.exp(-(logit(prior_mean) + off_acq[:k])))))
            theta -= (logit(easy) - logit(prior_mean)) * (k / (k + strength))
        p = 1 / (1 + np.exp(-(theta + off_eval)))
        briers[k] = float(np.mean((p - pair["eval_y"]) ** 2))
    return alc(briers)


# ---------------------------------------------------------------- the replay
def replay(pairs, with_item_offset=True, progress=True, fit_sample=1500):
    benchmarks = sorted({p["benchmark"] for p in pairs})
    priors = Priors(pairs)
    per_benchmark = {}
    started = time.time()
    for n, held in enumerate(benchmarks, 1):
        test = [p for p in pairs if p["benchmark"] == held]
        train = [p for p in pairs if p["benchmark"] != held]
        # prior strength fitted on other benchmarks; each training pair's prior leaves out both
        # its own benchmark and the held-out one, so nothing of the held-out benchmark leaks in
        sample = random.Random(held).sample(train, min(len(train), fit_sample))
        sample_prior = [priors.mean(p["subject"], (held, p["benchmark"])) for p in sample]
        strength = min(STRENGTHS, key=lambda st: sum(
            pair_alc_constant_method(p, lambda s, k, m=m: beta_prediction(m, st, s, k)) for p, m in zip(sample, sample_prior)))
        counts = benchmark_item_counts(test) if with_item_offset else None
        scores = {name: [] for name in ("constant_half", "empirical_mean", "beta_binomial_m2", "learned_prior", "item_offset")}
        for p in test:
            prior = priors.mean(p["subject"], (held,))
            scores["constant_half"].append(pair_alc_constant_method(p, lambda s, k: 0.5))
            scores["empirical_mean"].append(pair_alc_constant_method(p, lambda s, k: s / k if k else 0.5))
            scores["beta_binomial_m2"].append(pair_alc_constant_method(p, lambda s, k: (1 + s) / (2 + k)))
            scores["learned_prior"].append(pair_alc_constant_method(p, lambda s, k: beta_prediction(prior, strength, s, k)))
            if with_item_offset:
                value = item_offset_alc(p, prior, strength, peer_rates(counts, p))
                scores["item_offset"].append(value if value is not None else scores["learned_prior"][-1])
        per_benchmark[held] = {"pairs": len(test), "strength": strength,
                               **{m: float(np.mean(v)) for m, v in scores.items() if v}}
        if progress:
            row = per_benchmark[held]
            print(f"  [{n:3d}/{len(benchmarks)}] {held[:34]:34s} pairs {len(test):4d}  m={strength:<4g} "
                  f"emp {row['empirical_mean']:.4f}  bb2 {row['beta_binomial_m2']:.4f}  "
                  f"prior {row['learned_prior']:.4f}" + (f"  item {row['item_offset']:.4f}" if "item_offset" in row else "")
                  + f"  {C['dim']}{time.time() - started:5.0f}s{C['off']}", flush=True)
    return per_benchmark


def summarise(per_benchmark, reference="empirical_mean", reps=5000, seed=0):
    methods = [m for m in ("constant_half", "empirical_mean", "beta_binomial_m2", "learned_prior", "item_offset")
               if all(m in row for row in per_benchmark.values())]
    names = sorted(per_benchmark)
    table = np.array([[per_benchmark[b][m] for m in methods] for b in names])
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(names), size=(reps, len(names)))
    out = {"benchmarks": len(names), "pairs": int(sum(per_benchmark[b]["pairs"] for b in names)), "methods": {}}
    ref = methods.index(reference)
    for j, m in enumerate(methods):
        diff = table[:, j] - table[:, ref]
        means = diff[boot].mean(1)
        out["methods"][m] = {"alc_brier": float(table[:, j].mean()), "vs_" + reference: float(diff.mean()),
                             "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                             "wins": int((diff < 0).sum()), "counts": bool(np.percentile(means, 97.5) < 0)}
    return out


def print_summary(summary, reference="empirical_mean"):
    print(f"\n{C['step']}Brier ALC, leave-one-benchmark-out, {summary['benchmarks']} benchmarks / {summary['pairs']} pairs "
          f"(macro over benchmarks; lower is better){C['off']}")
    print(f"  {'method':18s} {'ALC':>8s} {'Δ vs ' + reference:>22s} {'95% CI (by benchmark)':>24s} {'wins':>6s}")
    for m, r in summary["methods"].items():
        colour = C["ok"] if r["counts"] and m != reference else ""
        print(f"  {colour}{m:18s} {r['alc_brier']:8.4f} {r['vs_' + reference]:+22.4f} "
              f"   [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] {r['wins']:5d}/{summary['benchmarks']}{C['off']}")


def run(out, rows=None, cache=None, limit=None, columns=None, with_item_offset=True, seed=0):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    notes = {}
    real_input = rows is None
    if real_input:
        (out / "r5_pairs.npz").unlink(missing_ok=True)
        rows, notes = load_measurement_db(cache, limit, columns)
    pairs = build_pairs(rows, seed)
    print(f"{C['step']}▶ {len(rows)} labels → {len(pairs)} (subject, benchmark) pairs with ≥ {2 * max(BUDGETS)} items, "
          f"{len({p['benchmark'] for p in pairs})} benchmarks, {len({p['subject'] for p in pairs})} subjects{C['off']}")
    if not pairs:
        raise SystemExit("no usable pairs")
    if real_input:
        from .r5 import cache_pairs
        try:
            cache_pairs(pairs, out / "r5_pairs.npz")
        except Exception as error:
            print("R5 cache unavailable", type(error).__name__)
    per_benchmark = replay(pairs, with_item_offset)
    summary = summarise(per_benchmark)
    print_summary(summary)
    (out / "replay.json").write_text(json.dumps({"summary": summary, "per_benchmark": per_benchmark, "tables": notes,
                                                 "protocol": __doc__.split("Protocol")[1].split("Methods")[0].strip()}, indent=2))
    return summary
