"""Replay score predictors on real item-level data (measurement-db), leave-one-benchmark-out.

Usage:
  python scripts/replay_real.py --out runs/real [--limit 20] [--columns subject_id,item_id,correct]
  python scripts/replay_real.py --out runs/demo --synthetic   # no download; a known-answer IRT world

Needs: accepted terms for measurement-db/measurement-db on Hugging Face and HF_TOKEN from that account.
Learning experiment with our own offline protocol; not the official evaluator or leaderboard.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="first N benchmarks only (a quick check)")
    p.add_argument("--columns", help="subject,item,score column names if the automatic guess fails")
    p.add_argument("--cache", help="Hugging Face cache dir")
    p.add_argument("--no-item-offset", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args(argv)
    from ai_score_predictor.real_data import run
    from ai_score_predictor.synthetic_irt import irt_rows

    rows = irt_rows() if args.synthetic else None
    run(args.out, rows=rows, cache=args.cache, limit=args.limit,
        columns=args.columns.split(",") if args.columns else None, with_item_offset=not args.no_item_offset)


if __name__ == "__main__":
    main()
