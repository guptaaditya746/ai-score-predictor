"""Package the Beta-Binomial predictor as the official `model.py` entry point.

Usage: python submission/build_zip.py [out.zip]
The competition's baseline repository documents a ZIP with `model.py` at its root that
defines `predict(input, labeled) -> float`. The predictor file carries the ProbityX MIT
notice, so the copy inside the archive keeps it. Check the result with the official
`check_submission_zip.py` before uploading; this script does not submit anything.
"""
import sys
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "ai_score_predictor" / "predictor.py"


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "beta_binomial.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(SOURCE, "model.py")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
