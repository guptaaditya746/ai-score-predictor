#!/bin/bash
# CPU-only job for run 3 (score predictor). Submit from the login node:
#   sbatch ~/overnight/repos/ai-score-predictor/cluster/score_replay.sbatch
#SBATCH --job-name=score-replay
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
ROOT="${ROOT:-$HOME/overnight}"
REPO="$ROOT/repos/ai-score-predictor"
OUT="$ROOT/results/score-replay-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
[ -d "$REPO" ] || git clone https://github.com/guptaaditya746/ai-score-predictor "$REPO"
git -C "$REPO" pull --ff-only || true
python3 -m venv "$ROOT/env-score" 2>/dev/null || true
. "$ROOT/env-score/bin/activate"
pip install -q numpy pyarrow huggingface_hub
echo -e "\033[1;36m▶ score replay → $OUT\033[0m"
[ -n "${HF_TOKEN:-}" ] || echo -e "\033[1;33m⚠ HF_TOKEN is not set: the gated download will fail unless huggingface-cli login was used\033[0m"
python "$REPO/scripts/replay_real.py" --out "$OUT/demo" --synthetic 2>&1 | tail -8
python "$REPO/scripts/replay_real.py" --out "$OUT" --cache "${HF_HOME:-$HOME/.cache/huggingface}/hub" 2>&1 | tee "$OUT/replay.log"
echo -e "\033[1;32m✔ done: $OUT/replay.json\033[0m"
