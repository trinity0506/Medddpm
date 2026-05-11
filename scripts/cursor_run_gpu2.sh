#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO"

if [ -f /data06/xiwenyu/miniconda3/etc/profile.d/conda.sh ]; then
  source /data06/xiwenyu/miniconda3/etc/profile.d/conda.sh
  conda activate base || true
else
  source ~/.bashrc || true
fi
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1

mkdir -p "$REPO/scripts/logs"
LOG="$REPO/scripts/logs/cursor_run_gpu2_hybrid_norm_debug_s5000.log"
OUT="$REPO/results_hybrid_norm_debug_sample_s5000"
mkdir -p "$OUT"

echo "[cursor_run_gpu2] hybrid debug sampling started at $(date)" > "$LOG"
echo "[cursor_run_gpu2] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >> "$LOG"
/data06/xiwenyu/miniconda3/envs/medddpm/bin/python -u -m med_ddpm.tools.debug_sample_norm \
  --mode hybrid \
  --checkpoint "$REPO/results_hybrid_norm_debug/model/step-5000.pt" \
  --timesteps 1000 \
  --num_samples 1 \
  --output_folder "$OUT" >> "$LOG" 2>&1
echo "[cursor_run_gpu2] hybrid debug sampling finished at $(date)" >> "$LOG"
