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
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

mkdir -p "$REPO/scripts/logs"
LOG="$REPO/scripts/logs/cursor_run_baseline_norm_debug_m5.log"
OUT="$REPO/exports_baseline_norm_debug_m5_dataset_cond"
mkdir -p "$OUT"

echo "[cursor_run] baseline debug sampling started at $(date)" > "$LOG"
echo "[cursor_run] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >> "$LOG"
/data06/xiwenyu/miniconda3/envs/medddpm/bin/python -u -m med_ddpm.tools.debug_sample_norm \
  --mode baseline \
  --checkpoint "$REPO/results_baseline_norm_debug/model/milestone-5.pt" \
  --timesteps 250 \
  --num_samples 1 \
  --sample_index 0 \
  --output_folder "$OUT" >> "$LOG" 2>&1
echo "[cursor_run] baseline debug sampling finished at $(date)" >> "$LOG"
