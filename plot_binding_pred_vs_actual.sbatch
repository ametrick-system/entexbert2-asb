#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=eb2_predactual
#SBATCH --output=logs/eb2_predactual_%j.log
#SBATCH --error=logs/eb2_predactual_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# Predicted-vs-actual binding scatter for BOTH Stage-1 trunks (CTCF + EP300).
# Single-sequence inference on each trunk's held-out Stage-1 test split; plots predicted mu vs
# the true log1p fold-change label, with R2/Pearson/Spearman. Needs the GPU (trunk forward pass).
# Usage:  sbatch plot_binding_pred_vs_actual.sbatch
# =============================================================================
set -euo pipefail
mkdir -p logs
module purge; module load StdEnv miniconda; conda activate eb2

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
FIG=$ASB/figures/wave2; mkdir -p "$FIG"
PLOT=$REPO/src/entexbert2/analysis/plot_binding_pred_vs_actual.py
cd "$REPO"

[ -f "$PLOT" ] || { echo "FATAL: missing $PLOT"; exit 1; }

run_one () {  # tf_label(lower)  TF_TITLE
  local TF="$1" TITLE="$2"
  local CK=$ASB/experiments/$TF/stage1_trunk/runs/reg
  local TEST=$DATA/${TF}_stage1/test.csv
  if [[ ! -f "$CK/pytorch_model.bin" || ! -f "$TEST" ]]; then
    echo "[skip $TF] missing trunk ckpt ($CK) or test.csv ($TEST)"; return 0
  fi
  echo ""; echo "=== $TITLE trunk: predicted vs actual ==="
  python "$PLOT" --checkpoint_dir "$CK" --test_csv "$TEST" --tf_label "$TITLE" \
      --batch_size 64 --device cuda --max_points 8000 \
      --out "$FIG/binding_pred_vs_actual_${TF}.png"
}

run_one ctcf  CTCF
run_one ep300 EP300

echo ""; echo "[done] scatters in $FIG :"
ls -la "$FIG"/binding_pred_vs_actual_*.png 2>/dev/null || true