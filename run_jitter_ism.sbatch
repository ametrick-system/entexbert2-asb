#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=eb2_jitter
#SBATCH --output=logs/eb2_jitter_%j.log
#SBATCH --error=logs/eb2_jitter_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# ISM POSITION-CONTROL (jitter) experiment.
# Circularly ROLLS the top-N peak windows by each delta (pure translation: same bases, same
# composition, motif moves center -> center+delta), runs trunk binding-ISM on each rolled set,
# and plots the by-position saliency curves. If the peak travels to center+delta (slope-1 in the
# companion panel), the model localizes the motif wherever the anchor sits -- i.e. the center-token
# mean-pool is NOT conflating position with saliency.
#
# NOTE: create logs/ in the submit dir BEFORE sbatch (SLURM opens --output before the script runs).
# Usage:  NW=300 DELTAS="-60,-30,0,30,60" TF=ctcf sbatch run_jitter_ism.sbatch   (or TF=ep300)
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

TF="${TF:-ctcf}"
NW="${NW:-300}"
DELTAS="${DELTAS:--60,-30,0,30,60}"

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/$TF
OUT=$EXP/wave2/jitter; mkdir -p "$OUT"
FIG=$ASB/figures/wave2; mkdir -p "$FIG"
TRUNK=$EXP/stage1_trunk/runs/reg
BIND=$DATA/${TF}_stage1/test.csv
MKJIT=$REPO/src/entexbert2/analysis/make_jitter_windows.py     # stage into analysis/
PLOTJIT=$REPO/src/entexbert2/analysis/plot_jitter_ism.py       # stage into analysis/
for f in "$MKJIT" "$PLOTJIT" "$TRUNK/pytorch_model.bin" "$BIND"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }
done
cd "$REPO"

python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"

# --- 1. build rolled window CSVs (one per delta) ---
echo "=== build jitter windows ($TF, deltas=$DELTAS) ==="
python "$MKJIT" --windows_csv "$BIND" --seq_col sequence \
    --feature_col feature_type --feature_keep peak --rank_col binding_label_raw \
    --n_windows "$NW" --deltas="$DELTAS" --outdir "$OUT" --prefix "$TF"

# --- 2. trunk binding-ISM on each rolled set ---
IFS=',' read -ra DARR <<< "$DELTAS"
for DLT in "${DARR[@]}"; do
  WIN=$OUT/${TF}_jit${DLT}.csv
  echo "--- trunk ISM: $TF jitter delta=$DLT ---"
  python -m entexbert2.ism_saliency --checkpoint_dir "$TRUNK" --windows_csv "$WIN" \
      --seq_col sequence --feature_col feature_type --feature_keep peak \
      --rank_col binding_label_raw --n_windows "$NW" --batch_size 128 --device cuda \
      --out "$OUT/ism_jit${DLT}.npz"
done

# --- 3. plot the position-control figure ---
echo "=== plot jitter ISM ($TF) ==="
python "$PLOTJIT" --npz_dir "$OUT" --npz_prefix ism_jit --deltas="$DELTAS" \
    --tf_label "$(echo "$TF" | tr '[:lower:]' '[:upper:]')" \
    --out "$FIG/fig_jitter_${TF}.png"

echo ""; echo "[done] $FIG/fig_jitter_${TF}.png"