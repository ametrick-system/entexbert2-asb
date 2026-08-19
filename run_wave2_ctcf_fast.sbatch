#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=eb2_w2_fast
#SBATCH --output=logs/eb2_w2_fast_%j.log
#SBATCH --error=logs/eb2_w2_fast_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# WAVE-2 FAST subset: trunk-ISM (peak + background) + attention ONLY.
# Skips the ~4.5h head-ISM (Fig G) block so Fig C (trunk saliency) and Fig D (attention)
# are producible in <1h. Head-ISM must be run separately via run_wave2_interpretability.sbatch.
# Produces (for TF=ctcf, seed=20): ism_trunk_peak.npz, ism_trunk_background.npz,
#   att_sft.npz, att_nosft.npz, att_raw.npz  under $EXP/wave2/.
# Usage:  TF=ctcf sbatch run_wave2_ctcf_fast.sbatch
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

TF="${TF:-ctcf}"
SEED="${SEED:-20}"
NW="${NW:-300}"                    # windows per trunk-ISM / attention extraction

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
RAW=$REPO/DNABERT-2-117M-attention
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/$TF
OUT=$EXP/wave2; mkdir -p "$OUT"
cd "$REPO"

TRUNK=$EXP/stage1_trunk/runs/reg
SFT_HEAD=$EXP/stage2_sft/runs/clf_s20_seed${SEED}
NOSFT_HEAD=$EXP/stage2_nosft/runs/clf_s20_seed${SEED}
BIND_WINDOWS=$DATA/${TF}_stage1/test.csv

[ -f "$BIND_WINDOWS" ] || { echo "FATAL: missing $BIND_WINDOWS"; exit 1; }

run_ism () {  # ckpt_dir  windows_csv  seq_col  tag  [feature_keep]
  local CK="$1" WIN="$2" SC="$3" TAG="$4" FK="${5:-}"
  if [[ ! -f "$CK/pytorch_model.bin" || ! -f "$WIN" ]]; then
    echo "[skip ism:$TAG] missing ckpt or windows ($CK , $WIN)"; return 0
  fi
  local FKFLAG=""; [[ -n "$FK" ]] && FKFLAG="--feature_keep $FK"
  echo ""; echo "--- ISM: $TAG ${FK:+[$FK]} ---"
  python -m entexbert2.ism_saliency --checkpoint_dir "$CK" --windows_csv "$WIN" \
      --seq_col "$SC" --n_windows "$NW" $FKFLAG --batch_size 128 --device cuda \
      --out "$OUT/ism_${TAG}.npz"
}

run_att () {  # (--checkpoint_dir CK | --raw_model RAW)  windows_csv  seq_col  tag
  local SRCFLAG="$1" SRC="$2" WIN="$3" SC="$4" TAG="$5"
  if [[ "$SRCFLAG" == "--checkpoint_dir" && ! -f "$SRC/pytorch_model.bin" ]]; then
    echo "[skip att:$TAG] missing ckpt $SRC"; return 0
  fi
  [[ -f "$WIN" ]] || { echo "[skip att:$TAG] missing windows $WIN"; return 0; }
  echo ""; echo "--- ATTENTION: $TAG ---"
  python -m entexbert2.attention_profile "$SRCFLAG" "$SRC" --windows_csv "$WIN" \
      --seq_col "$SC" --n_windows "$NW" --layer -1 --agg received --device cuda \
      --out "$OUT/att_${TAG}.npz"
}

echo "=== Wave-2 FAST (trunk+attention) : TF=$TF seed=$SEED windows=$NW ==="

# Fig C: trunk binding-ISM, peak vs background
run_ism "$TRUNK" "$BIND_WINDOWS" "sequence" "trunk_peak"       "peak"
run_ism "$TRUNK" "$BIND_WINDOWS" "sequence" "trunk_background" "background"

# Fig D: attention, SFT / no-SFT / raw pretrained
run_att --checkpoint_dir "$SFT_HEAD"   "$BIND_WINDOWS" "sequence" "sft"
run_att --checkpoint_dir "$NOSFT_HEAD" "$BIND_WINDOWS" "sequence" "nosft"
run_att --raw_model      "$RAW"        "$BIND_WINDOWS" "sequence" "raw"

echo ""; echo "[done] fast subset npz in $OUT :"
ls -la "$OUT"/ism_trunk_*.npz "$OUT"/att_*.npz 2>/dev/null || true