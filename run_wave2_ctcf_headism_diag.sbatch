#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=eb2_headism_diag
#SBATCH --output=logs/eb2_headism_diag_%j.log
#SBATCH --error=logs/eb2_headism_diag_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# CTCF head-ISM DIAGNOSTIC: confirms the real sft/nosft ASB heads load and give a sensible
# AS-vs-non-AS split, cheaply (~6 min GPU). Builds ADASTRA ASB windows ONLY (skips the slow
# 220k-row EN-TEx build) and runs 4 head-ISM extractions:
#   {sft, nosft} x {AS, nonAS}, ADASTRA set, ref twin-baseline, HNW=30.
# NOT the full Fig G run -- that is the 16-way HNW=300 matrix in run_wave2_interpretability.sbatch.
# Outputs ism_head_{sft,nosft}_adastra_{AS,nonAS}_ref.npz under $EXP/wave2/ (diagnostic N=30).
# Usage:  TF=ctcf sbatch run_wave2_ctcf_headism_diag.sbatch
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

TF="${TF:-ctcf}"
SEED="${SEED:-20}"
HNW="${HNW:-30}"                   # diagnostic: 30 loci per AS/non-AS group

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
REF=$HOME/reference_genome/hg38.fa
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/$TF
OUT=$EXP/wave2; mkdir -p "$OUT"
cd "$REPO"

SFT_HEAD=$EXP/stage2_sft/runs/clf_s20_seed${SEED}
NOSFT_HEAD=$EXP/stage2_nosft/runs/clf_s20_seed${SEED}

ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv
[ -f "$ADASTRA" ] || ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv.gz
ASSAY_UP=$(echo "$TF" | tr '[:lower:]' '[:upper:]')
AWDIR=$OUT/asb_windows; mkdir -p "$AWDIR"
ADASTRA_WIN=$AWDIR/${TF}_asb_ism_windows_adastra.csv

echo "=== build ADASTRA ASB windows only (diagnostic) ==="
python -m entexbert2.build_asb_ism_windows --ref_fasta "$REF" --tf_label "$TF" \
    --adastra_csv "$ADASTRA" --assay "$ASSAY_UP" \
    --left_bp 128 --right_bp 128 --min_total_reads 1 --outdir "$AWDIR"

[ -f "$ADASTRA_WIN" ] || { echo "FATAL: window build produced no $ADASTRA_WIN"; exit 1; }

run_head_ism () {  # ckpt_dir  as_keep(AS|nonAS)  arm
  local CK="$1" KEEP="$2" ARM="$3"
  if [[ ! -f "$CK/pytorch_model.bin" ]]; then
    echo "[skip head-ism:${ARM}_${KEEP}] missing ckpt $CK"; return 0
  fi
  echo ""; echo "--- head-ISM DIAG: arm=$ARM set=adastra label=$KEEP baseline=ref (HNW=$HNW) ---"
  python -m entexbert2.ism_saliency --checkpoint_dir "$CK" --windows_csv "$ADASTRA_WIN" \
      --seq_col sequence1 --partner_col sequence2 \
      --feature_col as_label --feature_keep "$KEEP" --feature_exact --twin_baseline ref \
      --rank_col total_reads --n_windows "$HNW" --batch_size 128 --device cuda \
      --out "$OUT/ism_head_${ARM}_adastra_${KEEP}_ref.npz"
}

echo "=== CTCF head-ISM diagnostic : seed=$SEED HNW=$HNW ==="
run_head_ism "$SFT_HEAD"   AS    sft
run_head_ism "$SFT_HEAD"   nonAS sft
run_head_ism "$NOSFT_HEAD" AS    nosft
run_head_ism "$NOSFT_HEAD" nonAS nosft

echo ""; echo "[done] diagnostic head-ISM npz in $OUT :"
ls -la "$OUT"/ism_head_*_adastra_*_ref.npz 2>/dev/null || true