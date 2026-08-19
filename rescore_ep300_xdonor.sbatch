#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=eb2asb_ep300_xdonor
#SBATCH --output=logs/eb2asb_ep300_xdonor_%j.log
#SBATCH --error=logs/eb2asb_ep300_xdonor_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# EP300 CROSS-DONOR EN-TEx rescoring. NO retraining -- re-scores the EXISTING Stage-2
# checkpoints (all arms x seeds) against ALL FOUR EN-TEx donors, so each hetSNV summary
# carries matched (ENC-001) AND cross-donor (ENC-002/003/004) rows. This tests whether the
# EN-TEx full-FT advantage is real generalization or donor-specific overfitting to the
# matched training donor.
#   Output suffix _hetsnv_xdonor  (does NOT overwrite the matched-only _hetsnv files).
# Inference-only, but still needs the GPU for the twin forward passes. ~4h is generous.
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

# ---- paths (identical to run_ep300_replicates.sbatch) -----------------------
REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
REF=$HOME/reference_genome/hg38.fa
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv

ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/ep300
ASSAY=EP300
S2_DATA=$DATA/ep300_stage2                 # Stage-2 built inputs -> train/dev.meta.csv for leak filtering
DONORS="ENC-001 ENC-002 ENC-003 ENC-004"   # matched=ENC-001; the other three are cross-donor
MATCHED=ENC-001
cd "$REPO"

echo "=== preflight (ep300 cross-donor) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
[ -f "$HETSNV" ] || { echo "FATAL: missing $HETSNV"; exit 1; }
for m in "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv"; do
  [ -f "$m" ] || { echo "FATAL: missing leak-filter coords $m (needed for the leak_free regime)"; exit 1; }
done

# ---- re-score every existing checkpoint against all donors ------------------
# (arm, seed) pairs must match what the replicate run produced.
score_xdonor () {
  local ARM=$1 SEED=$2
  local RUN=$EXP/stage2_${ARM}/runs/clf_s20_seed${SEED}
  local CKPT=$RUN/pytorch_model.bin
  if [[ ! -f "$CKPT" ]]; then
    echo "[skip] $ARM seed$SEED: no checkpoint at $CKPT"; return 0
  fi
  echo ""; echo "--- [ep300:$ARM seed=$SEED] cross-donor hetSNV rescore ---"
  python -m entexbert2.score_asb --eval hetsnv --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --hetsnv_tsv "$HETSNV" --assay "$ASSAY" --donors $DONORS --matched_donor "$MATCHED" \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_seed${SEED}_hetsnv_xdonor"
}

for SEED in 20 21 22; do score_xdonor sft   $SEED; done
for SEED in 20 21 22; do score_xdonor nosft $SEED; done
score_xdonor nosft_ft 20

echo ""; echo "[done] cross-donor summaries:"
ls -la "$EXP"/score_*_hetsnv_xdonor_summary.csv 2>/dev/null || true
echo "Each *_hetsnv_xdonor_summary.csv now has donor_kind in {matched, cross-donor}."
echo "Compare matched (ENC-001) vs mean cross-donor (ENC-002/003/004) per arm:"
echo "  if full-FT's edge shrinks/vanishes cross-donor -> it was donor overfitting."