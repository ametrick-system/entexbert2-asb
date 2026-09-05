#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=eb2_deep_ism
#SBATCH --output=logs/eb2_deep_ism_%j.log
#SBATCH --error=logs/eb2_deep_ism_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# DEEP ISM extraction at N=1000 -- the single GPU job that feeds de novo (run_modisco.sbatch).
# Consolidates the former 1b (deep trunk ISM) + 1c (high-N AS head-ISM) into one submission.
# Per TF it produces:
#   TRUNK (binding, mu):   ism_trunk_peak.npz, ism_trunk_background.npz     (NW windows each)
#   HEAD  (ASB contrast):  ism_head_denovo_AS_<set>.npz  for set in SETS    (HNW AS loci each)
# Sampling is deterministic top-N by depth: trunk peaks by binding_label_raw; head AS loci by
# total_reads (ADASTRA=total_cover, EN-TEx=summed base counts -- both real depth after build v3).
# NOTE: create logs/ in the submit dir BEFORE sbatch (SLURM opens --output before the script runs).
# Usage:  NW=1000 HNW=1000 SETS="adastra entex" sbatch run_deep_ism.sbatch      (both TFs)
#         TFS="ctcf" NW=1000 HNW=1000 sbatch run_deep_ism.sbatch
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

TFS="${TFS:-ctcf ep300}"
SEED="${SEED:-20}"
NW="${NW:-1000}"                 # trunk-ISM windows (peak & background)
HNW="${HNW:-1000}"              # AS loci per eval set for head-ISM
SETS="${SETS:-adastra entex}"   # head-ISM eval sets
BG_UNRANKED="${BG_UNRANKED:-0}" # 1 = unranked (file-order) background vs default top-signal.
                                # File order, NOT a random sample (ism_saliency has no random flag).

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
REF=$HOME/reference_genome/hg38.fa
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv
cd "$REPO"

python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"

for TF in $TFS; do
  echo ""; echo "################ deep ISM : $TF ################"
  EXP=$ASB/experiments/$TF
  OUT=$EXP/wave2; mkdir -p "$OUT"
  TRUNK=$EXP/stage1_trunk/runs/reg
  SFT_HEAD=$EXP/stage2_sft/runs/clf_s20_seed${SEED}
  BIND=$DATA/${TF}_stage1/test.csv

  # ---- TRUNK binding-ISM (peak + background) at NW ----
  if [[ -f "$TRUNK/pytorch_model.bin" && -f "$BIND" ]]; then
    echo "--- trunk ISM: $TF peak (top $NW by binding_label_raw) ---"
    python -m entexbert2.ism_saliency --checkpoint_dir "$TRUNK" --windows_csv "$BIND" \
        --seq_col sequence --feature_col feature_type --feature_keep peak \
        --rank_col binding_label_raw --n_windows "$NW" --batch_size 128 --device cuda \
        --out "$OUT/ism_trunk_peak.npz"
    BG_RANK="binding_label_raw"; [[ "$BG_UNRANKED" == "1" ]] && BG_RANK="_norank_"
    echo "--- trunk ISM: $TF background (rank_col=$BG_RANK) ---"
    python -m entexbert2.ism_saliency --checkpoint_dir "$TRUNK" --windows_csv "$BIND" \
        --seq_col sequence --feature_col feature_type --feature_keep background \
        --rank_col "$BG_RANK" --n_windows "$NW" --batch_size 128 --device cuda \
        --out "$OUT/ism_trunk_background.npz"
  else
    echo "[skip $TF trunk] missing trunk ckpt ($TRUNK) or binding test.csv ($BIND)"
  fi

  # ---- HEAD AS-ISM (high-N, ref baseline) per eval set at HNW ----
  if [[ ! -f "$SFT_HEAD/pytorch_model.bin" ]]; then
    echo "[skip $TF head] missing SFT head $SFT_HEAD"; continue
  fi
  ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv
  [ -f "$ADASTRA" ] || ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv.gz
  ASSAY_UP=$(echo "$TF" | tr '[:lower:]' '[:upper:]')
  AWDIR=$OUT/asb_windows; mkdir -p "$AWDIR"
  for SET in $SETS; do
    echo "--- head AS-ISM: $TF [$SET] top $HNW by depth ---"
    WIN=$AWDIR/${TF}_asb_ism_windows_${SET}.csv
    if [[ ! -f "$WIN" ]]; then
      if [[ "$SET" == entex ]]; then BUILD_ARGS="--hetsnv_tsv $HETSNV --assay $ASSAY_UP"
      else BUILD_ARGS="--adastra_csv $ADASTRA"; fi
      python -m entexbert2.build_asb_ism_windows --ref_fasta "$REF" --tf_label "$TF" \
          $BUILD_ARGS --left_bp 128 --right_bp 128 --min_total_reads 1 --outdir "$AWDIR"
    fi
    [ -f "$WIN" ] || { echo "[skip $TF/$SET] window build produced no $WIN"; continue; }
    python -m entexbert2.ism_saliency --checkpoint_dir "$SFT_HEAD" --windows_csv "$WIN" \
        --seq_col sequence1 --partner_col sequence2 \
        --feature_col as_label --feature_keep AS --feature_exact --twin_baseline ref \
        --rank_col total_reads --n_windows "$HNW" --batch_size 128 --device cuda \
        --out "$OUT/ism_head_denovo_AS_${SET}.npz"
  done
done

echo ""; echo "[done] deep ISM npz:"
for TF in $TFS; do
  ls -la "$ASB/experiments/$TF/wave2/"ism_trunk_{peak,background}.npz \
         "$ASB/experiments/$TF/wave2/"ism_head_denovo_AS_*.npz 2>/dev/null || true
done