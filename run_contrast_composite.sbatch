#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=eb2_contrast_F
#SBATCH --output=logs/eb2_contrast_F_%j.log
#SBATCH --error=logs/eb2_contrast_F_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# Fig F -- contrast-norm ECDF + decision-axis composite (2x3: EN-TEx over ADASTRA).
# For each TF: build AS/non-AS ASB windows (both eval sets) -> dump trunk+head contrast through
# the SFT ASB head -> render the 2x3 composite. Uses the SAME ref/alt ASB windows as Fig E2 /
# head-ISM (build_asb_ism_windows), NOT the pooled Stage-2 test split.
# Usage:  sbatch run_contrast_composite.sbatch              (both TFs, both head arms sft+nosft)
#         TFS="ctcf" sbatch run_contrast_composite.sbatch       (one TF)
#         HEADS="sft" sbatch run_contrast_composite.sbatch      (SFT arm only, old behavior)
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

SEED="${SEED:-20}"
TFS="${TFS:-ctcf ep300}"
HEADS="${HEADS:-sft nosft}"      # head arms to render. sft = Stage-1->ASB head; nosft = ASB head
                                  # on raw backbone (no Stage-1). One Fig F per (TF, arm).

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
REF=$HOME/reference_genome/hg38.fa
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv
FIG=$ASB/figures/wave2; mkdir -p "$FIG"
cd "$REPO"

DUMP=/home/asm242/entexBERT-2/dump_contrast_embeddings.py
PLOT=/home/asm242/entexBERT-2/plot_contrast_composite.py
for f in "$DUMP" "$PLOT"; do [ -f "$f" ] || { echo "FATAL: missing $f"; exit 1; }; done

for TF in $TFS; do
  echo ""; echo "############ Fig F : $TF ############"
  EXP=$ASB/experiments/$TF
  OUT=$EXP/wave2; mkdir -p "$OUT"

  # --- build AS/non-AS windows (both eval sets) ---
  ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv
  [ -f "$ADASTRA" ] || ADASTRA=$DATA/ADASTRA/${TF}_adastra_evalset.csv.gz
  ASSAY_UP=$(echo "$TF" | tr '[:lower:]' '[:upper:]')
  AWDIR=$OUT/asb_windows; mkdir -p "$AWDIR"
  ADASTRA_WIN=$AWDIR/${TF}_asb_ism_windows_adastra.csv
  ENTEX_WIN=$AWDIR/${TF}_asb_ism_windows_entex.csv
  if [[ ! -f "$ADASTRA_WIN" || ! -f "$ENTEX_WIN" ]]; then
    echo "=== build AS/non-AS ASB windows ($TF) ==="
    python -m entexbert2.build_asb_ism_windows --ref_fasta "$REF" --tf_label "$TF" \
        --adastra_csv "$ADASTRA" --hetsnv_tsv "$HETSNV" --assay "$ASSAY_UP" \
        --left_bp 128 --right_bp 128 --min_total_reads 1 --outdir "$AWDIR"
  else
    echo "[reuse] ASB windows already built for $TF"
  fi

  # --- per head arm: dump contrast (trunk + head) then render its 2x3 composite ---
  # HEADS default = both arms. sft = Stage-1 -> ASB head; nosft = ASB head on raw backbone (no Stage-1).
  TF_UP=$(echo "$TF" | tr '[:lower:]' '[:upper:]')
  for ARM in $HEADS; do
    HEAD=$EXP/stage2_${ARM}/runs/clf_s20_seed${SEED}
    if [[ ! -f "$HEAD/pytorch_model.bin" ]]; then
      echo "[skip $TF/$ARM] missing head $HEAD"; continue
    fi
    E_NPZ=$OUT/contrast_${ARM}_entex.npz
    A_NPZ=$OUT/contrast_${ARM}_adastra.npz
    echo "=== dump contrast [$ARM]: EN-TEx ($TF) ==="
    python "$DUMP" --checkpoint_dir "$HEAD" --data_csv "$ENTEX_WIN" \
        --label_col as_label --device cuda --batch_size 64 --out "$E_NPZ"
    echo "=== dump contrast [$ARM]: ADASTRA ($TF) ==="
    python "$DUMP" --checkpoint_dir "$HEAD" --data_csv "$ADASTRA_WIN" \
        --label_col as_label --device cuda --batch_size 64 --out "$A_NPZ"

    echo "=== plot Fig F composite [$ARM] ($TF) ==="
    python "$PLOT" --entex_npz "$E_NPZ" --adastra_npz "$A_NPZ" \
        --tf_label "$TF_UP ($ARM)" --out "$FIG/figF_${TF}_${ARM}_contrast_composite.png"
  done
done

echo ""; echo "[done] Fig F composites in $FIG :"
ls -la "$FIG"/figF_*_contrast_composite.png 2>/dev/null || true