#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=eb2asb_prep
#SBATCH --output=logs/eb2asb_prep_%j.log
#SBATCH --error=logs/eb2asb_prep_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# PREP — build ALL model inputs for the clean-code replicate round, ONCE, into datasets/.
# Downstream training jobs (run_ctcf_replicates.sbatch / run_ep300_replicates.sbatch) depend on
# this via  sbatch --dependency=afterok:<prep_jobid>  so the build cost is paid a single time.
#
# Builds, for BOTH TFs (CTCF, EP300):
#   * Stage-1 binding windows (single-track mean, ref_single)      -> datasets/<tf>_stage1/
#   * betabinom_counts table (per-locus AS read counts + label)    -> datasets/<tf>_betabinom_counts.csv
#   * Stage-2 ASB hap_pair inputs (as_class, betabinom source)     -> datasets/<tf>_stage2/
# Verifies the ADASTRA evalsets + benchmark CSVs are present (used at scoring time, not built here).
#
# No training here; GPU requested only because run_experiment imports torch. Short (~30-60 min).
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

# ---- paths ------------------------------------------------------------------
REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
MODEL=$REPO/DNABERT-2-117M-attention
REF=$HOME/reference_genome/hg38.fa
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv

ASB=$HOME/palmer_scratch/entexbert2-asb
CFG=$ASB/configs
DATA=$ASB/datasets
mkdir -p "$DATA"
cd "$REPO"

# ---- preflight --------------------------------------------------------------
echo "=== preflight ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
# repo must be the clean base-head checkout (fail fast on a stale/broken checkout)
python -c "import entexbert2.finetune_entexbert2" \
  || { echo "FATAL: finetune_entexbert2 will not import (line-75 indent fix landed?)"; exit 1; }
python -c "import entexbert2.run_experiment as R; ks=set(R.ROW_SOURCE_BUILDERS); assert {'multi_tissue_peak','betabinom_counts'} <= ks, ks; assert 'as_class' in R.LABEL_BUILDERS; print('  repo OK: row sources', sorted(ks))"
for f in "$MODEL" "$REF" "$HETSNV" \
         "$CFG/ctcf_stage1_binding.yaml" "$CFG/ep300_stage1_binding.yaml" \
         "$CFG/ctcf_stage2_asb.yaml"     "$CFG/ep300_stage2_asb.yaml"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }; echo "  found: $f"
done
# ADASTRA evalsets + benchmark CSVs live in datasets/ (scoring inputs). CTCF is UNZIPPED (.csv).
for f in "$DATA/ctcf_adastra_evalset.csv" "$DATA/ep300_adastra_evalset.csv.gz" \
         "$DATA/ctcf_benchmark_reference_auroc.csv" "$DATA/ep300_benchmark_reference_auroc.csv"; do
  [ -e "$f" ] || echo "  WARN: scoring input not found (needed at score time): $f"
done

# ---- per-TF build -----------------------------------------------------------
build_tf () {
  local TF="$1"; local ASSAY="$2"
  echo ""; echo "############ BUILD $TF ############"

  # Stage-1 binding windows (single-track mean, ref_single)
  local S1="$DATA/${TF}_stage1"
  if [[ -f "$S1/train.csv" && -f "$S1/test.csv" ]]; then
    echo "[$TF S1] reuse $S1"
  else
    python -m entexbert2.run_experiment "$CFG/${TF}_stage1_binding.yaml" \
        --ref_fasta "$REF" --output_dir "$S1"
  fi
  python - <<PY
import pandas as pd, os
d=pd.read_csv(os.path.join("$S1","train.csv"), nrows=20)
assert "sequence" in d.columns and "binding_label_raw" in d.columns, list(d.columns)[:8]
print(f"[$TF S1] OK train cols: sequence + binding_label_raw present")
PY

  # betabinom_counts table (per-locus AS read counts + binary label)
  local COUNTS="$DATA/${TF}_betabinom_counts.csv"
  if [[ -f "$COUNTS" ]]; then
    echo "[$TF counts] reuse $COUNTS"
  else
    python build_betabinom_counts.py --hetsnv_tsv "$HETSNV" \
        --assay "$ASSAY" --min_total_reads 20 --out "$COUNTS"
  fi

  # Stage-2 ASB hap_pair inputs (as_class, betabinom source)
  local S2="$DATA/${TF}_stage2"
  if [[ -f "$S2/train.csv" && -f "$S2/test.csv" ]]; then
    echo "[$TF S2] reuse $S2"
  else
    python -m entexbert2.run_experiment "$CFG/${TF}_stage2_asb.yaml" \
        --ref_fasta "$REF" --output_dir "$S2"
  fi
  python - <<PY
import pandas as pd, os
d=pd.read_csv(os.path.join("$S2","train.csv"), nrows=20)
need={"sequence1","sequence2"}
assert need <= set(d.columns), (need, list(d.columns)[:10])
print(f"[$TF S2] OK train has hap_pair sequence1/sequence2 + label")
PY
  echo "[$TF] BUILD DONE"
}

build_tf ctcf  CTCF
build_tf ep300 EP300

echo ""
echo "============================================================"
echo " PREP COMPLETE. Inputs under $DATA :"
echo "   {ctcf,ep300}_stage1/  {ctcf,ep300}_stage2/  {ctcf,ep300}_betabinom_counts.csv"
echo " Now submit training (they depend on THIS job):"
echo "   pjid=\$(sbatch --parsable prep_build_inputs.sbatch)"
echo "   sbatch --dependency=afterok:\$pjid run_ctcf_replicates.sbatch"
echo "   sbatch --dependency=afterok:\$pjid run_ep300_replicates.sbatch"
echo "============================================================"
