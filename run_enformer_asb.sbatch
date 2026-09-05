#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=enformer_asb
#SBATCH --output=logs/enformer_asb_%j.log
#SBATCH --error=logs/enformer_asb_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# FAIR RE-RUN of Enformer on entexBERT-2's OWN leak-free ADASTRA test variants (CTCF + EP300).
# enformer-pytorch (SAME published weights) -> per-variant per-track delta -> our AUROC statistic.
# Emits a 2x2 decomposition {best-track-on-test vs pre-specified-mean} x {covmatch vs not},
# so the benchmark's inflation (winner's-curse track selection + depth shortcut) is quantified
# against the fair number we place next to entexBERT-2 (~0.72 CTCF / ~0.54 EP300 leak-free).
#
# ONE-TIME env (login node, has internet):
#   conda create -n enformer python=3.11 -y && conda activate enformer
#   pip install torch --index-url https://download.pytorch.org/whl/cu118   # match cluster CUDA (11.8)
#   pip install enformer-pytorch pyfaidx pandas scikit-learn openpyxl numpy
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge; module load StdEnv miniconda
conda activate enformer

# ---- paths ------------------------------------------------------------------
ASB=$HOME/palmer_scratch/entexbert2-asb
BENCH=$HOME/entexBERT-2/src/entexbert2/analysis/bench     # where the 4 bench scripts + xlsx live
export PYTHONPATH=$BENCH:${PYTHONPATH:-}                  # so `import asb_stat` resolves
export HF_HOME=$HOME/palmer_scratch/hf_cache             # keep the ~1GB Enformer download off /home
mkdir -p "$HF_HOME"
cd "$BENCH"
REF=$HOME/reference_genome/hg38.fa
DATA=$ASB/datasets
OUT=$ASB/experiments/bench_enformer; mkdir -p "$OUT"
XLSX=$BENCH/Enformer.targets.human.xlsx

# ---- preflight --------------------------------------------------------------
echo "=== preflight ==="
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
python -c "import enformer_pytorch, pyfaidx, sklearn, openpyxl, asb_stat" \
    || { echo "FATAL: enformer env incomplete or asb_stat not on PYTHONPATH"; exit 1; }
[ -f "$REF" ]  || { echo "FATAL: missing $REF"; exit 1; }
[ -f "$XLSX" ] || { echo "FATAL: missing $XLSX"; exit 1; }

# ---- one TF: build leak-free SNP set -> predict -> score --------------------
run_tf () {
  local TF="$1"; local EVAL="$2"; local S2="$3"
  local tag; tag=$(echo "$TF" | tr 'A-Z' 'a-z')
  local SNP=$OUT/${tag}.snps.txt   LAB=$OUT/${tag}.labels.csv
  local DELTA=$OUT/${tag}.enformer_delta.tsv   DEC=$OUT/${tag}.enformer_decomp.csv
  echo ""; echo "########## $TF ##########"
  [ -f "$EVAL" ] || { echo "FATAL: missing evalset $EVAL"; exit 1; }

  python build_enformer_snpfile.py --eval_csv "$EVAL" \
      --train_coords "$S2/train.meta.csv" "$S2/dev.meta.csv" \
      --neg_ratio 3 --out_snp "$SNP" --out_labels "$LAB"

  # SMOKE: 4 variants first -> proves the model loads + output is (N x 5313) before the full run
  echo "--- smoke (4 variants) ---"
  python enformer_predict_torch.py -s "$SNP" -g "$REF" -o "$OUT/${tag}.smoke.tsv" --limit 4 --batch_size 2
  ncol=$(head -1 "$OUT/${tag}.smoke.tsv" | awk -F'\t' '{print NF}')
  [ "$ncol" -eq 5314 ] || { echo "FATAL: smoke output has $ncol cols (expect 5314 = snp+5313)"; exit 1; }
  echo "smoke OK ($ncol cols)"

  # FULL predict + score
  python enformer_predict_torch.py -s "$SNP" -g "$REF" -o "$DELTA" --batch_size 2
  python score_enformer_asb.py --delta_tsv "$DELTA" --targets_xlsx "$XLSX" \
      --labels_csv "$LAB" --tf "$TF" \
      --train_coords "$S2/train.meta.csv" "$S2/dev.meta.csv" --n_boot 1000 --out "$DEC"
  echo "[$TF] decomposition -> $DEC"
}

# CTCF evalset path (datasets/ADASTRA/ preferred, legacy fallback)
CTCF_EVAL=$DATA/ADASTRA/ctcf_adastra_evalset.csv;  [ -f "$CTCF_EVAL" ]  || CTCF_EVAL=$DATA/ctcf_adastra_evalset.csv
EP300_EVAL=$DATA/ADASTRA/ep300_adastra_evalset.csv.gz; [ -f "$EP300_EVAL" ] || EP300_EVAL=$DATA/ep300_adastra_evalset.csv.gz

run_tf CTCF  "$CTCF_EVAL"  "$DATA/ctcf_stage2"
run_tf EP300 "$EP300_EVAL" "$DATA/ep300_stage2"

echo ""
echo "============================================================"
echo " ENFORMER FAIR RE-RUN COMPLETE."
echo "   $OUT/ctcf.enformer_decomp.csv   $OUT/ep300.enformer_decomp.csv"
echo " Compare 'prespecified_mean + covmatch (leak_free)' vs entexBERT-2 (0.72 CTCF / 0.54 EP300),"
echo " and vs 'best_on_test' (the benchmark's inflated method: 0.734 CTCF / 0.596 EP300)."
echo "============================================================"
