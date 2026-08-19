#!/bin/bash
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=eb2asb_motif_enrich
#SBATCH --output=logs/eb2asb_motif_enrich_%j.log
#SBATCH --error=logs/eb2asb_motif_enrich_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# WAVE-1 motif-enrichment figures (CPU only, no GPU, independent of the replicate runs).
# Produces 6 panels into figures/:
#   E1 peak-vs-bg binding enrichment   : CTCF, EP300   (from built Stage-1 windows; no FASTA needed)
#   E2 AS-vs-non-AS SNV enrichment     : CTCF/EP300 x {ADASTRA, EN-TEx}
# Cofactors: CTCF={CTCF,SP1,KLF4,EGR1}; EP300={JUN,FOS,CEBPB,HNF4A} (AP-1+CEBPB recruiters + HNF4A lineage TF; EP300 has no self-motif).
# Depends only on data (hg38.fa, ADASTRA evalsets, hetSNVs.tsv, built Stage-1 dirs) + JASPAR PFMs.
# =============================================================================
set -euo pipefail
mkdir -p logs
module purge; module load StdEnv miniconda; conda activate eb2
export NUMBA_CACHE_DIR=/tmp/numba_cache_$USER; mkdir -p "$NUMBA_CACHE_DIR"

# --- memelite/numba compat patch (idempotent) --------------------------------
# The memelite installed in eb2 was written for a newer numba than eb2 (py3.8) ships. Inside its
# @njit functions, fimo.py uses constructs the older numba cannot typecheck:
#   float("-inf")/float("inf")  -> TypingError: float(Literal[str])
#   math.log2 / math.pow        -> Unknown attribute 'log2'/'pow' of module math
# numpy is already imported in that file and its equivalents compile on far-older numba, so swap:
#   float("-inf")->(-numpy.inf), float("inf")->(numpy.inf), math.log2(->numpy.log2(,
#   math.pow(2, X)->2.0 ** (X). Numerically identical (verified: CTCF FIMO densities unchanged).
# Resolve the path WITHOUT importing memelite (the broken import is exactly what we're fixing).
# Idempotent: only patches while any target pattern remains; makes one .bak.
FIMO=$(python -c "import os,importlib.util as u; s=u.find_spec('memelite'); print(os.path.join(os.path.dirname(s.origin),'fimo.py') if s and s.origin else '')" 2>/dev/null || true)
if [[ -n "${FIMO:-}" && -f "$FIMO" ]] && grep -qE 'float\("-?inf"\)|math\.(log2|pow)' "$FIMO"; then
  echo "[patch] making memelite fimo.py numba-compatible in $FIMO"
  cp -n "$FIMO" "$FIMO.bak"
  sed -i -e 's/float("-inf")/(-numpy.inf)/g' \
         -e 's/float("inf")/(numpy.inf)/g' \
         -e 's/math\.pow(2, vmin - vmax)/2.0 ** (vmin - vmax)/g' \
         -e 's/math\.log2(/numpy.log2(/g' "$FIMO"
else
  echo "[patch] memelite fimo.py already compat (or not found) -- skipping"
fi
# -----------------------------------------------------------------------------

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
REF=$HOME/reference_genome/hg38.fa
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv

ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
FIG=$ASB/figures; mkdir -p "$FIG"
JASPAR=$DATA/jaspar2024_core_vert_pfms.json
SCRIPT=$REPO/src/entexbert2/analysis/plot_motif_enrichment.py

# CTCF ADASTRA was unzipped -> .csv ; EP300 still .csv.gz (pandas reads both)
CTCF_ADASTRA=$DATA/ADASTRA/ctcf_adastra_evalset.csv
EP300_ADASTRA=$DATA/ADASTRA/ep300_adastra_evalset.csv.gz

# preflight
for f in "$REF" "$HETSNV" "$JASPAR" "$SCRIPT" "$CTCF_ADASTRA" "$EP300_ADASTRA" \
         "$DATA/ctcf_stage1/train.csv" "$DATA/ep300_stage1/train.csv"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }; echo "  found: $f"
done

python "$SCRIPT" \
    --ref_fasta "$REF" --jaspar "$JASPAR" \
    --ctcf_adastra "$CTCF_ADASTRA" --ep300_adastra "$EP300_ADASTRA" \
    --hetsnv "$HETSNV" \
    --ctcf_stage1 "$DATA/ctcf_stage1" --ep300_stage1 "$DATA/ep300_stage1" \
    --flank 75 --min_total_reads 20 --fimo_threshold 1e-4 --smooth 7 \
    --outdir "$FIG" --only all

echo "[done] Motif enrichment figures in $FIG :"
ls -la "$FIG"/fig_E1_*.png "$FIG"/fig_E2_*.png 2>/dev/null || true
