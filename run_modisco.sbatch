#!/bin/bash
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=eb2_modisco
#SBATCH --output=logs/eb2_modisco_%j.log
#SBATCH --error=logs/eb2_modisco_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# De novo motif discovery (TF-MoDISco -> TOMTOM vs JASPAR) from entexBERT-2 ISM.
# CPU-only (no GPU) -- runs in parallel with the GPU extraction jobs. Consumes an ISM npz
# (onehot + hyp_scores), so it must run AFTER the relevant extraction step.
# Two ISM SOURCES (select with SRC):
#   trunk   : ism_trunk_peak.npz          -- motifs whose disruption changes BINDING (Stage-1 trunk).
#             Use PEAK (background has no motif). CTCF should recover CTCF; EP300 -> cofactors.
#   head_as : ism_head_denovo_AS.npz      -- motifs whose disruption changes the ALLELIC CONTRAST
#             (Stage-2 twin head, AS loci only). "what sequence features drive ASB", not just binding.
#   both    : run trunk then head_as.
# MoDISco wants ~1000 windows for stable seqlets -- run the feeding extraction at N~1000
# (trunk: NW=1000; head_as: the separate high-N run_wave2_headism_denovo.sbatch, HNW~1000).
# Usage:  SRC=trunk   sbatch run_modisco.sbatch            (both TFs, trunk)
#         SRC=head_as TFS="ctcf" sbatch run_modisco.sbatch (CTCF AS-head)
#         SRC=both    sbatch run_modisco.sbatch
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
# IMPORTANT: MoDISco/memelite need CURRENT numba. The training env eb2 (torch-pinned old numba)
# CANNOT JIT memelite (float("-inf") TypingError). Use a separate py3.11 + modisco-lite env.
# Set MODISCO_ENV to that env name; this refuses to run in eb2.
MODISCO_ENV="${MODISCO_ENV:-}"
if [[ -z "$MODISCO_ENV" || "$MODISCO_ENV" == "eb2" ]]; then
  echo "FATAL: set MODISCO_ENV to a current-numba conda env with modisco-lite + memelite + h5py"
  echo "       (NOT eb2 -- its old numba cannot compile memelite). e.g.:"
  echo "         conda create -n modisco python=3.11 && conda run -n modisco pip install modisco-lite h5py"
  echo "         MODISCO_ENV=modisco sbatch run_modisco.sbatch"
  exit 1
fi
conda activate "$MODISCO_ENV"
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/numba_cache_$USER}
mkdir -p "$NUMBA_CACHE_DIR"

TFS="${TFS:-ctcf ep300}"
SRC="${SRC:-trunk}"                # trunk | head_as | both
SETS="${SETS:-adastra entex}"     # for head_as: which eval-set npz to discover on (space list)
REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
JASPAR=$DATA/jaspar2024_core_vert_pfms.json
DISCOVER=/home/asm242/entexBERT-2/src/entexbert2/analysis/modisco_discover.py
cd "$REPO"

[ -f "$DISCOVER" ] || { echo "FATAL: missing $DISCOVER"; exit 1; }
[ -f "$JASPAR" ]   || { echo "FATAL: missing $JASPAR"; exit 1; }

case "$SRC" in
  trunk)   SRCS="trunk" ;;
  head_as) SRCS="head_as" ;;
  both)    SRCS="trunk head_as" ;;
  *) echo "FATAL: SRC must be trunk|head_as|both (got '$SRC')"; exit 1 ;;
esac

# Build the job list: each entry is "tag|npz|window". trunk is one job; head_as fans over SETS
# (per-eval-set npz). head-ISM is variant-centered (single hotspot) so a smaller sliding window
# clusters the local motif better (15 vs 21 for the trunk's full motif).
JOBS=()
for S in $SRCS; do
  if [[ "$S" == trunk ]]; then
    JOBS+=("trunk|ism_trunk_peak.npz|21")
  else
    for SET in $SETS; do
      JOBS+=("head_as_${SET}|ism_head_denovo_AS_${SET}.npz|15")
    done
  fi
done

for TF in $TFS; do
  for J in "${JOBS[@]}"; do
    TAG="${J%%|*}"; REST="${J#*|}"; NPZ="${REST%%|*}"; WIN="${REST##*|}"
    echo ""; echo "############ MoDISco : $TF [$TAG] ############"
    OUT=$ASB/experiments/$TF/wave2
    ISM=$OUT/$NPZ
    if [[ ! -f "$ISM" ]]; then
      echo "[skip $TF/$TAG] missing ISM $ISM -- run the feeding extraction first"; continue
    fi
    MODOUT=$OUT/modisco_${TF}_${TAG}; mkdir -p "$MODOUT"
    echo "=== TF-MoDISco + TOMTOM: $TF [$TAG] ($ISM) ==="
    python "$DISCOVER" --ism "$ISM" --jaspar "$JASPAR" --out "$MODOUT" \
        --sliding_window_size "$WIN" --min_metacluster_size 100 \
        --max_seqlets 20000 --top_hits 5
  done
done

echo ""; echo "[done] MoDISco results:"
for TF in $TFS; do
  for J in "${JOBS[@]}"; do
    TAG="${J%%|*}"
    f=$ASB/experiments/$TF/wave2/modisco_${TF}_${TAG}/discovered_motifs.json
    [ -f "$f" ] && echo "  $f" || echo "  (none for $TF/$TAG)"
  done
done