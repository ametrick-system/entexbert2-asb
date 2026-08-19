#!/bin/bash
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=eb2_wave2_plot
#SBATCH --output=logs/eb2_wave2_plot_%j.log
#SBATCH --error=logs/eb2_wave2_plot_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# WAVE-2 EP300 interpretability FIGURES (CPU only) from the .npz produced by
# run_wave2_interpretability.sbatch. Renders 10 figures into figures/wave2/:
#   Fig C   trunk binding saliency        : ism_trunk.npz            (1)
#   Fig G   head AS vs non-AS             : {sft,nosft} x {adastra,entex} x {ref,alt}  (8)
#   Fig D   attention sft/no-SFT/raw      : att_{sft,nosft,raw}.npz  (1, shared windows)
# EP300 cofactor motifs: JUN, FOS, CEBPB, HNF4A (AP-1 + CEBPB recruiters + HNF4A lineage TF;
# EP300 has no intrinsic motif, so a null self-density is a real result).
#
# Usage:  sbatch plot_wave2_ep300.sbatch          (TF=ep300 hardcoded; copy+edit TF=ctcf for CTCF)
# =============================================================================
set -euo pipefail
mkdir -p logs
module purge; module load StdEnv miniconda; conda activate eb2
export NUMBA_CACHE_DIR=/tmp/numba_cache_$USER; mkdir -p "$NUMBA_CACHE_DIR"

# --- memelite/numba compat patch (idempotent; identical to Wave-1) -----------
# eb2's memelite fimo.py uses float("inf")/math.log2/math.pow inside @njit that the older numba
# (py3.8) can't typecheck -> import-time TypingError. Swap for numpy equivalents (numerically
# identical, verified). Resolve path WITHOUT importing memelite (the broken import is the problem).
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

TF="${TF:-ep300}"
REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
JASPAR=$DATA/jaspar2024_core_vert_pfms.json
W2=$ASB/experiments/$TF/wave2          # where the .npz live
FIG=$ASB/figures/wave2; mkdir -p "$FIG"
PLOT=$REPO/src/entexbert2/analysis/plot_saliency_tracks.py

# EP300 cofactor motif set (CTCF would use: CTCF,SP1,KLF4,EGR1)
if [[ "$TF" == ctcf ]]; then TFS="CTCF,SP1,KLF4,EGR1"; else TFS="JUN,FOS,CEBPB,HNF4A"; fi

for f in "$JASPAR" "$PLOT" "$W2/ism_trunk_peak.npz"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }; echo "  found: $f"
done

# ---- Fig C: trunk binding saliency, PEAK vs BACKGROUND (two tracks + per-track cofactor density).
#      peak windows carry the motif bump; background is the flat negative control. ----
if [[ -f "$W2/ism_trunk_peak.npz" && -f "$W2/ism_trunk_background.npz" ]]; then
  python "$PLOT" --tracks "peak=$W2/ism_trunk_peak.npz" "background=$W2/ism_trunk_background.npz" \
      --jaspar "$JASPAR" --tfs "$TFS" --smooth 11 --mode ism \
      --title "$TF trunk: binding-ISM saliency (peak vs background) vs cofactor motif density" \
      --out "$FIG/figC_${TF}_trunk_saliency.png"
else
  echo "[skip figC] missing ism_trunk_peak.npz or ism_trunk_background.npz"
fi

# ---- Fig G: head AS vs non-AS, per {arm x set x baseline} ----
for ARM in sft nosft; do
  for SET in adastra entex; do
    for TB in ref alt; do
      AS="$W2/ism_head_${ARM}_${SET}_AS_${TB}.npz"
      NON="$W2/ism_head_${ARM}_${SET}_nonAS_${TB}.npz"
      if [[ -f "$AS" && -f "$NON" ]]; then
        python "$PLOT" --tracks "AS=$AS" "nonAS=$NON" \
            --jaspar "$JASPAR" --tfs "$TFS" --smooth 11 --mode ism \
            --title "$TF head-ISM ($ARM, $SET, baseline=$TB): AS vs non-AS" \
            --out "$FIG/figG_${TF}_${ARM}_${SET}_${TB}.png"
      else
        echo "[skip figG] missing $AS or $NON"
      fi
    done
  done
done

# ---- Fig D: attention SFT / no-SFT / raw (shared windows -> one density curve) ----
if [[ -f "$W2/att_sft.npz" && -f "$W2/att_nosft.npz" && -f "$W2/att_raw.npz" ]]; then
  python "$PLOT" --tracks "SFT=$W2/att_sft.npz" "no-SFT=$W2/att_nosft.npz" "raw=$W2/att_raw.npz" \
      --jaspar "$JASPAR" --tfs "$TFS" --shared_windows --smooth 11 --mode attention \
      --title "$TF attention (ALiBi-free, layer -1): SFT vs no-SFT vs raw pretrained" \
      --out "$FIG/figD_${TF}_attention.png"
else
  echo "[skip figD] missing one of att_{sft,nosft,raw}.npz"
fi

echo "[done] Wave-2 $TF figures in $FIG :"
ls -la "$FIG"/fig*_${TF}_*.png 2>/dev/null || true