#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=eb2_wave2
#SBATCH --output=logs/eb2_wave2_%j.log
#SBATCH --error=logs/eb2_wave2_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# WAVE-2 interpretability extraction -- ISM (trunk + twin/head), attention OPTIONAL.
# Task is auto-detected from each checkpoint's run_config.json, so ONE set of calls covers
# every arm. Coverage matrix (per TF):
#   trunk-ISM   : SFT Stage-1 regression trunk    (DO_TRUNK=1; skip if run_trunk_ism_deep did it)
#   head-ISM    : SFT ASB head  AND  no-SFT ASB head     (twin ISM on the contrast logit) [always]
#   attention   : SFT/no-SFT/RAW backbone         (DO_ATT=1 to enable; OFF by default)
#
# Usage:  TF=ctcf sbatch run_wave2_interpretability.sbatch                 (head-ISM only, default)
#         TF=ctcf DO_TRUNK=0 sbatch ...   (head-ISM only, trunk already done by run_trunk_ism_deep)
#         TF=ctcf DO_ATT=1 sbatch ...     (also extract attention)
#         defaults to ctcf if TF unset.  SEED picks which head checkpoint (default 20).
# Writes .npz files under $EXP/wave2/. Local plotting (plot_wave2_ep300.sbatch -> plot_saliency_tracks.py) reads them.
# =============================================================================
set -euo pipefail
mkdir -p logs

module purge
module load StdEnv
module load miniconda
conda activate eb2

TF="${TF:-ctcf}"
SEED="${SEED:-20}"
NW="${NW:-300}"                    # windows per trunk-ISM extraction (peak & background)
HNW="${HNW:-300}"                  # loci per AS/non-AS group for head-ISM (depth-ranked).
DO_TRUNK="${DO_TRUNK:-1}"          # 1 = run trunk-ISM here. Set 0 if run_trunk_ism_deep.sbatch
                                   # (NW=1000) already produced ism_trunk_{peak,background}.npz.
DO_ATT="${DO_ATT:-0}"             # 0 = SKIP attention (default). Set 1 to also extract att_*.npz.
DO_ALT="${DO_ALT:-1}"             # 1 = both ref+alt baselines (16 head npz). 0 = ref only (8 npz),
                                   # which lets HNW go ~2x deeper for the same wall time.
                                   # N>=300 gives ~4 sigma peak-vs-baseline density separation
                                   # (below ~200 the per-window density SE swamps a real bump).

REPO=$HOME/entexBERT-2
export PYTHONPATH=$REPO/src:${PYTHONPATH:-}
RAW=$REPO/DNABERT-2-117M-attention
REF=$HOME/reference_genome/hg38.fa
ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/$TF
OUT=$EXP/wave2; mkdir -p "$OUT"
cd "$REPO"

# ---- checkpoints (match run_<tf>_replicates.sbatch layout) ------------------
TRUNK=$EXP/stage1_trunk/runs/reg                       # regression -> trunk-ISM + attention
SFT_HEAD=$EXP/stage2_sft/runs/clf_s20_seed${SEED}      # classification -> head-ISM + attention
NOSFT_HEAD=$EXP/stage2_nosft/runs/clf_s20_seed${SEED}  # classification -> head-ISM + attention

# ---- window sources ---------------------------------------------------------
# trunk-ISM / attention on binding peaks: the Stage-1 test windows (peak rows, ranked by signal).
BIND_WINDOWS=$DATA/${TF}_stage1/test.csv
# head-ISM on ASB windows: built fresh from BOTH eval sets (ADASTRA + EN-TEx), split AS/non-AS,
# so the figures match the Wave-1 fig_E2 2x2 structure -- NOT the pooled Stage-2 test split.
ADASTRA=$DATA/${TF}_adastra_evalset.csv
[ -f "$ADASTRA" ] || ADASTRA=$DATA/${TF}_adastra_evalset.csv.gz
HETSNV=$HOME/palmer_scratch/entex_data/hetSNVs.tsv
ASSAY_UP=$(echo "$TF" | tr '[:lower:]' '[:upper:]')     # CTCF / EP300
AWDIR=$OUT/asb_windows; mkdir -p "$AWDIR"
ADASTRA_WIN=$AWDIR/${TF}_asb_ism_windows_adastra.csv
ENTEX_WIN=$AWDIR/${TF}_asb_ism_windows_entex.csv

echo ""; echo "=== build AS/non-AS ASB windows (ADASTRA + EN-TEx) ==="
python -m entexbert2.build_asb_ism_windows --ref_fasta "$REF" --tf_label "$TF" \
    --adastra_csv "$ADASTRA" --hetsnv_tsv "$HETSNV" --assay "$ASSAY_UP" \
    --left_bp 128 --right_bp 128 --min_total_reads 1 --outdir "$AWDIR" || \
    echo "[warn] window build failed; head-ISM steps will skip"

echo "=== Wave-2 interpretability : TF=$TF seed=$SEED windows=$NW ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
for f in "$BIND_WINDOWS" "$ADASTRA_WIN" "$ENTEX_WIN"; do
  [ -f "$f" ] || echo "[warn] missing window source $f (its steps will be skipped)"
done

run_ism () {  # ckpt_dir  windows_csv  seq_col  tag  [feature_keep]  [twin_baseline]
  local CK="$1" WIN="$2" SC="$3" TAG="$4" FK="${5:-}" TB="${6:-}"
  if [[ ! -f "$CK/pytorch_model.bin" || ! -f "$WIN" ]]; then
    echo "[skip ism:$TAG] missing ckpt or windows ($CK , $WIN)"; return 0
  fi
  local TBFLAG=""; [[ -n "$TB" ]] && TBFLAG="--twin_baseline $TB"
  local FKFLAG=""; [[ -n "$FK" ]] && FKFLAG="--feature_keep $FK"
  echo ""; echo "--- ISM: $TAG ${FK:+[$FK]} ${TB:+(baseline=$TB)} ---"
  python -m entexbert2.ism_saliency --checkpoint_dir "$CK" --windows_csv "$WIN" \
      --seq_col "$SC" --n_windows "$NW" $FKFLAG $TBFLAG --batch_size 128 --device cuda \
      --out "$OUT/ism_${TAG}.npz"
}

run_head_ism () {  # ckpt_dir  windows_csv  set_label  as_keep(AS|nonAS)  arm  baseline(ref|alt)
  local CK="$1" WIN="$2" SET="$3" KEEP="$4" ARM="$5" TB="$6"
  if [[ ! -f "$CK/pytorch_model.bin" || ! -f "$WIN" ]]; then
    echo "[skip head-ism:${ARM}_${SET}_${KEEP}_${TB}] missing ckpt or windows"; return 0
  fi
  echo ""; echo "--- head-ISM: arm=$ARM set=$SET label=$KEEP baseline=$TB ---"
  # rank each AS/non-AS group by read depth (deepest = best-powered) and take the top HNW loci.
  python -m entexbert2.ism_saliency --checkpoint_dir "$CK" --windows_csv "$WIN" \
      --seq_col sequence1 --partner_col sequence2 \
      --feature_col as_label --feature_keep "$KEEP" --feature_exact --twin_baseline "$TB" \
      --rank_col total_reads --n_windows "$HNW" --batch_size 128 --device cuda \
      --out "$OUT/ism_head_${ARM}_${SET}_${KEEP}_${TB}.npz"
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

# ---- ISM ----------------------------------------------------------------
# trunk binding-ISM (mu), split peak vs background -> the saliency analog of Fig E1.
# peak windows should show a central motif bump; background should be flat.
# NOTE: run_trunk_ism_deep.sbatch writes the SAME files at NW=1000 (deeper, needed for de novo).
# If you ran that, set DO_TRUNK=0 here to avoid overwriting the deep npz with a shallow one.
if [[ "$DO_TRUNK" == "1" ]]; then
  run_ism "$TRUNK" "$BIND_WINDOWS" "sequence" "trunk_peak"       "peak"
  run_ism "$TRUNK" "$BIND_WINDOWS" "sequence" "trunk_background" "background"
else
  echo "[skip trunk-ISM] DO_TRUNK=0 (using ism_trunk_*.npz from run_trunk_ism_deep.sbatch)"
fi

# head-ISM: fan out over {ADASTRA,EN-TEx} x {AS,nonAS} x {sft,nosft head} x baselines
# Baselines: ref (primary) always; alt (supplementary) only when DO_ALT=1.
#   DO_ALT=1 -> 16 npz/TF (ref+alt);  DO_ALT=0 -> 8 npz/TF (ref only, lets HNW go ~2x deeper).
BASELINES="ref"; [[ "$DO_ALT" == "1" ]] && BASELINES="ref alt"
for SET in adastra entex; do
  WIN=$ADASTRA_WIN; [[ "$SET" == entex ]] && WIN=$ENTEX_WIN
  for KEEP in AS nonAS; do
    for TB in $BASELINES; do
      run_head_ism "$SFT_HEAD"   "$WIN" "$SET" "$KEEP" "sft"   "$TB"
      run_head_ism "$NOSFT_HEAD" "$WIN" "$SET" "$KEEP" "nosft" "$TB"
    done
  done
done

# ---- ATTENTION (head-independent) ---------------------------------------
# SKIPPED by default (DO_ATT=0). Attention mean is flat across arms (no-SFT byte-identical to raw);
# not part of the current figure set. Set DO_ATT=1 to extract att_*.npz anyway.
if [[ "$DO_ATT" == "1" ]]; then
  run_att --checkpoint_dir "$SFT_HEAD"   "$BIND_WINDOWS" "sequence" "sft"     # SFT backbone
  run_att --checkpoint_dir "$NOSFT_HEAD" "$BIND_WINDOWS" "sequence" "nosft"   # no-SFT backbone
  run_att --raw_model      "$RAW"        "$BIND_WINDOWS" "sequence" "raw"     # raw pretrained baseline
else
  echo "[skip attention] DO_ATT=0 (attention not in the current figure set)"
fi

echo ""; echo "[done] wave-2 npz under $OUT :"
ls -la "$OUT"/*.npz 2>/dev/null || true
echo "Next: sbatch analysis/plot_wave2_ep300.sbatch (renders figC/figG/figD from these .npz)."