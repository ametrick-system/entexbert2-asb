#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --job-name=eb2_ep300_w1024_mean
#SBATCH --output=logs/eb2_ep300_w1024_mean_%j.log
#SBATCH --error=logs/eb2_ep300_w1024_mean_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# EP300 WIDE-CONTEXT + ALL-TOKEN-POOLING test: retrain Stage-1 trunk + Stage-2 ASB head
# at 1025bp (left_bp=right_bp=512) with --pooling_mode mean (masked all-token mean over the
# whole window, NOT center_mean's ~25bp SNP neighborhood). This is the ONLY variant that lets
# distal enhancer-state signal reach the readout by DIRECT pooling rather than only via attention
# into central tokens -- closes the last confound on the EP300 wide-context null.
# Requires model.py with the 'mean' pooling_mode branch (added 2026-08).
# Hypothesis: EP300 ASB is cofactor/enhancer-driven, so wider context may help
# (unlike CTCF, whose motif is local). Clean test = trunk retrained wide (Option B),
# NOT just a wide head on the frozen 257bp trunk.
#
# Split is IDENTICAL to the 257bp run (same salt) so only window width differs;
# the wider boundary_bp=512 drops a few extra bin-edge loci (unavoidable & correct).
# model_max_length 512 covers 1025bp (~210-230 BPE tokens), no tokenizer change.
#
# Arms (mirrors the 257bp SFT/no-SFT contrast, the interpretable pair):
#   (A) Stage-1 binding trunk @1025bp            1x
#   (B) SFT   -> frozen ASB head @1025bp   seeds 20/21/22
#   (C) no-SFT-> frozen ASB head @1025bp   seeds 20/21/22   (wide-context control)
# Depends on the two w1024 configs staged in $ASB/configs/.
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
DATA=$ASB/datasets
CFG=$ASB/configs
EXP=$ASB/experiments/ep300_w1024_meanpool  # SEPARATE dir: all-token mean pool wide run
mkdir -p "$EXP"
ASSAY=EP300
ADASTRA=$DATA/ADASTRA/ep300_adastra_evalset.csv.gz
REFCSV=$DATA/ep300_benchmark_reference_auroc.csv
S1_CFG=$CFG/ep300_stage1_binding_w1024.yaml
S2_CFG_RAW=$CFG/ep300_stage2_asb_w1024.yaml     # ships fold_assignment: {} (PLACEHOLDER)
S2_CFG=$DATA/ep300_stage2_asb_w1024.resolved.yaml   # built below with real held-out fold
S1_DATA=$DATA/ep300_stage1_w1024
S2_DATA=$DATA/ep300_stage2_w1024
COUNTS=$DATA/ep300_betabinom_counts.csv         # reuse the SAME counts table as the 257bp run
SEEDS="20"                       # diagnostic run: single seed (confound-check, not a 3-seed result)
S=20                             # fixed n_eff cap (matches 257bp run)
LEFT=512; RIGHT=512              # 1025bp window (scored at the SAME width -- critical)
cd "$REPO"

# ---- preflight --------------------------------------------------------------
echo "=== preflight (ep300 w1024) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
python -c "import entexbert2.finetune_entexbert2, entexbert2.run_experiment" \
  || { echo "FATAL: entexbert2 import failed"; exit 1; }
for f in "$S1_CFG" "$S2_CFG_RAW"; do
  [ -f "$f" ] || { echo "FATAL: missing config $f (stage the w1024 configs into $CFG)"; exit 1; }
done
[ -f "$ADASTRA" ] || { echo "FATAL: missing ADASTRA evalset $ADASTRA"; exit 1; }
[ -f "$COUNTS" ] || { echo "FATAL: missing $COUNTS -- run prep_build_inputs.sbatch (257bp) first so the betabinom counts + held-out fold exist"; exit 1; }

# ---- resolve held-out fold into the wide Stage-2 config -----------------------
# The static w1024 Stage-2 config ships fold_assignment: {} (placeholder). Building from it
# directly yields an EMPTY test.csv (no held-out chroms, no bin_test_frac). We inject the SAME
# held-out chromosomes the 257bp run used (deterministic: same counts table + selector args),
# so the wide split matches the narrow split and only the window width differs.
echo ""; echo "=== resolve held-out fold (match 257bp EP300 split) ==="
SELLOG=$DATA/ep300_heldout_select.log
if [[ ! -f "$SELLOG" ]]; then
  echo "[resolve] no existing $SELLOG -> regenerating (deterministic)"
  python select_heldout_chroms.py --eval_csv "$COUNTS" --label_col imbalance_significance \
      --target 0.10 --top_train_spare 2 --max_set 2 --ci_floor 100 \
      --special chrX chrY chrM chr1 --out_prefix "$DATA/ep300_heldout" | tee "$SELLOG"
else
  echo "[resolve] reuse existing $SELLOG (same fold as 257bp run)"
fi
HELDOUT=$(grep -m1 "HELD-OUT SET:" "$SELLOG" | sed -E 's/.*HELD-OUT SET: *([^ ]+).*/\1/' | tr '+' ',')
[[ -n "$HELDOUT" ]] || { echo "FATAL: no held-out chroms parsed from $SELLOG"; exit 1; }
echo "[resolve] held-out chroms = $HELDOUT"
FOLD=$(python - <<PY
chroms="$HELDOUT".split(",")
print("{" + ", ".join(f"{c}: 0" for c in chroms if c) + "}")
PY
)
FOLD="$FOLD" python - "$S2_CFG_RAW" "$S2_CFG" <<'PY'
import os, sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
fold = os.environ["FOLD"]
s2, n = re.subn(r'(?m)^(\s*fold_assignment:\s*)\{\}.*$',
                lambda m: m.group(1) + fold + "   # resolved held-out chroms (matches 257bp run)", s)
assert n == 1, f"expected exactly 1 fold_assignment line, patched {n}"
open(dst, "w").write(s2)
print(f"  resolved fold_assignment -> {fold}  ({dst})")
PY
[ -f "$S2_CFG" ] || { echo "FATAL: resolved config not written at $S2_CFG"; exit 1; }

# ---- 0. build wide inputs (run_experiment) ----------------------------------
echo ""; echo "=== (0) build wide 1025bp inputs ==="
# reuse only if BOTH train.csv AND a NON-EMPTY test.csv (>1 line) exist -- a header-only test.csv
# (the fold_assignment: {} placeholder bug) must trigger a rebuild, not a silent reuse.
have_split () { [[ -f "$1/train.csv" && -f "$1/test.csv" && $(wc -l < "$1/test.csv") -gt 1 ]]; }
if have_split "$S1_DATA"; then echo "[0] reuse $S1_DATA"; else
  rm -rf "$S1_DATA"
  python -m entexbert2.run_experiment "$S1_CFG" --ref_fasta "$REF" --output_dir "$S1_DATA"
fi
if have_split "$S2_DATA"; then echo "[0] reuse $S2_DATA"; else
  rm -rf "$S2_DATA"
  python -m entexbert2.run_experiment "$S2_CFG" --ref_fasta "$REF" --output_dir "$S2_DATA"
fi
for D in "$S1_DATA" "$S2_DATA"; do
  [ -f "$D/train.csv" ] || { echo "FATAL: build did not produce $D/train.csv"; exit 1; }
  [[ $(wc -l < "$D/test.csv" 2>/dev/null || echo 0) -gt 1 ]] \
    || { echo "FATAL: $D/test.csv empty -- held-out fold not applied (check resolved config)"; exit 1; }
done
echo "[0] split sizes: S1 test=$(($(wc -l < "$S1_DATA/test.csv")-1)) | S2 test=$(($(wc -l < "$S2_DATA/test.csv")-1)) rows"

# ============================================================================
# (A) Stage-1 binding trunk @1025bp
# ============================================================================
TRUNK_DIR=$EXP/stage1_trunk/runs/reg
TRUNK=$TRUNK_DIR/pytorch_model.bin
mkdir -p "$TRUNK_DIR"
echo ""; echo "=== (A) Stage-1 binding trunk @1025bp ==="
if [[ -f "$TRUNK" ]]; then
  echo "[A] reuse trunk $TRUNK"
else
  python -m entexbert2.finetune_entexbert2 \
      --model_name_or_path "$MODEL" --data_path "$S1_DATA" \
      --input_mode ref_single --task regression --num_labels 1 \
      --pooling_mode mean --center_pool_width 5 \
      --head_num_layers 1 --model_max_length 512 \
      --per_device_train_batch_size 16 --gradient_accumulation_steps 8 \
      --per_device_eval_batch_size 32 \
      --num_train_epochs 3 --learning_rate 3e-5 --weight_decay 0.01 --warmup_steps 50 \
      --logging_steps 50 --eval_steps 250 --save_steps 250 \
      --evaluation_strategy steps --save_total_limit 2 --load_best_model_at_end True \
      --metric_for_best_model eval_spearman --greater_is_better True \
      --bf16 True --save_model True --eval_and_save_results True \
      --run_name "ep300_stage1_trunk_w1024" --output_dir "$TRUNK_DIR" 2>&1 | tee "$TRUNK_DIR/train.log"
fi
[ -f "$TRUNK" ] || { echo "FATAL: trunk not produced at $TRUNK"; exit 1; }
echo "[A] trunk OK -> $TRUNK"

# ============================================================================
# Shared: train one Stage-2 arm at seed, then score ADASTRA + EN-TEx hetSNV
#         at the SAME 1025bp width (LEFT/RIGHT).
# ============================================================================
train_and_score () {
  local ARM="$1" SEED="$2" INIT="$3" FREEZE="$4" LR="$5"
  local RUN=$EXP/stage2_${ARM}/runs/clf_s${S}_seed${SEED}
  echo ""; echo "--- [ep300_w1024:$ARM seed=$SEED] Stage-2 @1025bp -> $RUN ---"
  if [[ ! -f "$RUN/pytorch_model.bin" ]]; then
    python -m entexbert2.finetune_entexbert2 \
        --model_name_or_path "$MODEL" --data_path "$S2_DATA" \
        --task classification --input_mode hap_pair \
        --pooling_mode mean --center_pool_width 5 \
        --head_num_layers 2 --head_hidden_size 128 --proj_dim 128 \
        --balanced_sampler True --neff_s "$S" \
        $INIT $FREEZE \
        --model_max_length 512 \
        --per_device_train_batch_size 32 --per_device_eval_batch_size 64 \
        --num_train_epochs 3 --learning_rate "$LR" --warmup_steps 50 --weight_decay 0.01 \
        --seed "$SEED" \
        --logging_steps 20 --eval_steps 250 --save_steps 250 --save_total_limit 2 \
        --evaluation_strategy steps --load_best_model_at_end True \
        --metric_for_best_model auroc --greater_is_better True \
        --bf16 --save_model True --eval_and_save_results True \
        --run_name "clf_ep300_w1024_${ARM}_s${S}_seed${SEED}" --output_dir "$RUN"
  else
    echo "    reuse $RUN"
  fi
  python -m entexbert2.score_asb --eval adastra --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --eval_csv "$ADASTRA" --assay "$ASSAY" ${REFCSV:+--reference_csv "$REFCSV"} \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp "$LEFT" --right_bp "$RIGHT" --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_seed${SEED}_adastra"
  python -m entexbert2.score_asb --eval hetsnv --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --hetsnv_tsv "$HETSNV" --assay "$ASSAY" --donors ENC-001 --matched_donor ENC-001 \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp "$LEFT" --right_bp "$RIGHT" --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_seed${SEED}_hetsnv"
}

# (B) SFT -> frozen head, 3 seeds
echo ""; echo "=== (B) SFT -> frozen ASB head @1025bp (seeds $SEEDS) ==="
for SEED in $SEEDS; do
  train_and_score "sft" "$SEED" "--init_backbone_from $TRUNK" "--freeze_backbone True" "1e-3"
done

# (C) no-SFT -> frozen head, 3 seeds (wide-context control)
echo ""; echo "=== (C) no-SFT -> frozen ASB head @1025bp (seeds $SEEDS) ==="
for SEED in $SEEDS; do
  train_and_score "nosft" "$SEED" "" "--freeze_backbone True" "1e-3"
done

echo ""
echo "============================================================"
echo " EP300 WIDE-CONTEXT (1025bp) ROUND COMPLETE."
echo "   trunk (A):  $TRUNK_DIR/results/"
echo "   SFT (B):    $EXP/score_sft_seed{20,21,22}_{adastra,hetsnv}*"
echo "   no-SFT (C): $EXP/score_nosft_seed{20,21,22}_{adastra,hetsnv}*"
echo " Compare SFT AUROC here vs the 257bp EP300 SFT run => does wider context help EP300 ASB."
echo "============================================================"
