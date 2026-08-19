#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --job-name=eb2asb_ep300
#SBATCH --output=logs/eb2asb_ep300_%j.log
#SBATCH --error=logs/eb2asb_ep300_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# EP300 REPLICATE ROUND (clean base-head code).  Four arms, s=20 fixed (no sweep).
#   (A) Stage-1 single-track binding trunk        1x   -> score EN-TEx test (tissue-avg AUROC)
#   (B) SFT   -> frozen distance head    seeds 20/21/22 -> score EN-TEx hetSNV + ADASTRA
#   (C) no-SFT-> frozen distance head    seeds 20/21/22 -> score EN-TEx hetSNV + ADASTRA
#   (D) no-SFT-> full fine-tune + head            1x   -> score EN-TEx hetSNV + ADASTRA
# SFT = the Stage-1 binding trunk supervised-fine-tuned backbone (init_backbone_from, frozen).
# no-SFT = raw pretrained DNABERT-2 backbone (no Stage 1). B/C isolate whether Stage-1 helps ASB;
# D asks whether full-FT substitutes for it. Depends on prep_build_inputs.sbatch (inputs in datasets/).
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
EXP=$ASB/experiments/ep300
mkdir -p "$EXP"
ASSAY=EP300
ADASTRA=$DATA/ADASTRA/ep300_adastra_evalset.csv.gz
REFCSV=$DATA/ADASTRA/ep300_benchmark_reference_auroc.csv
S1_DATA=$DATA/ep300_stage1
S2_DATA=$DATA/ep300_stage2
SEEDS="20 21 22"
S=20                         # fixed n_eff saturation cap (no sweep; s=20 has won or tied every prior run)
cd "$REPO"

# ---- preflight --------------------------------------------------------------
echo "=== preflight (ep300) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
python -c "import entexbert2.finetune_entexbert2" || { echo "FATAL: finetune import failed"; exit 1; }
for d in "$S1_DATA/train.csv" "$S2_DATA/train.csv"; do
  [ -f "$d" ] || { echo "FATAL: missing built input $d (run prep_build_inputs.sbatch first)"; exit 1; }
done
[ -f "$ADASTRA" ] || { echo "FATAL: missing ADASTRA evalset $ADASTRA"; exit 1; }

# ============================================================================
# (A) Stage-1 single-track binding trunk  — 1x
# ============================================================================
TRUNK_DIR=$EXP/stage1_trunk/runs/reg
TRUNK=$TRUNK_DIR/pytorch_model.bin
mkdir -p "$TRUNK_DIR"
echo ""; echo "=== (A) Stage-1 binding trunk ==="
if [[ -f "$TRUNK" ]]; then
  echo "[A] reuse trunk $TRUNK"
else
  python -m entexbert2.finetune_entexbert2 \
      --model_name_or_path "$MODEL" --data_path "$S1_DATA" \
      --input_mode ref_single --task regression --num_labels 1 \
      --pooling_mode center_mean --center_pool_width 5 \
      --head_num_layers 1 --model_max_length 512 \
      --per_device_train_batch_size 16 --gradient_accumulation_steps 8 \
      --per_device_eval_batch_size 32 \
      --num_train_epochs 3 --learning_rate 3e-5 --weight_decay 0.01 --warmup_steps 50 \
      --logging_steps 50 --eval_steps 250 --save_steps 250 \
      --evaluation_strategy steps --save_total_limit 2 --load_best_model_at_end True \
      --metric_for_best_model eval_spearman --greater_is_better True \
      --bf16 True --save_model True --eval_and_save_results True \
      --run_name "ep300_stage1_trunk" --output_dir "$TRUNK_DIR" 2>&1 | tee "$TRUNK_DIR/train.log"
fi
[ -f "$TRUNK" ] || { echo "FATAL: trunk not produced at $TRUNK"; exit 1; }
echo "[A] trunk OK -> $TRUNK  (EN-TEx test regression metrics in $TRUNK_DIR/results/)"

# ============================================================================
# Shared: train one Stage-2 arm at seed, then score EN-TEx (hetsnv) + ADASTRA
# args: ARM  SEED  INIT_FLAGS  FREEZE_FLAGS  LR
# ============================================================================
train_and_score () {
  local ARM="$1" SEED="$2" INIT="$3" FREEZE="$4" LR="$5"
  local RUN=$EXP/stage2_${ARM}/runs/clf_s${S}_seed${SEED}
  echo ""; echo "--- [ep300:$ARM seed=$SEED] Stage-2 (s=$S, lr=$LR) -> $RUN ---"
  if [[ ! -f "$RUN/pytorch_model.bin" ]]; then
    python -m entexbert2.finetune_entexbert2 \
        --model_name_or_path "$MODEL" --data_path "$S2_DATA" \
        --task classification --input_mode hap_pair \
        --pooling_mode center_mean --center_pool_width 5 \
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
        --run_name "clf_ep300_${ARM}_s${S}_seed${SEED}" --output_dir "$RUN"
  else
    echo "    reuse $RUN"
  fi
  # score: ADASTRA (leak-free) + EN-TEx hetSNV (per-tissue, leak-free)
  python -m entexbert2.score_asb --eval adastra --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --eval_csv "$ADASTRA" --assay "$ASSAY" ${REFCSV:+--reference_csv "$REFCSV"} \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_seed${SEED}_adastra"
  python -m entexbert2.score_asb --eval hetsnv --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --hetsnv_tsv "$HETSNV" --assay "$ASSAY" --donors ENC-001 --matched_donor ENC-001 \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_seed${SEED}_hetsnv"
}

# ============================================================================
# (B) SFT -> frozen head, 3 seeds
# ============================================================================
echo ""; echo "=== (B) SFT -> frozen head (seeds $SEEDS) ==="
for SEED in $SEEDS; do
  train_and_score "sft" "$SEED" "--init_backbone_from $TRUNK" "--freeze_backbone True" "1e-3"
done

# ============================================================================
# (C) no-SFT -> frozen head, 3 seeds  (raw pretrained backbone, frozen)
# ============================================================================
echo ""; echo "=== (C) no-SFT -> frozen head (seeds $SEEDS) ==="
for SEED in $SEEDS; do
  train_and_score "nosft" "$SEED" "" "--freeze_backbone True" "1e-3"
done

# ============================================================================
# (D) no-SFT -> full fine-tune + head, 1x  (raw pretrained, UNFROZEN, lower LR)
# ============================================================================
echo ""; echo "=== (D) no-SFT -> full-FT (seed 20) ==="
train_and_score "nosft_ft" "20" "" "" "2e-5"

echo ""
echo "============================================================"
echo " EP300 REPLICATE ROUND COMPLETE."
echo "   trunk (A):     $TRUNK_DIR/results/   (EN-TEx test regression)"
echo "   SFT (B):       $EXP/score_sft_seed{20,21,22}_{adastra,hetsnv}*"
echo "   no-SFT (C):    $EXP/score_nosft_seed{20,21,22}_{adastra,hetsnv}*"
echo "   no-SFT-FT (D): $EXP/score_nosft_ft_seed20_{adastra,hetsnv}*"
echo " Compare: SFT vs no-SFT frozen-head AUROC => does Stage-1 earn its keep for ASB."
echo "============================================================"
