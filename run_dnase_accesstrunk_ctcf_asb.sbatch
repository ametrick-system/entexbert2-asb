#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=eb2_ctcf_accesstrunk
#SBATCH --output=logs/eb2_ctcf_accesstrunk_%j.log
#SBATCH --error=logs/eb2_ctcf_accesstrunk_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# ACCESSIBILITY-TRUNK -> CTCF ASB  (Tier-D intermediate-task ablation cell)
# Trains a Stage-1 DNase accessibility trunk (genome-wide open-chromatin regression, ENC-002),
# then a CTCF Stage-2 ASB head INITIALIZED FROM THAT TRUNK, and scores it. The headline number is
# arm (B) here vs the EXISTING binding-trunk SFT number from run_ctcf_replicates.sbatch:
#   "does an accessibility trunk transfer to TF-binding ASB better than a TF-specific binding trunk?"
#
# Reuses the EXISTING CTCF Stage-2 ASB inputs (datasets/ctcf_stage2) unchanged -- only the trunk the
# head is initialized from differs. no-SFT / full-FT arms are NOT repeated here (they don't use a
# trunk; take them from the CTCF replicate run).
#
# Arms:
#   (A) Stage-1 DNase accessibility trunk (ref_single regression, 257bp)     1x
#   (B) SFT(accessibility) -> frozen CTCF ASB head            seeds 20/21/22 -> score ADASTRA + hetSNV
#
# PREREQS: DNase data downloaded (download_entex_dnase.sh) to the paths in the accessibility config;
#          CTCF Stage-2 inputs already built (datasets/ctcf_stage2 from prep_build_inputs.sbatch);
#          accessibility config staged in configs/.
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
EXP=$ASB/experiments/ctcf_accesstrunk        # SEPARATE dir: do NOT clobber the binding-trunk CTCF run
mkdir -p "$EXP"
ASSAY=CTCF
ADASTRA=$DATA/ADASTRA/ctcf_adastra_evalset.csv        # new ADASTRA location convention
REFCSV=$DATA/ADASTRA/ctcf_benchmark_reference_auroc.csv
S1_CFG=$CFG/dnase_accessibility_stage1_enc002.yaml    # the accessibility trunk config
S1_DATA=$DATA/dnase_accessibility_enc002              # accessibility Stage-1 inputs (built below)
S2_DATA=$DATA/ctcf_stage2                             # EXISTING CTCF ASB inputs (reused, unchanged)
SEEDS="20 21 22"
S=20
cd "$REPO"

# ---- preflight --------------------------------------------------------------
echo "=== preflight (ctcf accessibility-trunk) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
python -c "import entexbert2.finetune_entexbert2, entexbert2.run_experiment" \
  || { echo "FATAL: entexbert2 import failed"; exit 1; }
[ -f "$S1_CFG" ] || { echo "FATAL: missing accessibility config $S1_CFG (stage it into $CFG)"; exit 1; }
[ -f "$S2_DATA/train.csv" ] || { echo "FATAL: missing CTCF Stage-2 inputs $S2_DATA (run prep_build_inputs.sbatch)"; exit 1; }
[ -f "$ADASTRA" ] || { echo "FATAL: missing ADASTRA evalset $ADASTRA"; exit 1; }
# spot-check that the DNase data the config points at is actually present
FIRST_PK=$(grep -m1 'peak_path:' "$S1_CFG" | sed -E 's/.*peak_path: *([^,}]+).*/\1/')
[ -f "$FIRST_PK" ] || { echo "FATAL: DNase peak file not found: $FIRST_PK (run download_entex_dnase.sh first)"; exit 1; }

# ---- 0. build accessibility Stage-1 inputs ----------------------------------
echo ""; echo "=== (0) build DNase accessibility Stage-1 inputs ==="
if [[ -f "$S1_DATA/train.csv" ]]; then echo "[0] reuse $S1_DATA"; else
  python -m entexbert2.run_experiment "$S1_CFG" --ref_fasta "$REF" --output_dir "$S1_DATA"
fi
[ -f "$S1_DATA/train.csv" ] || { echo "FATAL: accessibility build produced no $S1_DATA/train.csv"; exit 1; }
echo "[0] accessibility train rows: $(($(wc -l < "$S1_DATA/train.csv")-1))"

# ============================================================================
# (A) Stage-1 DNase accessibility trunk
# ============================================================================
TRUNK_DIR=$EXP/stage1_trunk/runs/reg
TRUNK=$TRUNK_DIR/pytorch_model.bin
mkdir -p "$TRUNK_DIR"
echo ""; echo "=== (A) Stage-1 accessibility trunk ==="
if [[ -f "$TRUNK" ]]; then echo "[A] reuse trunk $TRUNK"; else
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
      --run_name "dnase_accessibility_trunk_enc002" --output_dir "$TRUNK_DIR" 2>&1 | tee "$TRUNK_DIR/train.log"
fi
[ -f "$TRUNK" ] || { echo "FATAL: accessibility trunk not produced at $TRUNK"; exit 1; }
echo "[A] accessibility trunk OK -> $TRUNK  (DNase regression metrics in $TRUNK_DIR/results/)"

# ============================================================================
# (B) SFT(accessibility) -> frozen CTCF ASB head, 3 seeds, then score
# ============================================================================
train_and_score () {
  local SEED="$1"
  local RUN=$EXP/stage2_sft/runs/clf_s${S}_seed${SEED}
  echo ""; echo "--- [ctcf accesstrunk SFT seed=$SEED] -> $RUN ---"
  if [[ ! -f "$RUN/pytorch_model.bin" ]]; then
    python -m entexbert2.finetune_entexbert2 \
        --model_name_or_path "$MODEL" --data_path "$S2_DATA" \
        --task classification --input_mode hap_pair \
        --pooling_mode center_mean --center_pool_width 5 \
        --head_num_layers 2 --head_hidden_size 128 --proj_dim 128 \
        --balanced_sampler True --neff_s "$S" \
        --init_backbone_from "$TRUNK" --freeze_backbone True \
        --model_max_length 512 \
        --per_device_train_batch_size 32 --per_device_eval_batch_size 64 \
        --num_train_epochs 3 --learning_rate 1e-3 --warmup_steps 50 --weight_decay 0.01 \
        --seed "$SEED" \
        --logging_steps 20 --eval_steps 250 --save_steps 250 --save_total_limit 2 \
        --evaluation_strategy steps --load_best_model_at_end True \
        --metric_for_best_model auroc --greater_is_better True \
        --bf16 --save_model True --eval_and_save_results True \
        --run_name "clf_ctcf_accesstrunk_s${S}_seed${SEED}" --output_dir "$RUN"
  else echo "    reuse $RUN"; fi
  python -m entexbert2.score_asb --eval adastra --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --eval_csv "$ADASTRA" --assay "$ASSAY" ${REFCSV:+--reference_csv "$REFCSV"} \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_sft_seed${SEED}_adastra"
  python -m entexbert2.score_asb --eval hetsnv --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --hetsnv_tsv "$HETSNV" --assay "$ASSAY" --donors ENC-002 --matched_donor ENC-002 \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_sft_seed${SEED}_hetsnv"
}

echo ""; echo "=== (B) SFT(accessibility) -> frozen CTCF ASB head (seeds $SEEDS) ==="
for SEED in $SEEDS; do train_and_score "$SEED"; done

echo ""
echo "============================================================"
echo " ACCESSIBILITY-TRUNK -> CTCF ASB ROUND COMPLETE."
echo "   trunk (A):  $TRUNK_DIR/results/   (DNase regression quality)"
echo "   SFT (B):    $EXP/score_sft_seed{20,21,22}_{adastra,hetsnv}*"
echo " Compare (B) AUROC vs the BINDING-trunk SFT from run_ctcf_replicates.sbatch"
echo "   => does an accessibility trunk beat a TF-binding trunk for CTCF ASB?"
echo "============================================================"
