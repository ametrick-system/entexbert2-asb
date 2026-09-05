#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=eb2_ep300_accesstrunk_diag
#SBATCH --output=logs/eb2_ep300_accesstrunk_diag_%j.log
#SBATCH --error=logs/eb2_ep300_accesstrunk_diag_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# ACCESSIBILITY-TRUNK -> EP300 ASB  (Tier-D, cell 2) -- DIAGNOSTIC PASS (~1.5h)
# Single seed, ADASTRA-only (primary metric). Full 3-seed + hetSNV = run_dnase_accesstrunk_ep300_asb.sbatch.
# REUSES the SAME DNase accessibility trunk trained for the CTCF cell (ENC-002 DNase,
#   experiments/ctcf_accesstrunk/stage1_trunk/runs/reg). That trunk is REF-SEQUENCE based
#   (genotype-agnostic), so reusing it across donors/TFs is clean; and the primary EP300 eval
#   (ADASTRA) is cross-cell-type / donor-agnostic anyway. One accessibility trunk transferring to
#   BOTH CTCF and EP300 ASB is the "general regulatory-grammar engine" claim.
#
# EP300 is the mechanistically opposite case to CTCF: no DBD, cofactor/enhancer-driven, binding
# trunk near-floor (~0.54 ADASTRA). If broad accessibility grammar helps ASB anywhere, it's here.
#   HEADLINE: arm-B AUROC here vs the EP300 BINDING-trunk SFT from run_ep300_replicates.sbatch.
#
# Only arm (B): SFT(accessibility trunk) -> frozen EP300 ASB head, seeds 20/21/22 -> score.
# NO trunk retrain, NO new download, NO new build (reuses trunk + datasets/ep300_stage2).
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
EXP=$ASB/experiments/ep300_accesstrunk_diag   # SEPARATE dir (diagnostic)
mkdir -p "$EXP"
ASSAY=EP300
ADASTRA=$DATA/ADASTRA/ep300_adastra_evalset.csv.gz    # new ADASTRA location convention
REFCSV=$DATA/ADASTRA/ep300_benchmark_reference_auroc.csv
S2_DATA=$DATA/ep300_stage2                            # EXISTING EP300 ASB inputs (reused, unchanged)
# The reused DNase accessibility trunk (trained in the CTCF cell; ENC-002 DNase, ref-seq/genotype-agnostic):
TRUNK=$ASB/experiments/ctcf_accesstrunk/stage1_trunk/runs/reg/pytorch_model.bin
SEEDS="20"                     # DIAGNOSTIC: single seed
S=20
cd "$REPO"

# ---- preflight --------------------------------------------------------------
echo "=== preflight (ep300 accessibility-trunk) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
python -c "import entexbert2.finetune_entexbert2, entexbert2.score_asb" \
  || { echo "FATAL: entexbert2 import failed"; exit 1; }
[ -f "$TRUNK" ] || { echo "FATAL: accessibility trunk not found: $TRUNK (run the CTCF accesstrunk job first)"; exit 1; }
[ -f "$S2_DATA/train.csv" ] || { echo "FATAL: missing EP300 Stage-2 inputs $S2_DATA (run prep_build_inputs.sbatch)"; exit 1; }
[ -f "$ADASTRA" ] || { echo "FATAL: missing EP300 ADASTRA evalset $ADASTRA"; exit 1; }
echo "trunk: $TRUNK"

# ============================================================================
# (B) SFT(accessibility) -> frozen EP300 ASB head, 3 seeds, then score
# ============================================================================
train_and_score () {
  local SEED="$1"
  local RUN=$EXP/stage2_sft/runs/clf_s${S}_seed${SEED}
  echo ""; echo "--- [ep300 accesstrunk SFT seed=$SEED] -> $RUN ---"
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
        --run_name "clf_ep300_accesstrunk_s${S}_seed${SEED}" --output_dir "$RUN"
  else echo "    reuse $RUN"; fi
  python -m entexbert2.score_asb --eval adastra --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --eval_csv "$ADASTRA" --assay "$ASSAY" ${REFCSV:+--reference_csv "$REFCSV"} \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_sft_seed${SEED}_adastra"
  # [diagnostic] hetSNV scoring SKIPPED to fit ~1.5h wall (secondary metric; ADASTRA is primary)
}

echo ""; echo "=== (B) SFT(accessibility) -> frozen EP300 ASB head (seeds $SEEDS) ==="
for SEED in $SEEDS; do train_and_score "$SEED"; done

echo ""
echo "============================================================"
echo " ACCESSIBILITY-TRUNK -> EP300 ASB ROUND COMPLETE."
echo "   SFT (B):  $EXP/score_sft_seed20_adastra*  (single seed, ADASTRA only)"
echo " Compare (B) AUROC vs the EP300 BINDING-trunk SFT (run_ep300_replicates): ADASTRA leak-free"
echo "   binding-trunk EP300 SFT was ~0.54 (near floor) -> does accessibility grammar help EP300?"
echo "============================================================"
