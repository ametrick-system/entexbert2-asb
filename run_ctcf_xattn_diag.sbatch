#!/bin/bash
#SBATCH --partition=pi_gerstein_gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=eb2_ctcf_xattn_diag
#SBATCH --output=logs/eb2_ctcf_xattn_diag_%j.log
#SBATCH --error=logs/eb2_ctcf_xattn_diag_%j.err
#SBATCH --mail-type=END,FAIL
# =============================================================================
# CROSS-ALLELE ATTENTION DIAGNOSTIC (single seed).  Bi-encoder vs cross-encoder.
#   (BI)    --head_interaction none        -> the current pooled-distance head (0.670 covmatched baseline)
#   (XATTN) --head_interaction cross_attn  -> late symmetric cross-allele attention (anchored tokenization)
# Both arms: SAME CTCF Stage-2 split (reuse datasets/ctcf_stage2), SAME frozen SFT trunk
# (init_backbone_from), seed 20, identical head recipe. The ONLY difference is the interaction.
# Score: ADASTRA leak-free with --match_coverage (report std AND coverage-matched). Diagnostic:
# single seed, ADASTRA only (drops the slow hetSNV pass); promote to 3 seeds + hetSNV only if XATTN
# clears the 0.670 covmatched bar.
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

ASB=$HOME/palmer_scratch/entexbert2-asb
DATA=$ASB/datasets
EXP=$ASB/experiments/ctcf_xattn_diag          # SEPARATE dir; does not clobber experiments/ctcf
mkdir -p "$EXP"
ASSAY=CTCF
S2_DATA=$DATA/ctcf_stage2                      # REUSE the existing split -> only the head differs
TRUNK=$ASB/experiments/ctcf/stage1_trunk/runs/reg/pytorch_model.bin   # SAME SFT trunk as the baseline
ADASTRA=$DATA/ADASTRA/ctcf_adastra_evalset.csv
[ -f "$ADASTRA" ] || ADASTRA=$DATA/ctcf_adastra_evalset.csv           # fallback to legacy path
S=20                                           # fixed n_eff cap
SEED=20                                         # single diagnostic seed
cd "$REPO"

# ---- preflight: fail fast if the cross-attn code is not actually deployed ----
echo "=== preflight (ctcf xattn diag) ==="
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"
python -c "import entexbert2.finetune_entexbert2" || { echo "FATAL: finetune import failed"; exit 1; }
python -c "import entexbert2.anchor_tokenize, entexbert2.cross_allele_head" \
    || { echo "FATAL: anchor_tokenize / cross_allele_head not importable (push the new modules)"; exit 1; }
python -c "from entexbert2.model import entexBERT2ForSequencePrediction as M; import inspect; \
assert 'interaction' in inspect.signature(M.__init__).parameters, 'model.py missing cross-attn kwargs'" \
    || { echo "FATAL: model.py has no interaction kwarg (cross-attn not deployed)"; exit 1; }
grep -q 'head_interaction' "$REPO/src/entexbert2/finetune_entexbert2.py" \
    || { echo "FATAL: finetune_entexbert2.py has no --head_interaction flag (diff not applied)"; exit 1; }
for d in "$S2_DATA/train.csv" "$S2_DATA/test.csv"; do
  [ -f "$d" ] || { echo "FATAL: missing built input $d (build ctcf_stage2 first)"; exit 1; }
done
[ -f "$TRUNK" ]   || { echo "FATAL: missing SFT trunk $TRUNK (run the CTCF replicate round first)"; exit 1; }
[ -f "$ADASTRA" ] || { echo "FATAL: missing ADASTRA evalset (looked in datasets/ADASTRA and datasets/)"; exit 1; }

# ---- one arm: train Stage-2 head at seed 20 (frozen SFT trunk), score ADASTRA covmatched ----
# $1 = arm label; remaining args = head-interaction flags (the ONLY thing that varies).
train_arm () {
  local ARM="$1"; shift
  local HEADFLAGS="$*"
  local RUN=$EXP/stage2_${ARM}/runs/clf_s${S}_seed${SEED}
  echo ""; echo "--- [xattn-diag:$ARM] Stage-2 ($HEADFLAGS) -> $RUN ---"
  if [[ ! -f "$RUN/pytorch_model.bin" ]]; then
    python -m entexbert2.finetune_entexbert2 \
        --model_name_or_path "$MODEL" --data_path "$S2_DATA" \
        --task classification --input_mode hap_pair \
        --pooling_mode center_mean --center_pool_width 5 \
        --head_num_layers 2 --head_hidden_size 128 --proj_dim 128 \
        --balanced_sampler True --neff_s "$S" \
        $HEADFLAGS \
        --init_backbone_from "$TRUNK" --freeze_backbone True \
        --model_max_length 512 \
        --per_device_train_batch_size 32 --per_device_eval_batch_size 64 \
        --num_train_epochs 3 --learning_rate 1e-3 --warmup_steps 50 --weight_decay 0.01 \
        --seed "$SEED" \
        --logging_steps 20 --eval_steps 250 --save_steps 250 --save_total_limit 2 \
        --evaluation_strategy steps --load_best_model_at_end True \
        --metric_for_best_model auroc --greater_is_better True \
        --bf16 --save_model True --eval_and_save_results True \
        --run_name "clf_ctcf_xattndiag_${ARM}" --output_dir "$RUN"
  else
    echo "    reuse $RUN"
  fi
  [ -f "$RUN/pytorch_model.bin" ] || { echo "FATAL: $ARM head not produced at $RUN"; exit 1; }
  # score ADASTRA leak-free, standard AND coverage-matched (the honest number)
  python -m entexbert2.score_asb --eval adastra --checkpoint_dir "$RUN" --ref_fasta "$REF" \
      --eval_csv "$ADASTRA" --assay "$ASSAY" \
      --train_coords "$S2_DATA/train.meta.csv" "$S2_DATA/dev.meta.csv" --drop_leaky --match_coverage \
      --left_bp 128 --right_bp 128 --batch_size 64 --device cuda \
      --out "$EXP/score_${ARM}_adastra"
}

echo ""; echo "=== (BI) bi-encoder control (reproduces the 0.670 covmatched baseline) ==="
train_arm "bi" --head_interaction none

echo ""; echo "=== (XATTN) cross-encoder: late symmetric cross-allele attention ==="
train_arm "xattn" --head_interaction cross_attn --x_readout mean

echo ""
echo "============================================================"
echo " CROSS-ATTN DIAGNOSTIC COMPLETE."
echo "   BI:    $EXP/score_bi_adastra*        (control)"
echo "   XATTN: $EXP/score_xattn_adastra*     (test)"
echo " Read [AUROC:leak_free+covmatch] in each. XATTN must clear BI (~0.67) by more than the"
echo " ~+/-0.018 CI to justify promotion to 3 seeds + hetSNV + the native-tokenization control."
echo "============================================================"
