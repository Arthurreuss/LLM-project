#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=llm-train
#SBATCH --array=0-11                         # 12 jobs = 2 models × 6 langs
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --mem=48G
#SBATCH --hint=nomultithread
#SBATCH --cpus-per-task=8

# ---------------- Setup ----------------
module purge
module load Python/3.12.11
source $HOME/LLM/.venv/bin/activate

# Define arrays
LANGS=("de" "en" "fr" "fi" "es" "multi")
MODELS=("gemma" "UMT5")
PEFT="LoRA"  # or DoRA

# Compute indices
MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / ${#LANGS[@]}))
LANG_INDEX=$((SLURM_ARRAY_TASK_ID % ${#LANGS[@]}))

MODEL=${MODELS[$MODEL_INDEX]}
LANG=${LANGS[$LANG_INDEX]}

echo "=== Starting training: Model=$MODEL | Lang=$LANG | PEFT=$PEFT ==="

# ---------------- Copy to scratch ----------------
mkdir -p $TMPDIR/LLM
cp -r ~/LLM/* $TMPDIR/LLM/
mkdir -p $TMPDIR/.cache/huggingface
cp -r ~/.cache/huggingface $TMPDIR/.cache/huggingface/

# point HF/Transformers to the scratch cache
export HF_HOME="$TMPDIR/.cache/huggingface"
export TRANSFORMERS_CACHE="$TMPDIR/.cache/huggingface"

cd $TMPDIR/LLM

# ---------------- Run training ----------------
python -m scripts.finetune --model "$MODEL" --peft_type "$PEFT" --lang "$LANG"

# ---------------- Copy results back ----------------
RESULT_DIR=$HOME/LLM/results_${MODEL}_${PEFT}_${LANG}_$(date +%Y%m%d_%H%M)
mkdir -p "$RESULT_DIR"
cp -r $TMPDIR/LLM/results "$RESULT_DIR/"

echo "✅ Training complete for $MODEL ($LANG) → $RESULT_DIR"
