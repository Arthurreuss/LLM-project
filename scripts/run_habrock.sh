#!/bin/bash
#SBATCH --time=1:00:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --job-name=gemma-test
#SBATCH --output=/home5/s5582253/LLM/logs/%x_%A_%a.out
#SBATCH --error=/home5/s5582253/LLM/logs/%x_%A_%a.err

# ---------------- Setup ----------------
module --force purge
module load Python/3.12.3-GCCcore-13.3.0
source $HOME/LLM-project/.venv/bin/activate

# mkdir -p $TMPDIR/project
# rsync -a --exclude '.venv' --exclude '/results/' $HOME/LLM/ $TMPDIR/project/

# mkdir -p $TMPDIR/models/gemma
# rsync -a $HOME/LLM/models_cache/models--google--gemma-3-4b-it/ $TMPDIR/models/gemma/

# mkdir -p $TMPDIR/models/UMT5
# rsync -a $HOME/LLM/models_cache/models--google--umt5-xl/ $TMPDIR/models/umt5/

# export MODEL_PATH="$TMPDIR/models/gemma/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"
# cd $TMPDIR/project
python -m scripts.finetune --model gemma --peft_type DoRA --lang de

# export MODEL_PATH="$TMPDIR/models/UMT5/snapshots/fb629ae0877fcfdfd4454c140d30b832f87a0203"
python -m scripts.finetune --model UMT5 --peft_type DoRA --lang de

# RESULT_DST="$HOME/LLM/results_test_$(date +%Y%m%d_%H%M)"
# mkdir -p "$RESULT_DST"
# rsync -a "$TMPDIR/project/results/" "$RESULT_DST/" 2>/dev/null || echo "⚠️ No results folder found."

# echo "✅ Training complete. Results saved to: $RESULT_DST"
