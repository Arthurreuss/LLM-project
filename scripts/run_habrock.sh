#!/bin/bash
#SBATCH --time=5:00:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --job-name=both-models-test

# ---------------- Setup ----------------
module --force purge
module load Python/3.12.3-GCCcore-13.3.0
source $HOME/LLM-project/.venv/bin/activate

export CUDA_LAUNCH_BLOCKING=1

export MODEL_PATH="/home5/s5582253/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"
python -m scripts.finetune --model gemma --peft_type DoRA --lang de

# export MODEL_PATH="/home5/s5582253/.cache/huggingface/hub/models--google--umt5-xl/snapshots/e02ba7fcf3d6286215043111ee2fc83a9d1f18e2"
# python -m scripts.finetune --model UMT5 --peft_type DoRA --lang de



