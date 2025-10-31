#!/bin/bash
#SBATCH --time=5:00:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1

module --force purge
module load Python/3.12.3-GCCcore-13.3.0
source $HOME/LLM-project/.venv/bin/activate

export CUDA_LAUNCH_BLOCKING=1
echo "gemma Using PEFT method: $1 on language: $2"

export MODEL_PATH="/home5/s5582253/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"
python -m scripts.finetune --model gemma --peft_type $1 --lang $2