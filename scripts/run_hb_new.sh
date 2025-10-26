#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --job-name=gemma-umt5-train-test
#SBATCH --mem=128000

module --force purge
module load Python/3.12.3-GCCcore-13.3.0
source "$HOME/LLM-project/.venv/bin/activate"

# Gemma run
export MODEL_PATH="$HOME/LLM-project/models/llms/google/gemma"
python -m scripts.finetune --model gemma --peft lora --language en

# UMT5 run
export MODEL_PATH="$HOME/LLM-project/models/llms/google/umt5"
python -m scripts.finetune --model umt5 --peft lora --language en
