#!/bin/bash
#SBATCH --time=5:00:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1

module --force purge
module load Python/3.12.3-GCCcore-13.3.0
source $HOME/LLM-project/.venv/bin/activate

export CUDA_LAUNCH_BLOCKING=1
echo "UMT5 Using PEFT method: $1 on language: $2"

export MODEL_PATH="/home5/s5582253/.cache/huggingface/hub/models--google--umt5-xl/snapshots/e02ba7fcf3d6286215043111ee2fc83a9d1f18e2"
python -m scripts.finetune --model UMT5 --peft_type $1 --lang $2

