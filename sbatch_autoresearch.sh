#!/bin/bash
# selfloop Autoresearch — SLURM batch script
# Runs on 8 × NVIDIA RTX 6000 Ada (single node) on partition bigTiger.
# Single-experiment DDP via torchrun.
#
# Usage:
#   sbatch sbatch_autoresearch.sh

#SBATCH --job-name=selfloop-autoresearch
#SBATCH --gres=gpu:rtx_6000:8
#SBATCH --time=06:00:00
#SBATCH --partition=bigTiger
#SBATCH --output=/project/inniang/selfloop/logs/autoresearch_%j.out
#SBATCH --error=/project/inniang/selfloop/logs/autoresearch_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

cd /project/inniang/selfloop
mkdir -p /project/inniang/selfloop/logs

# Shared venv used across tinyRL / tinyMI / selfloop
source /project/inniang/.venv/bin/activate

export PYTHONUNBUFFERED=1
export SELFLOOP_REQUIRE_RTX6000=1
export OMP_NUM_THREADS=4
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

echo "Job ${SLURM_JOB_ID} on $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
echo "Launching torchrun with --nproc_per_node=${NPROC_PER_NODE}"

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    train_loop.py > "logs/run_${SLURM_JOB_ID}.log" 2>&1
