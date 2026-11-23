#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/LEGION
export OMP_NUM_THREADS=8
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

/root/autodl-tmp/conda/envs/legion/bin/python -u scripts/cls/run_verified_progan_training.py 2>&1 \
  | tee -a training_runs/clip_head_progan_full_seed20261107/pipeline_runner.log
