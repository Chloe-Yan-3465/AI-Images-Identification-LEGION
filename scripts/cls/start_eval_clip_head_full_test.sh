#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/LEGION
export OMP_NUM_THREADS=8
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
mkdir -p eval_runs/clip_head_latest_full_test_seed20261108

/root/autodl-tmp/conda/envs/legion/bin/python -u scripts/cls/eval_clip_head_groups.py \
  --model-path /root/autodl-tmp/models/clip-vit-large-patch14-336 \
  --checkpoint training_runs/clip_head_progan_full_seed20261107/latest_head.pt \
  --manifest-dir eval_runs/clip_head_latest_seed20261108/manifests \
  --output-dir eval_runs/clip_head_latest_full_test_seed20261108 \
  --group progan_test_full --batch-size 64 --workers 8 2>&1 \
  | tee eval_runs/clip_head_latest_full_test_seed20261108/evaluation.log
