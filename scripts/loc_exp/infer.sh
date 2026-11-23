#!/usr/bin/env bash
set -e
export PYTHONPATH=/root/autodl-tmp/LEGION${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
python scripts/loc_exp/infer.py \
       --hf_model_path "${LEGION_LOCALIZATION_MODEL:-/root/autodl-tmp/models/legion_LE}" \
       --image_dir "${LEGION_INPUT_DIR:-/root/autodl-tmp/LEGION/inference_data}" \
       --output_dir "${LEGION_OUTPUT_DIR:-/root/autodl-tmp/LEGION/outputs/inference}" \
       --max_tokens_new 256 \
       --batch_size_per_gpu 1 \
       --num_workers 0 \
       --gpu_memory_fraction 0.90 "${@}"
