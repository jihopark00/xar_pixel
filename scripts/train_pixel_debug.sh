#!/bin/bash
# Debug training script for xAR Pixel models (single image overfitting)
# Usage: bash scripts/train_pixel_debug.sh

# Wandb configuration
wandb_key="4ab8d4a0db9aec6c80956ccf58616de15392a463"
wandb_project="ssl2gen"
wandb_entity="qkrwlgh0314"

# Dataset options: cifar10-hf, tiny-imagenet-hf, mnist-hf, imagenet
dataset="tiny-imagenet-hf"
run_name="xar_pixel_tiny_256_debug"

# Debug mode: single image overfitting
torchrun --nnodes=1 --nproc_per_node=1 --master_port=29501 main_mar_pixel.py \
    --config "configs/xar_base_256.yaml" \
    --batch_size 1 \
    --epochs 400 \
    --blr 1e-4 \
    --warmup_epochs 0 \
    --num_workers 4 \
    --eval_freq 1 \
    --eval_bsz 4 \
    --cfg 3.0 \
    --save_last_freq 1 \
    --dataset "${dataset}" \
    --output_dir "ho" \
    --run_name "${run_name}" \
    --online_eval \
    --debug_one_image
    # --wandb_key "${wandb_key}" \
    # --wandb_project "${wandb_project}" \
    # --wandb_entity "${wandb_entity}" \
