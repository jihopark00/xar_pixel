#!/bin/bash
# Training script for xAR Pixel models
# Usage: bash scripts/train_pixel.sh

# Wandb configuration
wandb_key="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"
wandb_project="ssl2gen"
wandb_entity="qkrwlgh0314"

# Dataset options: cifar10-hf, tiny-imagenet-hf, mnist-hf, imagenet
dataset="cifar10-hf"
run_name="xar_pixel_base_cifar10"

# Single GPU training
torchrun --nnodes=1 --nproc_per_node=1 --master_port=29501 main_mar_pixel.py \
    --config "configs/xar_base.yaml" \
    --batch_size 64 \
    --epochs 400 \
    --blr 1e-4 \
    --warmup_epochs 50 \
    --num_workers 8 \
    --eval_freq 20 \
    --eval_bsz 32 \
    --cfg 2.0 \
    --num_iter 50 \
    --save_last_freq 5 \
    --dataset "${dataset}" \
    --output_dir "output" \
    --run_name "${run_name}" \
    --wandb_key "${wandb_key}" \
    --wandb_project "${wandb_project}" \
    --wandb_entity "${wandb_entity}" \
    --online_eval
