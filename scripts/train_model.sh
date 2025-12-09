#!/bin/bash

#SBATCH --job-name=delta1
#SBATCH --output=delta1.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=ALL   
#SBATCH --mail-user=ellen.zhang@yale.edu 
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --mem-per-cpu=100G
#SBATCH --partition=gpu
#SBATCH --time=5:00:00
date;hostname;pwd

module load miniconda
conda deactivate
conda activate cell2sentence

# Single-GPU training command for full data
# python -u ../finetune.py \
# 	--experiment_name 0 \
#     --base_output_dir /vast/palmer/scratch/dijk/ez252/Training_Runs \
#     --per_device_batch_size 1 \
#     --gradient_accumulation_steps 64 \
#     --lr_scheduler_type cosine \
#     --warmup_ratio 0.03 \
#     --num_train_epochs 5 \
#     --logging_steps 50 \
#     --save_steps 100 \
#     --wandb_logging \
#     --wandb_project_name 10cells_500genes_10delta_cell_type \
#     --gradient_checkpointing \
#     --load_from_cache_file

# # Single-GPU training command for resuming a previous training run
python -u ../finetune.py \
    --experiment_name 0 \
    --base_output_dir /vast/palmer/scratch/dijk/ez252/Training_Runs \
    --checkpoint /home/ez252/palmer_scratch/Training_Runs/2025-12-01_20-30-06_delta1_Qwen3-1.7B/checkpoint-5000 \
    --per_device_batch_size 1 \
    --gradient_accumulation_steps 64 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.03 \
    --num_train_epochs 5 \
    --logging_steps 50 \
    --save_steps 100 \
    --wandb_logging \
    --loss_on_response_only \
    --wandb_project_name 10cells_500genes_10delta_cell_type \
    --gradient_checkpointing \
    --load_from_cache_file
