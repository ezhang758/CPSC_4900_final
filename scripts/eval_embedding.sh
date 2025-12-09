#!/bin/bash

#SBATCH --job-name=delta1_embed
#SBATCH --output=delta1_embed.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=ALL   
#SBATCH --mail-user=ellen.zhang@yale.edu 
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --mem-per-cpu=100G
#SBATCH --partition=gpu
#SBATCH --time=2:00:00
date;hostname;pwd

module load miniconda
conda deactivate
conda activate cell2sentence

python -u ../eval_embedding.py \
    --experiment_name 0 \
    --base_output_dir /vast/palmer/scratch/dijk/ez252/Training_Runs \
    --checkpoint /home/ez252/palmer_scratch/Training_Runs/2025-12-01_20-30-06_delta1_Qwen3-1.7B/checkpoint-8300 \
    --per_device_batch_size 1 
