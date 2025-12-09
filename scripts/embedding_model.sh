#!/bin/bash

#SBATCH --job-name=baseline1_embed
#SBATCH --output=baseline1_embed.txt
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

export GEMINI_API_KEY=XXX

module load miniconda
conda deactivate
conda activate cell2sentence

python ../eval_gemini_supervised_tissue.py \
    --experiment_name baseline1 \
    --dataset_path ../c2s_datasets_cell_type/formatted_10cells_500genes \
    --base_output_dir ../results \
    --batch_size 8 \
    --embed_field model_input \
    --gemini_model models/text-embedding-004