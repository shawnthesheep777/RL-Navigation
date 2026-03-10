#!/bin/bash
#SBATCH --job-name=ppo_car
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=ppo_car.out

module load anaconda3
conda activate bullet_env

cd ~/cs4641-team12

python -m src.train.train_ppo