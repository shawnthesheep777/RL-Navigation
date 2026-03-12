#!/bin/bash
#SBATCH --job-name=ppo_car
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=ppo_car.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=wzheng316@gatech.edu

module load anaconda3
conda activate bullet_env

cd ~/cs4641-team12

python -m src.train.train_ppo