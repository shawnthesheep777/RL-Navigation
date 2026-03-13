#!/bin/bash
#SBATCH --job-name=ppo_car
#SBATCH --partition=ice-cpu       # CPU partition
#SBATCH --cpus-per-task=16         # use 16 CPU cores
#SBATCH --mem=32G                  # adjust memory as needed
#SBATCH --time=04:00:00
#SBATCH --output=ppo_car_cpu.out

module load anaconda3
conda activate bullet_env

cd ~/cs4641-team12

python -m src.train.train_ppo