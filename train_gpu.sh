#!/bin/bash
#SBATCH --job-name=ppo_car
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=ppo_car.out


module load anaconda3
conda activate bullet_env

cd ~/cs4641-team12

python -m src.train.train_ppo