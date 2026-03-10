#!/bin/bash
#SBATCH --job-name=ppo_car
#SBATCH --partition=coc-ice-long     # longer queue with ~8h max
#SBATCH --gres=gpu:1                  # number of GPUs
#SBATCH --cpus-per-task=16           # number of CPU cores
#SBATCH --mem=64G                    # RAM
#SBATCH --time=08:00:00               # request ~8 hours
#SBATCH --output=ppo_car_long.out     # output log

module load anaconda3
conda activate bullet_env

cd ~/cs4641-team12

python -m src.train.train_ppo