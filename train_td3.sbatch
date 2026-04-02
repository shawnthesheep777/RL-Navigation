#!/bin/bash
#SBATCH --job-name=ppo_car_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=ppo_train_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=bdavis382@gatech.edu

cd $SLURM_SUBMIT_DIR

# Load environment
module load anaconda3
source ~/.bashrc
conda activate bullet_env

echo "Running on $HOSTNAME"
nvidia-smi

# Run training
python -m src.train.train_td3