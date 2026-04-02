#!/bin/bash
#SBATCH --job-name=td3_car_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=td3_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=bdavis382@gatech.edu

cd $SLURM_SUBMIT_DIR

module load anaconda3
source ~/.bashrc
conda activate bullet_env

# Create run folder
TIMESTAMP=$(date +"%Y_%m_%d_%H_%M_%S")
RUN_DIR=./logs_td3/run_${TIMESTAMP}

mkdir -p $RUN_DIR

echo "Running on $HOSTNAME"
nvidia-smi

python -m src.train.train_td3 --log_dir $RUN_DIR

# Move SLURM log into run folder
mv td3_${SLURM_JOB_ID}.out $RUN_DIR/ 2>/dev/null || true