#!/bin/bash
#SBATCH -Jppo_car_train                # Job name
#SBATCH -N1                            # 1 node
#SBATCH --ntasks=16                    # 16 CPU cores
#SBATCH --gres=gpu:1                   # request 1 GPU
#SBATCH --mem=0                        # use all memory on node
#SBATCH -t16:00:00                     # max GPU walltime (16 hours)
#SBATCH -oppo_train_%j.out             # output log file
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@gatech.edu

cd $SLURM_SUBMIT_DIR

# Load python environment
module load anaconda3

# Activate your environment
source activate bullet_env

# Optional: print GPU info
nvidia-smi

# Run training
srun python -m src.train.train_ppo