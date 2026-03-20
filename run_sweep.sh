#!/bin/bash
#SBATCH --job-name=ppo_sweep
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/ppo_sweep_%A_%a.out
#SBATCH --error=slurm_logs/ppo_sweep_%A_%a.err
#SBATCH --array=0-5

mkdir -p slurm_logs

cd /home/hice1/jliu3327/cs4641-team12/cs4641-team12

source ~/.bashrc
conda activate bullet_env
# Baseline: "--learning_rate 3e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 3 --num_random_walls 3 --device cpu"

PARAMS=(

# baseline repeat (different seeds to test stability)
"--learning_rate 3e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 3 --num_random_walls 15 --device cpu"
"--learning_rate 3e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 3 --num_random_walls 10 --device cpu"
"--learning_rate 3e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 3 --num_random_walls 5 --device cpu"



# # smaller learning rate
# "--learning_rate 1e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 2 --num_random_walls 3 --device cpu"

# # slightly higher learning rate
# "--learning_rate 5e-4 --ent_coef 0.0 --n_steps 2048 --batch_size 512 --seed 3 --num_random_walls 3 --device cpu"

# # tiny entropy (encourage exploration)
# "--learning_rate 3e-4 --ent_coef 0.001 --n_steps 2048 --batch_size 512 --seed 4 --num_random_walls 3 --device cpu"

# # shorter rollout
# "--learning_rate 3e-4 --ent_coef 0.0 --n_steps 1024 --batch_size 512 --seed 5 --num_random_walls 3 --device cpu"

)


python -m src.train.train_ppo ${PARAMS[$SLURM_ARRAY_TASK_ID]}

echo "Running params: ${PARAMS[$SLURM_ARRAY_TASK_ID]}"
python -m src.train.train_ppo ${PARAMS[$SLURM_ARRAY_TASK_ID]}