#!/bin/bash

set -euo pipefail

MAX_PARALLEL="${MAX_PARALLEL:-5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./logs}"

timestamp="$(date +%Y_%m_%d_%H_%M_%S)"
batch_name="${1:-ppo_batch_${timestamp}}"
batch_output_dir="output/${batch_name}"
run_args_file="${batch_output_dir}/run_args.txt"

mkdir -p "${batch_output_dir}"

# Edit the runs below. Each line is passed directly to train_ppo.py.
# Keep --run-name unique so folders and stdout logs are easy to identify.
RUNS=(
  "--run-name cfg6_lidar8_sparse_reward --learning-rate 3e-4 --n-steps 2048 --batch-size 512 --n-epochs 10 --gamma 0.99 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 \
   --num-random-walls 15 --steps-max 1000 --step-penalty 0.04 --progress-weight 20 --collision-weight 200 --goal-reached-weight 100 --lidar-beams 8 --heading-weight 0.5 --action-repeat 4 --min-lidar-weight 0.1"

  "--run-name cfg7_large_goal_reward_long_train --learning-rate 3e-4 --n-steps 2048 --batch-size 512 --n-epochs 10 --gamma 0.99 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 \
   --num-random-walls 15 --steps-max 1000 --step-penalty 0.1 --progress-weight 20 --collision-weight 150 --goal-reached-weight 1000 --lidar-beams 8 --heading-weight 0.5"

  "--run-name cfg8_sparse_reward_low_goal --learning-rate 3e-4 --n-steps 2048 --batch-size 512 --n-epochs 10 --gamma 0.99 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 \
   --num-random-walls 15 --steps-max 1000 --step-penalty 0.05 --progress-weight 7 --collision-weight 100 --goal-reached-weight 500 --lidar-beams 8 --heading-weight 0.5"
)

: > "${run_args_file}"
for run_args in "${RUNS[@]}"; do
  echo "${run_args}" >> "${run_args_file}"
done

num_runs="${#RUNS[@]}"
if [[ "${num_runs}" -eq 0 ]]; then
  echo "No runs configured."
  exit 1
fi

array_end=$((num_runs - 1))

echo "Submitting ${num_runs} PPO runs as a SLURM array job."
echo "Batch name: ${batch_name}"
echo "Args file: ${run_args_file}"
echo "Max concurrent tasks: ${MAX_PARALLEL}"

sbatch \
  --array="0-${array_end}%${MAX_PARALLEL}" \
  --export=ALL,PPO_RUN_ARGS_FILE="${run_args_file}",PPO_BATCH_NAME="${batch_name}",PPO_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  train_ppo.sbatch
