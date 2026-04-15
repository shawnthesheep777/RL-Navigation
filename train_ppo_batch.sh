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
  "--run-name ppo_lr3e4_bs512_hw05_gw500_cw100_pw7_sp005_lb8_ent001 --num-random-walls 15 --steps-max 1000 --step-penalty 0.05 --progress-weight 7 --collision-weight 100 --goal-reached-weight 500 --heading-weight 0.5 --lidar-beams 8 --learning-rate 3e-4 --n-steps 2048 --gamma 0.99 --batch-size 512 --n-epochs 10 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_lr3e4_bs512_hw01_gw100_cw100_pw5_sp001_lb24_ent001 --num-random-walls 15 --steps-max 1000 --step-penalty 0.01 --progress-weight 5 --collision-weight 100 --goal-reached-weight 100 --heading-weight 0.1 --lidar-beams 24 --learning-rate 3e-4 --n-steps 2048 --gamma 0.99 --batch-size 512 --n-epochs 10 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_lr3e4_bs512_hw01_gw100_cw200_pw50_sp004_lb24_ent003 --num-random-walls 15 --steps-max 1000 --step-penalty 0.04 --progress-weight 50 --collision-weight 200 --goal-reached-weight 100 --heading-weight 0.1 --lidar-beams 24 --learning-rate 3e-4 --n-steps 2048 --gamma 0.99 --batch-size 512 --n-epochs 10 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.03 --total-timesteps 2000000"
  "--run-name ppo_lr3e4_bs512_hw03_gw200_cw150_pw10_sp003_lb16_ent001 --num-random-walls 15 --steps-max 1000 --step-penalty 0.03 --progress-weight 10 --collision-weight 150 --goal-reached-weight 200 --heading-weight 0.3 --lidar-beams 16 --learning-rate 3e-4 --n-steps 2048 --gamma 0.99 --batch-size 512 --n-epochs 10 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_lr2e4_bs512_hw02_gw150_cw120_pw15_sp002_lb24_ent002 --num-random-walls 15 --steps-max 1000 --step-penalty 0.02 --progress-weight 15 --collision-weight 120 --goal-reached-weight 150 --heading-weight 0.2 --lidar-beams 24 --learning-rate 2e-4 --n-steps 2048 --gamma 0.99 --batch-size 512 --n-epochs 10 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.02 --total-timesteps 2000000"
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
