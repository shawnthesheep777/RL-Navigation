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
  "--run-name ppo_rrt_w10_20interval --num-random-walls 10 --target-replan-interval 20 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_rrt_w10_30interval --num-random-walls 10 --target-replan-interval 30 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_rrt_w5 --num-random-walls 5 --target-replan-interval 20 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_rrt_w15_50interval --num-random-walls 15 --target-replan-interval 50 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01 --total-timesteps 2000000"
  "--run-name ppo_rrt_w15_20interval --num-random-walls 15 --target-replan-interval 20 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01 --total-timesteps 2000000"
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
