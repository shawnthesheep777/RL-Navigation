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
  "--run-name ppo_lr3e4_bs512_ent001 --learning-rate 3e-4 --batch-size 512 --ent-coef 0.01"
  "--run-name ppo_lr1e4_bs512_ent001 --learning-rate 1e-4 --batch-size 512 --ent-coef 0.01"
  "--run-name ppo_lr3e4_bs256_ent001 --learning-rate 3e-4 --batch-size 256 --ent-coef 0.01"
  "--run-name ppo_lr3e4_bs512_hw1 --learning-rate 3e-4 --batch-size 512 --heading-weight 1.0"
  "--run-name ppo_lr3e4_bs512_hw3 --learning-rate 3e-4 --batch-size 512 --heading-weight 3.0"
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
