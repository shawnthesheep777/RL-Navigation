#!/bin/bash

set -euo pipefail

MAX_PARALLEL="${MAX_PARALLEL:-5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./logs_td3}"

timestamp="$(date +%Y_%m_%d_%H_%M_%S)"
batch_name="${1:-td3_batch_${timestamp}}"
batch_output_dir="output/${batch_name}"
run_args_file="${batch_output_dir}/run_args.txt"

mkdir -p "${batch_output_dir}"

# Edit the runs below. Each line is passed directly to train_td3.py.
# Keep --run-name unique so folders and stdout logs are easy to identify.
RUNS=(
  "--run-name td3_lr3e4_bs256_tau0005 --learning-rate 3e-4 --batch-size 256 --tau 0.005"
  "--run-name td3_lr1e4_bs256_tau0005 --learning-rate 1e-4 --batch-size 256 --tau 0.005"
  "--run-name td3_lr3e4_bs512_tau0005 --learning-rate 3e-4 --batch-size 512 --tau 0.005"
  "--run-name td3_lr3e4_bs256_hw05 --learning-rate 3e-4 --batch-size 256 --heading-weight 0.5"
  "--run-name td3_lr3e4_bs256_noise02 --learning-rate 3e-4 --batch-size 256 --action-noise-sigma 0.2"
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

echo "Submitting ${num_runs} TD3 runs as a SLURM array job."
echo "Batch name: ${batch_name}"
echo "Args file: ${run_args_file}"
echo "Max concurrent tasks: ${MAX_PARALLEL}"

sbatch \
  --array="0-${array_end}%${MAX_PARALLEL}" \
  --export=ALL,TD3_RUN_ARGS_FILE="${run_args_file}",TD3_BATCH_NAME="${batch_name}",TD3_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  train_td3.sbatch
