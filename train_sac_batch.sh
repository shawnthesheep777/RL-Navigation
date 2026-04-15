#!/bin/bash

set -euo pipefail

MAX_PARALLEL="${MAX_PARALLEL:-5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./logs_sac}"

timestamp="$(date +%Y_%m_%d_%H_%M_%S)"
batch_name="${1:-sac_batch_${timestamp}}"
batch_output_dir="output/${batch_name}"
run_args_file="${batch_output_dir}/run_args.txt"

mkdir -p "${batch_output_dir}"

# Edit the runs below. Each line is passed directly to train_sac.py.
# Keep --run-name unique so folders and stdout logs are easy to identify.
RUNS=(
  "--run-name sac_lr3e4_bs256_hw2_gw300_cw10 --learning-rate 3e-4 --batch-size 256 --heading-weight 2.0 --goal-reached-weight 300 --collision-weight 10"
  "--run-name sac_lr3e4_bs256_hw2_gw300_cw0_sp01 --learning-rate 3e-4 --batch-size 256 --heading-weight 2.0 --goal-reached-weight 300 --collision-weight 0 --step-penalty 0.1"
  "--run-name sac_lr3e4_bs256_hw2_gw300_cw0_pw5 --learning-rate 3e-4 --batch-size 256 --heading-weight 2.0 --goal-reached-weight 300 --collision-weight 0 --progress-weight 5"
  "--run-name sac_lr3e4_bs256_hw2_gw300_cw15 --learning-rate 3e-4 --batch-size 256 --heading-weight 2.0 --goal-reached-weight 300 --collision-weight 15"
  "--run-name sac_lr3e4_bs256_hw3_gw300_cw0 --learning-rate 3e-4 --batch-size 256 --heading-weight 3.0 --goal-reached-weight 300 --collision-weight 0"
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

echo "Submitting ${num_runs} SAC runs as a SLURM array job."
echo "Batch name: ${batch_name}"
echo "Args file: ${run_args_file}"
echo "Max concurrent tasks: ${MAX_PARALLEL}"

sbatch \
  --array="0-${array_end}%${MAX_PARALLEL}" \
  --export=ALL,SAC_RUN_ARGS_FILE="${run_args_file}",SAC_BATCH_NAME="${batch_name}",SAC_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  train_sac.sbatch
