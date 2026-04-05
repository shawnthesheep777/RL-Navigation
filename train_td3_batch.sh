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
  

  "--run-name td3_w15_lr1e4_bs256_tau0005_noise01_500k \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --total-timesteps 1_000_000"

   "--run-name td3_w15_lr1e4_bs256_tau0005_noise01_500k \
   --learning-rate 3e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --total-timesteps 1_000_000" # Learning rate testing

   
)
#   "--run-name td3_w15_no_heading_500k         --learning-rate 1e-4 --batch-size 256 --tau 0.005 --action-noise-sigma 0.1 --heading-weight 0.0 --total-timesteps 500000"
#   "--run-name td3_w15_no_minlidar_500k        --learning-rate 1e-4 --batch-size 256 --tau 0.005 --action-noise-sigma 0.1 --min-lidar-weight 0.0 --total-timesteps 500000"
#   "--run-name td3_w15_no_heading_minlidar_500k --learning-rate 1e-4 --batch-size 256 --tau 0.005 --action-noise-sigma 0.1 --heading-weight 0.0 --min-lidar-weight 0.0 --total-timesteps 500000"
# )

#Why this batch:

# heading_weight may encourage “face goal” without solving navigation
# min_lidar_weight may encourage overly cautious behavior
# removing both gives you a cleaner “progress + collision + goal” reward

# How to read it:

# if reward gets worse but success gets better, shaping was misleading TD3
# if no_heading_minlidar is best, your current reward is probably too busy for off-policy learning
# if base remains best, shaping is probably not the main issue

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

# Training note:
# batch 512 is really harmful comparing 256 in setting --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
#   --action-noise-sigma 0.1 --total-timesteps 500000"