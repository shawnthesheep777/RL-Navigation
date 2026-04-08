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

  # 1. Baseline (anchor run)
  "--run-name td3_w15_baseline_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 2. More exploration (helps escape local minima)
  "--run-name td3_w15_noise015_lr1e4_bs256_tau0005_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.15 --gamma 0.995 \
   --total-timesteps 2000000"

  # 3. Less exploration (tests if noise is hurting precision)
  "--run-name td3_w15_noise005_lr1e4_bs256_tau0005_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.05 --gamma 0.995 \
   --total-timesteps 2000000"

  # 4. Better control (finer actions)
  "--run-name td3_w15_actionrepeat2_lr1e4_bs256_tau0005_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --action-repeat 2 \
   --total-timesteps 2000000"

  # 5. Slightly longer horizon credit assignment
  "--run-name td3_w15_gamma0999_lr1e4_bs256_tau0005_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --gamma 0.999 \
   --total-timesteps 2000000"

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

# Training note:
# batch 512 is really harmful comparing 256 in setting --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
#   --action-noise-sigma 0.1 --total-timesteps 500000"
# learning rate 3e-e is really harmful comparing to 1e-4
