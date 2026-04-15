#!/bin/bash

set -euo pipefail

MAX_PARALLEL="${MAX_PARALLEL:-8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./logs_td3}"

timestamp="$(date +%Y_%m_%d_%H_%M_%S)"
batch_name="${1:-td3_batch_${timestamp}}"
batch_output_dir="output/${batch_name}"
run_args_file="${batch_output_dir}/run_args.txt"

mkdir -p "${batch_output_dir}"

# Edit the runs below. Each line is passed directly to train_td3.py.
# Keep --run-name unique so folders and stdout logs are easy to identify.
RUNS=(

  # 1. Stronger progress shaping (push goal-seeking harder)
  "--run-name td3_prog20_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --progress-weight 20 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 2. Add wall avoidance pressure
  "--run-name td3_minlidar01_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --min-lidar-weight 0.1 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 3. Heading guidance (helps early learning a LOT)
  "--run-name td3_heading2_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --heading-weight 2.0 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 4. Easier environment (sanity check learnability)
  "--run-name td3_w5_easy_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --num-random-walls 5 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 5. Harder environment (tests generalization ceiling)
  "--run-name td3_w25_hard_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --num-random-walls 25 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 6. More stable critic updates (less oscillation)
  "--run-name td3_tau001_lr1e4_bs256_tau001_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.01 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 7. Lower learning rate (often improves TD3 stability)
  "--run-name td3_lr5e5_bs256_tau0005_noise01_2M \
   --learning-rate 5e-5 --batch-size 256 --tau 0.005 \
   --action-noise-sigma 0.1 --gamma 0.995 \
   --total-timesteps 2000000"

  # 8. More perception (better obstacle awareness)
  "--run-name td3_lidar48_lr1e4_bs256_tau0005_noise01_2M \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --lidar-beams 48 \
   --action-noise-sigma 0.1 --gamma 0.995 \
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
