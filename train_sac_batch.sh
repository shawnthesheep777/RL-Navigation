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
  # 1) baseline SAC (your current best guess)
  "--run-name sac_rrt_w15_baseline \
   --num-random-walls 15 \
   --target-replan-interval 20 \
   --learning-rate 3e-4 --batch-size 256 --tau 0.005 \
   --ent-coef auto \
   --total-timesteps 2000000"

  # 2) lower learning rate (stability test)
  "--run-name sac_rrt_w15_lr1e4 \
   --num-random-walls 15 \
   --target-replan-interval 20 \
   --learning-rate 1e-4 --batch-size 256 --tau 0.005 \
   --ent-coef auto \
   --total-timesteps 2000000"

  # 3) larger batch (smoother critic updates)
  "--run-name sac_rrt_w15_bs512 \
   --num-random-walls 15 \
   --target-replan-interval 20 \
   --learning-rate 3e-4 --batch-size 512 --tau 0.005 \
   --ent-coef auto \
   --total-timesteps 2000000"

  # 4) faster target smoothing (more responsive but noisier)
  "--run-name sac_rrt_w15_tau001 \
   --num-random-walls 15 \
   --target-replan-interval 20 \
   --learning-rate 3e-4 --batch-size 256 --tau 0.01 \
   --ent-coef auto \
   --total-timesteps 2000000"

  # -----------------------------
  # SAFETY / EXPLORATION VARIANTS
  # -----------------------------

  # 5) higher exploration pressure (prevents early convergence)
  "--run-name sac_rrt_w15_enthigh \
   --num-random-walls 15 \
   --target-replan-interval 20 \
   --learning-rate 3e-4 --batch-size 256 --tau 0.005 \
   --ent-coef 0.02 \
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

echo "Submitting ${num_runs} SAC runs as a SLURM array job."
echo "Batch name: ${batch_name}"
echo "Args file: ${run_args_file}"
echo "Max concurrent tasks: ${MAX_PARALLEL}"

sbatch \
  --array="0-${array_end}%${MAX_PARALLEL}" \
  --export=ALL,SAC_RUN_ARGS_FILE="${run_args_file}",SAC_BATCH_NAME="${batch_name}",SAC_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  train_sac.sbatch
