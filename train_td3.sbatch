#!/bin/bash
#SBATCH --job-name=td3_car_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=output/td3_train_%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=<<jliu3327@gatech.edu>>

cd $SLURM_SUBMIT_DIR

# Load environment
module load anaconda3
source ~/.bashrc
conda activate bullet_env

echo "Running on $HOSTNAME"
nvidia-smi

mkdir -p output

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -n "${TD3_RUN_ARGS_FILE:-}" ]]; then
    run_args="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TD3_RUN_ARGS_FILE}")"

    if [[ -z "${run_args}" ]]; then
        echo "No run args found for array task ${SLURM_ARRAY_TASK_ID}"
        exit 1
    fi

    echo "Batch: ${TD3_BATCH_NAME:-unnamed_batch}"
    echo "Task: ${SLURM_ARRAY_TASK_ID}"
    echo "Args: ${run_args}"

    # Parse one RUNS entry using shell quoting so JSON arguments stay intact.
    eval "set -- ${run_args}"
    python -m src.train.train_td3 --output-root "${TD3_OUTPUT_ROOT:-./logs_td3}" "$@"
else
    python -m src.train.train_td3
fi
