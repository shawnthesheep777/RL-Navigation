#!/bin/bash
#SBATCH --job-name=sac_car_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=output/sac_train_%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=bdavis382@gatech.edu

cd $SLURM_SUBMIT_DIR

# Load environment
module load anaconda3
source ~/.bashrc
conda activate bullet_env

echo "Running on $HOSTNAME"
nvidia-smi

mkdir -p output

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -n "${SAC_RUN_ARGS_FILE:-}" ]]; then
    run_args="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${SAC_RUN_ARGS_FILE}")"

    if [[ -z "${run_args}" ]]; then
        echo "No run args found for array task ${SLURM_ARRAY_TASK_ID}"
        exit 1
    fi

    echo "Batch: ${SAC_BATCH_NAME:-unnamed_batch}"
    echo "Task: ${SLURM_ARRAY_TASK_ID}"
    echo "Args: ${run_args}"

    # shellcheck disable=SC2086
    python -m src.train.train_sac --output-root "${SAC_OUTPUT_ROOT:-./logs_sac}" ${run_args}
else
    python -m src.train.train_sac
fi
