#!/bin/bash

set -euo pipefail

run_name="${1:-td3_$(date +'%m%d_%H%M%S')}"

echo "Starting TD3 training..."
echo "Run name: ${run_name}"

python -m src.train.train_td3 --run-name "${run_name}" --output-root ./logs_td3
