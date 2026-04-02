#!/bin/bash

TIMESTAMP=$(date +"%Y_%m_%d_%H_%M_%S")
RUN_DIR=./logs_td3/run_${TIMESTAMP}

mkdir -p $RUN_DIR

echo "Starting TD3 training..."
echo "Logs: $RUN_DIR"

python -m src.train.train_td3 --log_dir $RUN_DIR