# Generate timestamp
$timestamp = Get-Date -Format "yyyy_MM_dd_HH_mm_ss"

# Define run directory
$run_dir = "logs_td3/run_$timestamp"

# Create directory (including parents if needed)
New-Item -ItemType Directory -Force -Path $run_dir | Out-Null

Write-Host "Starting TD3 training..."
Write-Host "Run directory: $run_dir"

# Run training
python -m src.train.train_td3 --log_dir $run_dir