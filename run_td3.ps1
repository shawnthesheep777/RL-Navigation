$timestamp = Get-Date -Format "MMdd_HHmmss"
$run_name = if ($args.Length -gt 0) { "$($args[0])_$timestamp" } else { "$timestamp" }

Write-Host "Starting TD3 training..."
Write-Host "Run name: $run_name"

python -m src.train.train_td3 --run-name $run_name --output-root ./logs_td3
