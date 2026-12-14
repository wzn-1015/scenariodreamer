$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $project
while (!(Test-Path -LiteralPath 'experiments/road_prior_posterior/completion.json') -or
       !(Test-Path -LiteralPath 'experiments/road_prior_research/generated_calibration_pool/completion.json')) {
    Start-Sleep -Seconds 20
}
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
& D:\download_software\3anaconda\envs\scenario-dreamer\python.exe -u experiments/road_prior_latent_calibration/evaluate.py > experiments/road_prior_latent_calibration/evaluation.log 2>&1
exit $LASTEXITCODE
