$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $project
$python = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
while (!(Test-Path -LiteralPath 'experiments/road_prior_scalar_matched/completion.json')) {
    Start-Sleep -Seconds 20
}
& $python -u experiments/road_prior_posterior/train.py --smoke > experiments/road_prior_posterior/smoke.log 2>&1
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -u experiments/road_prior_posterior/train.py > experiments/road_prior_posterior/training.log 2>&1
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -u experiments/road_prior_posterior/evaluate.py > experiments/road_prior_posterior/evaluation.log 2>&1
exit $LASTEXITCODE
