param(
    [Parameter(Mandatory)] [string] $Cache,
    [Parameter(Mandatory)] [string] $Source,
    [Parameter(Mandatory)] [string] $Cohort,
    [int[]] $Seeds = @(0),
    [string] $SimulatorPython = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe',
    [string] $AnalysisPython = 'python'
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cachePath = (Resolve-Path -LiteralPath $Cache).Path
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$cohortPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Cohort)
$analysis = Join-Path $PSScriptRoot 'av2_matched_sim.py'
$lock = [IO.File]::Open((Join-Path $PSScriptRoot '.collision_research.lock'), 'Open', 'ReadWrite', 'None')
Push-Location -LiteralPath $project
try {
    $env:PROJECT_ROOT = $env:SCRATCH_ROOT = $env:DATASET_ROOT = $env:PYTHONPATH = $project
    $env:PYTHONUTF8 = '1'
    $env:WANDB_MODE = 'disabled'
    $env:MPLBACKEND = 'Agg'
    & $SimulatorPython -c 'import torch; assert (torch.ones(1, device="cuda") + 1).item() == 2; print(torch.cuda.get_device_name(0))'
    if ($LASTEXITCODE) { throw 'CUDA check failed' }
    & $AnalysisPython $analysis $cachePath $sourcePath $cohortPath
    if ($LASTEXITCODE) { throw 'AV2 map preparation failed' }
    & $SimulatorPython -u (Join-Path $PSScriptRoot 'rollout.py') --cohort-dir $cohortPath --fast-idm --seeds @Seeds --arms original 2>&1 |
        Tee-Object -FilePath (Join-Path $cohortPath 'rollout.log') -Append
    if ($LASTEXITCODE) { throw 'Original replay failed' }
    foreach ($seed in $Seeds) {
        $comparison = if ($seed -eq 0) { 'comparison.json' } else { "comparison_seed$seed.json" }
        & $AnalysisPython $analysis $cachePath $sourcePath $cohortPath --seed $seed --evaluate (Join-Path $cohortPath $comparison)
        if ($LASTEXITCODE) { throw "Paired evaluation failed for seed $seed" }
    }
} finally {
    Pop-Location
    $lock.Dispose()
}
