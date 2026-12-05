param(
    [Parameter(Mandatory)] [string] $Cache,
    [Parameter(Mandatory)] [string] $Source,
    [Parameter(Mandatory)] [string] $Original,
    [Parameter(Mandatory)] [string] $Output,
    [string] $SimulatorPython = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe',
    [string] $AnalysisPython = 'python'
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cachePath = (Resolve-Path -LiteralPath $Cache).Path
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$originalPath = (Resolve-Path -LiteralPath $Original).Path
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$variantComparison = Join-Path $outputPath 'comparison.json'
$changes = Join-Path $outputPath 'navigation_changes.json'

Push-Location -LiteralPath $project
try {
    $env:PROJECT_ROOT = $env:SCRATCH_ROOT = $env:DATASET_ROOT = $env:PYTHONPATH = $project
    $env:PYTHONUTF8 = '1'
    $env:WANDB_MODE = 'disabled'
    & $AnalysisPython (Join-Path $PSScriptRoot 'av2_navigation_sensitivity.py') $cachePath $sourcePath $originalPath $outputPath --allow-alternate-start
    if ($LASTEXITCODE) { throw 'Could not prepare alternate navigation' }
    $reruns = @((Get-Content -LiteralPath $changes -Raw | ConvertFrom-Json) | Where-Object changed)
    if ($reruns.Count) {
        $lock = [IO.File]::Open((Join-Path $PSScriptRoot '.collision_research.lock'), 'Open', 'ReadWrite', 'None')
        try {
            & $SimulatorPython -c 'import torch; assert (torch.ones(1, device="cuda") + 1).item() == 2'
            if ($LASTEXITCODE) { throw 'CUDA check failed' }
            & $SimulatorPython -u (Join-Path $PSScriptRoot 'rollout.py') --cohort-dir $outputPath --fast-idm --seeds 0 --arms original 2>&1 |
                Tee-Object -FilePath (Join-Path $outputPath 'rollout.log') -Append
            if ($LASTEXITCODE) { throw 'Alternate navigation replay failed' }
        } finally {
            $lock.Dispose()
        }
    }
    & $AnalysisPython (Join-Path $PSScriptRoot 'av2_matched_sim.py') $cachePath $sourcePath $outputPath --evaluate $variantComparison
    if ($LASTEXITCODE) { throw 'Alternate navigation evaluation failed' }
    & $AnalysisPython (Join-Path $PSScriptRoot 'av2_navigation_summary.py') (Join-Path $originalPath 'comparison.json') $variantComparison $changes (Join-Path $outputPath 'summary.json') --source $sourcePath
    if ($LASTEXITCODE) { throw 'Alternate navigation summary failed' }
} finally {
    Pop-Location
}
