param(
    [Parameter(Mandatory)] [string] $Round,
    [string] $Cohort = (Join-Path $PSScriptRoot 'waymo_prospective'),
    [string] $Python = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe',
    [switch] $TrajectoriesOnly,
    [ValidateRange(1, [int]::MaxValue)] [int] $MaxRecordings
)

$ErrorActionPreference = 'Stop'
if ($MaxRecordings -and -not $TrajectoriesOnly) {
    throw 'Specify -TrajectoriesOnly for a partial batch.'
}
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$cohortPath = (Resolve-Path -LiteralPath $Cohort).Path
$roundPath = (Resolve-Path -LiteralPath $Round).Path
$plan = Get-Content -LiteralPath (Join-Path $roundPath 'plan.json') -Raw -Encoding utf8 | ConvertFrom-Json

$lockPath = Join-Path $PSScriptRoot '.collision_research.lock'
$lock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
Push-Location -LiteralPath $project
try {
    $archived = @()
    foreach ($entry in $plan.hashes.PSObject.Properties) {
        $source = if ($entry.Name -eq 'cohort_testing.json') { $cohortPath } else { $PSScriptRoot }
        $actual = (Get-FileHash -LiteralPath (Join-Path $source $entry.Name)).Hash
        if ($actual -eq $entry.Value) { continue }
        if ($entry.Name -cmatch '^[a-z_][a-z_0-9]*\.py$') {
            $snapshot = Join-Path $roundPath ($entry.Name + '.snapshot')
            if ((Test-Path -LiteralPath $snapshot -PathType Leaf) -and
                (Get-FileHash -LiteralPath $snapshot).Hash -eq $entry.Value) {
                $archived += $entry.Name
                continue
            }
        }
        throw "Registered source changed ($($entry.Name))"
    }

    $env:PROJECT_ROOT = $project
    $env:SCRATCH_ROOT = $project
    $env:DATASET_ROOT = $project
    $env:PYTHONPATH = $project
    $env:PYTHONUTF8 = '1'
    $env:MPLBACKEND = 'Agg'
    $env:WANDB_MODE = 'disabled'

    & $Python -c 'import torch; assert torch.cuda.is_available(); assert (torch.ones(1, device="cuda") + 1).item() == 2; print(torch.cuda.get_device_name(0))'
    if ($LASTEXITCODE) { throw "CUDA preflight failed ($LASTEXITCODE)" }

    $seeds = @($plan.seeds)
    $arms = @($plan.arms)
    $policy = if ($plan.ego_policy) { $plan.ego_policy } else { 'idm' }
    $entrypoint = @()
    if ($archived.Count) {
        $entrypoint = @((Join-Path $PSScriptRoot 'run_frozen_sources.py'), $roundPath, ($archived -join ','))
    }
    $limitOption = @()
    if ($MaxRecordings) { $limitOption = @('--limit', $MaxRecordings) }
    & $Python -u @entrypoint (Join-Path $PSScriptRoot 'rollout.py') --cohort-dir $cohortPath --ego-policy $policy --fast-idm --seeds @seeds --arms @arms @limitOption 2>&1 |
        Tee-Object -FilePath (Join-Path $roundPath 'rollout.log') -Append |
        ForEach-Object {
            if (-not $TrajectoriesOnly -or $_ -match '^Done [0-9]+ requested rollouts$') {
                $_
            }
        }
    if ($LASTEXITCODE) { throw "Rollout failed ($LASTEXITCODE)" }

    if ($TrajectoriesOnly) { return }

    & $Python -u @entrypoint (Join-Path $PSScriptRoot 'collision_evaluation.py') $roundPath --cohort $cohortPath 2>&1 |
        Tee-Object -FilePath (Join-Path $roundPath 'evaluate.log') -Append
    if ($LASTEXITCODE) { throw "Evaluation failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
    $lock.Dispose()
}
