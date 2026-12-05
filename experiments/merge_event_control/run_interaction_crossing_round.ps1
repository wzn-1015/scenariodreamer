param(
    [Parameter(Mandatory)] [string] $Cohort,
    [Parameter(Mandatory)] [string] $Round,
    [string] $Source = 'datasets/interaction',
    [string] $Python = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe',
    [string] $AnalysisPython = 'python'
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$cohortPath = (Resolve-Path -LiteralPath $Cohort).Path
$roundPath = (Resolve-Path -LiteralPath $Round).Path
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$plan = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $roundPath 'plan.json') | ConvertFrom-Json
$env:PROJECT_ROOT = $env:PYTHONPATH = $project
& (Join-Path $PSScriptRoot 'run_collision_round.ps1') -Cohort $cohortPath -Round $roundPath -Python $Python

$common = @('--cohort', $cohortPath, '--round', $roundPath)
$files = @($plan.hashes.PSObject.Properties.Name | Where-Object { $_ -cmatch '^[a-z_][a-z_0-9]*\.py$' })
foreach ($name in $files) {
    if ((Get-FileHash -LiteralPath (Join-Path $roundPath "$name.snapshot")).Hash -ne $plan.hashes.$name) {
        throw "Archived source changed ($name)"
    }
}
$archived = $files -join ','
$analysis = @('crossing_round_report.py', 'crossing_paired_evidence.py', 'crossing_corridor_audit.py',
    'crossing_failure_audit.py', 'av2_matched_motion_evaluation.py', 'crossing_motion_factor_audit.py',
    'crossing_motion_coverage_audit.py', 'crossing_budget_audit.py')
foreach ($script in $analysis) {
    $options = switch ($script) {
        'av2_matched_motion_evaluation.py' { $common + @('--interaction-source', $sourcePath) }
        'crossing_motion_factor_audit.py' { $common + @('--interaction-source', $sourcePath, '--arms') + @($plan.arms) }
        'crossing_motion_coverage_audit.py' { @('--round', $roundPath) }
        'crossing_budget_audit.py' { $common + @('--reference', $plan.budget_reference, '--candidate', $plan.arms[-1]) }
        default { $common }
    }
    & $AnalysisPython -u (Join-Path $PSScriptRoot 'run_frozen_sources.py') $roundPath $archived (Join-Path $PSScriptRoot $script) @options
    if ($LASTEXITCODE) { throw "$script failed ($LASTEXITCODE)" }
}
