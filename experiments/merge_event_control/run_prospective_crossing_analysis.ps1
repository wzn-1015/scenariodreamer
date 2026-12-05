param(
    [Parameter(Mandatory)] [string] $Round,
    [Parameter(Mandatory)] [string] $Cohort,
    [Parameter(Mandatory)] [string] $SpatialRoster,
    [string] $Python = 'python',
    [switch] $ConfirmationPartitions
)

$ErrorActionPreference = 'Stop'
$cohortPath = (Resolve-Path -LiteralPath $Cohort).Path
$roundPath = (Resolve-Path -LiteralPath $Round).Path
$roster = (Resolve-Path -LiteralPath $SpatialRoster).Path
$plan = Get-Content -LiteralPath (Join-Path $roundPath 'plan.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$strong = 'risk_distance_corridor_lookahead'
$candidate = $plan.arms[-1]
if ($candidate -in @('original', 'risk_distance', $strong) -or
    'original' -notin $plan.arms -or $strong -notin $plan.arms -or @($plan.seeds).Count -ne 1) {
    throw 'Analysis requires one frozen candidate seed, the original arm, and the same-budget strong arm.'
}

$env:PYTHONPATH = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '....')).Path
$common = @('--cohort', $cohortPath, '--round', $roundPath)
function Invoke-Audit([string] $Script, [string[]] $Arguments) {
    & $Python (Join-Path $PSScriptRoot $Script) @Arguments | Out-Null
    if ($LASTEXITCODE) { throw "$Script failed ($LASTEXITCODE)" }
}

Invoke-Audit 'crossing_round_integrity.py' $common
Invoke-Audit 'crossing_round_report.py' $common
Invoke-Audit 'crossing_paired_evidence.py' $common
Invoke-Audit 'crossing_paired_evidence.py' ($common + @('--spatial-roster', $roster))
Invoke-Audit 'crossing_spatial_dependence.py' ($common + @('--spatial-roster', $roster))
Invoke-Audit 'crossing_corridor_audit.py' $common
Invoke-Audit 'crossing_contact_threshold_sensitivity.py' $common
Invoke-Audit 'crossing_contact_sampling_audit.py' ($common + @('--check-qualification', '--output',
    (Join-Path $roundPath 'contact_sampling_qualified.json')))
Invoke-Audit 'crossing_budget_audit.py' ($common + @('--reference', $strong, '--candidate', $candidate))

foreach ($role in @('target', 'ego')) {
    $roleArguments = @()
    $suffix = ''
    if ($role -eq 'ego') {
        $roleArguments = @('--ego')
        $suffix = '_ego'
    }
    Invoke-Audit 'crossing_road_coverage.py' ($common + @('--horizon-steps', '80') + $roleArguments)
    foreach ($reference in @('original', $strong)) {
        $arguments = $common + @('--reference', $reference, '--candidate', $candidate,
            '--position-speed', '--angular-acceleration') + $roleArguments
        Invoke-Audit 'crossing_motion_censoring.py' $arguments
        $motionName = 'motion_censoring_{0}_vs_{1}_position{2}_angular.json' -f $reference, $candidate, $suffix
        Invoke-Audit 'crossing_motion_bounds.py' @('--motion', (Join-Path $roundPath $motionName),
            '--spatial-roster', $roster)
        Invoke-Audit 'crossing_progress_motion.py' ($common + @('--reference', $reference,
            '--spatial-roster', $roster) + $roleArguments)
    }
}

$output = Join-Path $roundPath 'COMPARATIVE_EVIDENCE.md'
$report = @('--round', $roundPath, '--detailed', '--output', $output)
if ($ConfirmationPartitions) {
    $validation = 'official_validation.json'
    $supplement = 'external_train.json'
    Invoke-Audit 'crossing_paired_evidence.py' ($common + @('--datasets', 'crossing_extension02',
        'crossing_extension03', 'crossing_extension04', '--output', (Join-Path $roundPath $validation)))
    Invoke-Audit 'crossing_paired_evidence.py' ($common + @('--datasets', 'crossing_external_train01',
        '--output', (Join-Path $roundPath $supplement)))
    $report += @('--partition-reports', $validation, $supplement)
}
Invoke-Audit 'crossing_prospective_report.py' $report
Write-Output $output
