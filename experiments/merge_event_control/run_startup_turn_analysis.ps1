param(
    [Parameter(Mandatory)] [string] $Round,
    [Parameter(Mandatory)] [string] $Cohort,
    [string] $Python = 'python'
)

$ErrorActionPreference = 'Stop'
$cohortPath = (Resolve-Path -LiteralPath $Cohort).Path
$roundPath = (Resolve-Path -LiteralPath $Round).Path
$plan = Get-Content -LiteralPath (Join-Path $roundPath 'plan.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$candidate = $plan.arms[-1]
$parents = @{
    crossing_swept_short_startup_turn_guard = 'crossing_swept_short_opportunity_guard'
    crossing_swept_qualified_window_startup_turn_guard = 'crossing_swept_qualified_window_opportunity_guard'
    crossing_swept_short_startup_turn_rank = 'crossing_swept_short_opportunity_guard'
}
if (!$parents.ContainsKey($candidate)) { throw 'The frozen plan does not run a startup-turn comparison.' }
$env:PYTHONPATH = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '....')).Path
$common = @('--cohort', $cohortPath, '--round', $roundPath)
function Invoke-Audit([string] $Script, [string[]] $Arguments) {
    & $Python (Join-Path $PSScriptRoot $Script) @Arguments | Out-Null
    if ($LASTEXITCODE) { throw "$Script failed ($LASTEXITCODE)" }
}

foreach ($script in @('crossing_round_integrity.py', 'crossing_round_report.py',
    'crossing_paired_evidence.py', 'crossing_corridor_audit.py', 'crossing_contact_threshold_sensitivity.py')) {
    Invoke-Audit $script $common
}

$rosterEntries = @($plan.hashes.PSObject.Properties.Name | Where-Object { $_ -like '*/spatial_holdout_100m.json' })
$spatial = @()
if ($rosterEntries.Count -eq 1) {
    $spatial = @('--spatial-roster', (Join-Path $PSScriptRoot $rosterEntries[0]))
    Invoke-Audit 'crossing_spatial_dependence.py' ($common + $spatial)
    Invoke-Audit 'crossing_paired_evidence.py' ($common + $spatial)
}

$strong = 'risk_distance_corridor_lookahead'
Invoke-Audit 'crossing_budget_audit.py' ($common + @('--reference', $strong, '--candidate', $candidate))
foreach ($reference in @($strong, $parents[$candidate])) {
    Invoke-Audit 'crossing_third_party_changes.py' ($common + @('--reference', $reference))
}
foreach ($reference in @('original', $strong, $parents[$candidate])) {
    $fixed = $common + @('--reference', $reference, '--candidate', $candidate,
        '--position-speed', '--angular-acceleration')
    Invoke-Audit 'crossing_motion_censoring.py' $fixed
    Invoke-Audit 'crossing_motion_censoring.py' ($fixed + @('--ego'))
    Invoke-Audit 'crossing_progress_motion.py' ($common + @('--reference', $reference) + $spatial)
    if ($spatial.Count) {
        foreach ($suffix in @('', '_ego')) {
            $motion = 'motion_censoring_{0}_vs_{1}_position{2}_angular.json' -f $reference, $candidate, $suffix
            Invoke-Audit 'crossing_motion_bounds.py' (@('--motion', (Join-Path $roundPath $motion)) + $spatial)
        }
    }
}
Invoke-Audit 'crossing_road_coverage.py' ($common + @('--horizon-steps', '80'))
Invoke-Audit 'crossing_road_coverage.py' ($common + @('--horizon-steps', '80', '--ego'))
Write-Output "Startup comparison verified and evaluated: $roundPath"
