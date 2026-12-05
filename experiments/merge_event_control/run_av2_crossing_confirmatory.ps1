param(
    [string] $Python = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe',
    [string] $AnalysisPython = 'python',
    [ValidateSet('idm', 'rl')] [string] $EgoPolicy = 'idm',
    [switch] $AnalysisOnly
)

$ErrorActionPreference = 'Stop'
$cohort = Join-Path $PSScriptRoot 'av2_crossing_confirmatory'
$roundName = if ($EgoPolicy -eq 'rl') { 'seed16_gpudrive' } else { 'seed16' }
$round = Join-Path $cohort ('rounds/' + $roundName)
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$env:PYTHONPATH = $project
$env:PROJECT_ROOT = $project
$env:SCRATCH_ROOT = $project
$env:DATASET_ROOT = $project
$analysis = @('crossing_round_report.py', 'crossing_paired_evidence.py', 'crossing_corridor_audit.py',
    'av2_matched_motion_evaluation.py', 'crossing_budget_audit.py', 'crossing_failure_audit.py',
    'crossing_motion_factor_audit.py')
if ($EgoPolicy -eq 'rl') {
    $analysis += @('crossing_motion_coverage_audit.py', 'crossing_filter_effect_audit.py',
        'crossing_road_coverage.py', 'crossing_confirmation_report.py')
}
$arms = @('original', 'risk_distance', 'crossing_eta', 'crossing_eta_guard', 'risk_distance_corridor_lookahead')

Push-Location -LiteralPath $project
try {
    $verify = @'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
def load(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

roster = load("scan_roster.json")
manifest = load("cohort_testing.json")
if len(manifest["catalogs"]) != 1:
    raise ValueError("Expected one observed-passage catalog")
scan = load(manifest["catalogs"][0])
ids = roster["scanned"]
if (len(ids) != 4052 or len(set(ids)) != len(ids)
        or sorted(ids) != scan["scanned"] or set(ids) & set(roster["excluded"])):
    raise ValueError("Completed crossing scan differs from the frozen roster")
for name, digest in roster["prior_manifest_sha256"].items():
    if hashlib.sha256((root.parent / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Prior exclusion source changed: {name}")
cases = manifest["scenes"]
recordings = {case["source"] for case in cases}
audited = {row["scene"] for row in load("recorded_route_audit.json")["rows"]}
if (not cases or len(recordings) != len(cases) or not recordings <= set(ids)
        or {case["scene"] for case in cases} != audited
        or any(case["dataset"] != "confirmation" for case in cases)):
    raise ValueError("Incomplete or overlapping crossing cohort")
if sys.argv[2] == "rl":
    conversion = load("rl_map_conversion/manifest.json")
    if (conversion["cohort_size"] != len(cases)
            or set(conversion["scene_files"]) != {Path(case["scene"]).with_suffix(".json").name for case in cases}):
        raise ValueError("GPUDrive conversion does not match the frozen cohort")
    for filename, hashes in conversion["scene_files"].items():
        paths = (root / "maps" / Path(filename).with_suffix(".pkl"), root / "maps_rl" / filename)
        for path, label in zip(paths, ("snapshot_sha256", "gpudrive_json_sha256"), strict=True):
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[label]:
                raise ValueError(f"GPUDrive input changed: {path}")
    checkpoint = Path("metadata/gpudrive_checkpoint/pretrained.pt")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != conversion["planner_checkpoint_sha256"]:
        raise ValueError("GPUDrive checkpoint changed")
print(f"Verified {len(cases)} distinct trajectories from the frozen roster", flush=True)
'@
    $verify | & $AnalysisPython - $cohort $EgoPolicy
    if ($LASTEXITCODE) { throw 'AV2 crossing cohort verification failed' }

    if (!(Test-Path -LiteralPath (Join-Path $round 'plan.json'))) {
        New-Item -Force -ItemType Directory -Path $round | Out-Null
        $hashes = [ordered]@{}
        $sources = @('controller.py', 'collision_guidance.py', 'geometry.py', 'rollout.py', 'motion_prior.py',
            'collision_evaluation.py', 'av2_matched_sim.py', 'prepare_av2_crossing_rollouts.py',
            'av2_recorded_crossings.py', 'crossing_recorded_route_audit.py', 'motion_compare.py') + $analysis
        foreach ($name in $sources) {
            $source = Join-Path $PSScriptRoot $name
            $hashes[$name] = (Get-FileHash -LiteralPath $source).Hash
            Copy-Item -LiteralPath $source -Destination (Join-Path $round ($name + '.snapshot'))
        }
        foreach ($name in @('PROTOCOL.md', 'scan_roster.json', 'recorded_route_audit.json')) {
            $path = "av2_crossing_confirmatory/$name"
            $hashes[$path] = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $path)).Hash
        }
        $manifest = Get-Content -LiteralPath (Join-Path $cohort 'cohort_testing.json') -Raw | ConvertFrom-Json
        foreach ($file in @($manifest.catalogs) + @($manifest.scenes | ForEach-Object { "maps/$($_.scene)" })) {
            $path = "av2_crossing_confirmatory/$file"
            $hashes[$path] = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $path)).Hash
        }
        $hashes['cohort_testing.json'] = (Get-FileHash -LiteralPath (Join-Path $cohort 'cohort_testing.json')).Hash
        if ($EgoPolicy -eq 'rl') {
            foreach ($path in @('av2_crossing_confirmatory/rl_map_conversion/manifest.json',
                 'av2_crossing_confirmatory/GPU_DRIVE_PROTOCOL.md', '../../metadata/gpudrive_checkpoint/pretrained.pt',
                 '../../policies/rl_policy.py', '../../utils/gpudrive_helpers.py')) {
                $hashes[$path] = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $path)).Hash
            }
        }
        $plan = [ordered]@{seeds = @(16); arms = $arms; ego_policy = $EgoPolicy; hashes = $hashes}
        $plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $round 'plan.json') -Encoding utf8
    }

    if ($AnalysisOnly) {
        if (!(Test-Path -LiteralPath (Join-Path $round 'collision_rows.json') -PathType Leaf)) {
            throw 'Complete collision evaluation before running analysis alone.'
        }
    } else {
        & (Join-Path $PSScriptRoot 'run_collision_round.ps1') -Round $round -Cohort $cohort -Python $Python
    }
    $plan = Get-Content -LiteralPath (Join-Path $round 'plan.json') -Raw | ConvertFrom-Json
    $sourceNames = @($plan.hashes.PSObject.Properties.Name | Where-Object { $_ -cmatch '^[a-z_][a-z_0-9]*\.py$' })
    foreach ($name in $sourceNames) {
        $snapshot = Join-Path $round "$name.snapshot"
        if ((Get-FileHash -LiteralPath $snapshot).Hash -ne $plan.hashes.$name) {
            throw "Archived analysis source changed ($name)"
        }
    }
    $archived = $sourceNames -join ','
    $argsCommon = @('--cohort', $cohort, '--round', $round)
    foreach ($name in $analysis) {
        $script = Join-Path $PSScriptRoot $name
        $options = switch ($name) {
            'crossing_motion_factor_audit.py' { $argsCommon + @('--arms') + @($plan.arms) }
            'crossing_motion_coverage_audit.py' { @('--round', $round) }
            'crossing_confirmation_report.py' { @('--round', $round) }
            default { $argsCommon }
        }
        & $AnalysisPython -u (Join-Path $PSScriptRoot 'run_frozen_sources.py') $round $archived $script @options
        if ($LASTEXITCODE) { throw "$name failed ($LASTEXITCODE)" }
        if ($name -eq 'crossing_motion_factor_audit.py') {
            & $AnalysisPython -u (Join-Path $PSScriptRoot 'run_frozen_sources.py') $round $archived $script @options --horizon-steps 80
            if ($LASTEXITCODE) { throw "$name with long horizon failed ($LASTEXITCODE)" }
        }
    }
} finally {
    Pop-Location
}
