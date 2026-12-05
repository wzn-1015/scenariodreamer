param(
    [Parameter(Mandatory)] [string] $Cache,
    [Parameter(Mandatory)] [string] $Round,
    [string] $AnalysisPython = 'python'
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cachePath = (Resolve-Path -LiteralPath $Cache).Path
$roundPath = (Resolve-Path -LiteralPath $Round).Path
$analysis = Join-Path $roundPath 'av2_confirmation.json'
$realTurnRate = Join-Path $roundPath 'av2_confirmation_turn_rate.json'
$cohort = Join-Path $roundPath 'matched_sim'

function Invoke-Analysis {
    param([Parameter(Mandatory)] [string] $Script, [Parameter(Mandatory)] [string[]] $Arguments)
    & $AnalysisPython (Join-Path $PSScriptRoot $Script) @Arguments
    if ($LASTEXITCODE) { throw "$Script failed ($LASTEXITCODE)" }
}

$verify = @'
import hashlib
import json
from pathlib import Path
import sys

cache, output = (Path(path) for path in sys.argv[1:])
previous = set()
for name in ("av2_pilot_ids.json", "av2_validation_ids.json"):
    previous.update(json.loads((output.parent / name).read_text(encoding="utf-8")))
scenes = json.loads((output / "av2_validation_ids.json").read_text(encoding="utf-8"))
hashes = json.loads((output / "av2_validation_hashes.json").read_text(encoding="utf-8"))
if len(scenes) != 4096 or scenes != sorted(set(scenes)) or set(scenes) & previous or list(hashes) != scenes:
    raise ValueError("New confirmation IDs must be complete and disjoint")
for scene, files in hashes.items():
    if set(files) != {f"log_map_archive_{scene}.json", f"scenario_{scene}.parquet"}:
        raise ValueError(f"Incomplete file manifest for {scene}")
    for filename, digest in files.items():
        if hashlib.sha256((cache / scene / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected file hash for {scene}/{filename}")
print("Verified 4096 distinct confirmation scenes and 8192 source files", flush=True)
'@

Push-Location -LiteralPath $project
try {
    $env:PYTHONPATH = $project
    $verify | & $AnalysisPython - $cachePath $roundPath
    if ($LASTEXITCODE) { throw 'Confirmation source verification failed' }
    if (!(Test-Path -LiteralPath $analysis)) {
        Invoke-Analysis 'av2_forecast_audit.py' @($cachePath, (Join-Path $roundPath 'av2_validation_ids.json'), $analysis)
    }
    if (!(Test-Path -LiteralPath $realTurnRate)) {
        Invoke-Analysis 'av2_turn_rate_baseline.py' @($cachePath, $analysis, $realTurnRate)
    }
    Invoke-Analysis 'av2_route_support.py' @($cachePath, $analysis, (Join-Path $roundPath 'route_support.json'))
    Invoke-Analysis 'av2_route_gate.py' @($cachePath, $realTurnRate, (Join-Path $roundPath 'route_gate.json'))
    & (Join-Path $PSScriptRoot 'run_av2_matched.ps1') -Cache $cachePath -Source $analysis -Cohort $cohort -Seeds 0,1 -AnalysisPython $AnalysisPython
    foreach ($seed in 0,1) {
        Invoke-Analysis 'av2_matched_turn_rate.py' @($cachePath, $analysis, $cohort, $realTurnRate,
            (Join-Path $cohort "turn_rate_seed$seed.json"), '--seed', "$seed")
    }
    Invoke-Analysis 'av2_seed_summary.py' @((Join-Path $cohort 'turn_rate_seed0.json'),
        (Join-Path $cohort 'turn_rate_seed1.json'), '--baseline', 'turn_rate_cv',
        '--output', (Join-Path $roundPath 'matched_turn_rate.json'))
    Invoke-Analysis 'av2_seed_summary.py' @((Join-Path $cohort 'comparison.json'),
        (Join-Path $cohort 'comparison_seed1.json'), '--output', (Join-Path $roundPath 'matched_planar.json'))
    Invoke-Analysis 'av2_censor_bounds.py' @($analysis, (Join-Path $cohort 'comparison.json'),
        (Join-Path $cohort 'comparison_seed1.json'), '--output', (Join-Path $roundPath 'censor_bounds.json'))
} finally {
    Pop-Location
}
