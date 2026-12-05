param(
    [string]$Python = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe',
    [string]$Labels = (Join-Path $PSScriptRoot 'labels'),
    [string]$Output = $PSScriptRoot,
    [int]$Epochs = 50,
    [int]$BatchSize = 12,
    [int]$Hidden = 64,
    [int]$Seed = 47
)

$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'probe_model.py'
& $Python -B -u $script --labels $Labels --output $Output --epochs $Epochs --batch-size $BatchSize --hidden $Hidden --seed $Seed
exit $LASTEXITCODE
