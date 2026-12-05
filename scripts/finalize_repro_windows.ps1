$ErrorActionPreference = 'Stop'
$root = 'D:\scenario-dreamer'
$python = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe'
$run = 'scenario_dreamer_ldm_large_waymo'
$ae = 'scenario_dreamer_autoencoder_waymo'
$checkpoint = Join-Path $root "checkpoints\$run\last.ckpt"
$expectedBytes = 13068645146L
$expectedSha = '06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5'
$sampleDir = Join-Path $root "checkpoints\$run\initial_scene_samples"
$simDir = Join-Path $root "checkpoints\$run\complete_sim_envs"
$jsonDir = Join-Path $root "checkpoints\$run\complete_sim_envs_jsons"
$gtDir = Join-Path $root 'scenario_dreamer_ae_preprocess_waymo\test'
$logDir = Join-Path $root 'checkpoints\windows_pipeline_logs'
$masterLog = Join-Path $root 'finalize_windows.log'
$targetSamples = 50000
$targetSim = 250
Set-Location $root
$env:PROJECT_ROOT = 'D:/scenario-dreamer'
$env:SCRATCH_ROOT = 'D:/scenario-dreamer'
$env:DATASET_ROOT = 'D:/scenario-dreamer'
$env:PYTHONPATH = 'D:/scenario-dreamer'
$env:MPLBACKEND = 'Agg'
$env:WANDB_MODE = 'disabled'
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Path $logDir,$sampleDir -Force | Out-Null

function Write-Log([string]$Message) {
  $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
  Add-Content -LiteralPath $masterLog -Value $line -Encoding utf8
  Write-Output $line
}
function Count-Files([string]$Path,[string]$Filter) {
  if (-not (Test-Path -LiteralPath $Path)) { return 0 }
  return (Get-ChildItem -LiteralPath $Path -File -Filter $Filter -ErrorAction SilentlyContinue | Measure-Object).Count
}
function Get-InitialSceneCount {
  $files = @(Get-ChildItem -LiteralPath $sampleDir -File -Filter '0_*.pkl' -ErrorAction SilentlyContinue)
  $indices = @(
    foreach ($file in $files) {
      if ($file.BaseName -match '^0_(\d+)$') { [int]$Matches[1] }
    }
  ) | Sort-Object
  for ($i = 0; $i -lt $indices.Count; $i++) {
    if ($indices[$i] -ne $i) {
      throw "Initial scene cache has a gap or duplicate near index $i; inspect $sampleDir before resuming."
    }
  }
  return $indices.Count
}
function Invoke-PythonStage([string]$Name,[string]$Script,[string[]]$Overrides) {
  $stageLog = Join-Path $logDir "$Name.log"
  Write-Log "START $Name"
  $global:LASTEXITCODE = 0
  & $python -u $Script @Overrides 2>&1 | Tee-Object -FilePath $stageLog
  $code = $LASTEXITCODE
  Write-Log "END $Name exit=$code"
  if ($code -ne 0) { throw "$Name failed with exit code $code; see $stageLog" }
}

if (-not (Test-Path -LiteralPath $checkpoint)) { throw "Missing checkpoint: $checkpoint" }
$size = (Get-Item -LiteralPath $checkpoint).Length
if ($size -ne $expectedBytes) { throw "Checkpoint size mismatch: $size" }
$hash = (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne $expectedSha) { throw "Checkpoint SHA-256 mismatch: $hash" }
Write-Log "CHECKPOINT size and official SHA-256 verified"

$done = Get-InitialSceneCount
Write-Log "RESUME initial scene cache=$done/$targetSamples"
while ($done -lt $targetSamples) {
  if (Test-Path -LiteralPath (Join-Path $logDir 'STOP')) { throw 'STOP marker requested' }
  $offset = $done
  $chunk = [math]::Min(500 - ($offset % 500),$targetSamples-$offset)
  $tag = $offset.ToString('D5')
  $args = @(
    "hydra.run.dir=D:/scenario-dreamer/slurm_logs/gen_initial_$tag",
    'dataset_name=waymo','model_name=ldm',
    'ldm.eval.mode=initial_scene','ldm.model.num_l2l_blocks=3',
    "ldm.eval.run_name=$run","ldm.model.autoencoder_run_name=$ae",
    "ldm.eval.num_samples=$chunk","ldm.eval.sample_offset=$offset","ldm.eval.seed=$offset",
    'ldm.eval.batch_size=1','ldm.eval.visualize=False','ldm.eval.cache_samples=True'
  )
  Invoke-PythonStage "initial_$tag" 'eval.py' $args
  $newDone = Get-InitialSceneCount
  if ($newDone -le $done) { throw "Initial scene cache did not advance: $done -> $newDone" }
  $done = $newDone
  Write-Log "INITIAL_PROGRESS $done/$targetSamples"
}
if ($done -ne $targetSamples) { throw "Expected $targetSamples scenes; found $done" }
Write-Log "Initial scenes complete; cached samples=$done"

$simCount = Count-Files $simDir '*.pkl'
if ($simCount -lt $targetSim) {
  $args = @(
    'hydra.run.dir=D:/scenario-dreamer/slurm_logs/gen_simenv',
    'dataset_name=waymo','model_name=ldm',
    'ldm.eval.mode=simulation_environments','ldm.model.num_l2l_blocks=3',
    "ldm.eval.run_name=$run","ldm.model.autoencoder_run_name=$ae",
    "ldm.eval.num_samples=$targetSim",'ldm.eval.batch_size=1',
    'ldm.eval.sim_envs.route_length=500','ldm.eval.sim_envs.nocturne_compatible_only=True',
    'ldm.eval.visualize=False'
  )
  Invoke-PythonStage 'simulation_environments' 'eval.py' $args
  $simCount = Count-Files $simDir '*.pkl'
}
if ($simCount -lt $targetSim) { throw "Expected $targetSim generated environments; found $simCount" }
Write-Log "SIM_ENV_PROGRESS $simCount/$targetSim"

$jsonCount = Count-Files $jsonDir '*.json'
if ($jsonCount -lt $targetSim) {
  $args = @(
    'hydra.run.dir=D:/scenario-dreamer/slurm_logs/convert_generated',
    "convert_pickles_to_jsons.path_to_pickles=D:/scenario-dreamer/checkpoints/$run/complete_sim_envs",
    "convert_pickles_to_jsons.path_to_jsons=D:/scenario-dreamer/checkpoints/$run/complete_sim_envs_jsons",
    "convert_pickles_to_jsons.dataset_size=$targetSim"
  )
  Invoke-PythonStage 'convert_generated_jsons' 'data_processing/waymo/convert_pickles_to_jsons.py' $args
  $jsonCount = Count-Files $jsonDir '*.json'
}
if ($jsonCount -lt $targetSim) { throw "Expected $targetSim JSON maps; found $jsonCount" }

$rlDone = Join-Path $root "checkpoints\$run\rl_generated_eval.done"
if (-not (Test-Path -LiteralPath $rlDone)) {
  $args = @(
    'hydra.run.dir=D:/scenario-dreamer/slurm_logs/sim_generated',
    'sim.policy=rl',
    "sim.dataset_path=D:/scenario-dreamer/checkpoints/$run/complete_sim_envs",
    "sim.json_path=D:/scenario-dreamer/checkpoints/$run/complete_sim_envs_jsons",
    'sim.steps=400','sim.agent_scale=0.7','sim.visualize=False'
  )
  Invoke-PythonStage 'rl_generated_eval' 'run_simulation.py' $args
  New-Item -ItemType File -Path $rlDone -Force | Out-Null
}

$candidates = Count-Files $gtDir '*-of-*_*_0_*.pkl'
$evalSet = Join-Path $root 'metadata\waymo_eval_set.pkl'
$evalValid = '0'
if (Test-Path -LiteralPath $evalSet) {
  $env:GT_DIR = $gtDir
  $env:EVAL_SET = $evalSet
  $env:TARGET_COUNT = "$targetSamples"
  $checkCode = 'import os,pickle; p=os.environ["EVAL_SET"]; d=os.environ["GT_DIR"]; n=int(os.environ["TARGET_COUNT"]); fs=pickle.load(open(p,"rb"))["files"] if os.path.isfile(p) else []; print(int(len(fs)==n and all(os.path.isfile(os.path.join(d,x)) for x in fs)))'
  $evalValid = (& $python -c $checkCode | Select-Object -Last 1).Trim()
}
if ($candidates -ge $targetSamples -and $evalValid -ne '1') {
  $args = @('hydra.run.dir=D:/scenario-dreamer/slurm_logs/create_waymo_eval_set','dataset_name=waymo','model_name=ldm')
  Invoke-PythonStage 'create_waymo_eval_set' 'data_processing/waymo/create_waymo_eval_set.py' $args
  $evalValid = (& $python -c $checkCode | Select-Object -Last 1).Trim()
}
if ($candidates -ge $targetSamples -and $evalValid -eq '1') {
  $metrics = Join-Path $root "checkpoints\$run\metrics.pkl"
  if (-not (Test-Path -LiteralPath $metrics)) {
    $args = @('hydra.run.dir=D:/scenario-dreamer/slurm_logs/metrics','dataset_name=waymo','model_name=ldm',
      'ldm.eval.mode=metrics',"ldm.eval.run_name=$run","ldm.model.autoencoder_run_name=$ae")
    Invoke-PythonStage 'paper_metrics' 'eval.py' $args
  }
} else {
  Write-Log "METRICS_PENDING candidates=$candidates evalset_valid=$evalValid"
}
Write-Log 'FULL INFERENCE PIPELINE FINISHED'
