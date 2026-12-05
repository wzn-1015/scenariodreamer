$ErrorActionPreference = 'SilentlyContinue'
$root = 'D:\scenario-dreamer'
$logDir = Join-Path $root 'checkpoints\windows_pipeline_logs'
$masterLog = Join-Path $root 'finalize_windows.log'
$lastStage = ''
$lastProgress = ''
$lastMaster = ''

Write-Output 'Scenario Dreamer clean progress view (Ctrl+C closes this view only).'
while ($true) {
  if (Test-Path -LiteralPath $masterLog) {
    $masterLine = Get-Content -LiteralPath $masterLog -Tail 1
    if ($masterLine -and $masterLine -ne $lastMaster) {
      if ($masterLine -match 'START |END |PROGRESS |FINISHED|failed|ERROR') {
        Write-Output $masterLine
      }
      $lastMaster = $masterLine
    }
  }

  $stage = Get-ChildItem -LiteralPath $logDir -File -Filter '*.log' |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
  if ($stage) {
    if ($stage.BaseName -ne $lastStage) {
      $lastStage = $stage.BaseName
      $lastProgress = ''
      Write-Output "[$(Get-Date -Format 'HH:mm:ss')] Active stage: $lastStage"
    }

    $line = Get-Content -LiteralPath $stage.FullName -Tail 1
    if ($line -match '(?<done>\d+)/(?<total>\d+).*?(?<rate>\d+(?:\.\d+)?s/it)?') {
      $done = [int]$Matches.done
      $total = [int]$Matches.total
      $rate = $Matches.rate
      $progressKey = "$done/$total $rate"
      if ($progressKey -ne $lastProgress) {
        $percent = [math]::Round(100 * $done / $total, 1)
        Write-Output "[$(Get-Date -Format 'HH:mm:ss')] $lastStage $done/$total ($percent%) $rate"
        $lastProgress = $progressKey
      }
    } elseif ($line -match 'Traceback|OutOfMemoryError|RuntimeError|Error:|failed') {
      Write-Output "[$(Get-Date -Format 'HH:mm:ss')] Error details are in $($stage.Name)"
    }
  }
  Start-Sleep -Seconds 2
}
