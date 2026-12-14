param([string]$Until = 'D:\scenario-dreamer\experiments\road_prior_posterior\completion.json')
$ErrorActionPreference = 'Stop'
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class ResearchPowerRequest {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$required = [Convert]::ToUInt32('80000001', 16)
$continuous = [Convert]::ToUInt32('80000000', 16)
if ([ResearchPowerRequest]::SetThreadExecutionState($required) -eq 0) {
    throw 'Unable to request system availability for the active local experiment.'
}
try {
    while (!(Test-Path -LiteralPath $Until)) {
        Start-Sleep -Seconds 20
    }
} finally {
    [ResearchPowerRequest]::SetThreadExecutionState($continuous) | Out-Null
}
