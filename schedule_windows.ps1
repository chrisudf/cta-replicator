# Register the daily report as a Windows Scheduled Task.
#
#   .\schedule_windows.ps1              # every day at 08:15 local time
#   .\schedule_windows.ps1 -At 09:00    # different time
#   .\schedule_windows.ps1 -Remove      # unregister
#
# 08:15 Brisbane is ~2h after the US close in northern summer (16:00 EDT =
# 06:00 AEST next day) and ~1h in winter (16:00 EST = 07:00 AEST) — both are
# clear of the 16:15 ET settle buffer the script itself enforces.
# Runs as the current user, no elevation needed.

[CmdletBinding()]
param(
    [string]$At = "08:15",
    [string]$TaskName = "cta-replicator",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Unregistered scheduled task '$TaskName'."
    return
}

$python = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "cta_replicator.py"
$log    = Join-Path $root "reports\scheduled.log"

if (-not (Test-Path $python)) {
    throw "venv not found at $python — run: python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt"
}

New-Item -ItemType Directory -Force (Join-Path $root "reports") | Out-Null

# powershell.exe wrapper so both stdout and stderr land in the log (*> redirects
# every stream); Task Scheduler on its own cannot redirect output.
$inner = "& '$python' '$script' *> '$log'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -Command `"$inner`"" `
    -WorkingDirectory $root

$trigger = New-ScheduledTaskTrigger -Daily -At $At

# StartWhenAvailable: if the machine was asleep at 08:15, run on next wake
# rather than skipping the day entirely.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Force `
    -Description "Daily CTA replication report (writes reports/YYYY-MM-DD.md)" | Out-Null

Write-Host "Registered '$TaskName' — daily at $At."
Write-Host "  log:    $log"
Write-Host "  test:   Start-ScheduledTask -TaskName $TaskName"
Write-Host "  status: Get-ScheduledTaskInfo -TaskName $TaskName"
