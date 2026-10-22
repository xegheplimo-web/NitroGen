# Registers the NitroGen_AutoTrain scheduled task: after logon, run one auto-train gate
# check every 10 minutes (agent/auto_train.py --once). The task invokes the verified
# learning loop only when a new VALID human session exists and no bot/recorder/training
# is running; it never promotes.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File agent\auto_train_install.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File agent\auto_train_install.ps1 -Uninstall
#   powershell -NoProfile -ExecutionPolicy Bypass -File agent\auto_train_install.ps1 -Python C:\path\python.exe
#
# The task definition is written as Task Scheduler XML and registered with schtasks.exe:
# on this box the Register-ScheduledTask cmdlet needs elevation but schtasks /Create does
# not, and neither schtasks /RI nor New-ScheduledTaskTrigger -AtLogon can express a
# repetition interval on a logon trigger -- the XML can.

param(
    [string]$Python = "E:\NitroGen-main\.venv\Scripts\python.exe",
    [int]$EveryMinutes = 10,
    [string]$TaskName = "NitroGen_AutoTrain",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

if ($Uninstall) {
    schtasks /Delete /TN $TaskName /F | Out-Null  # deleting an absent task still exits "removed"
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        throw "task $TaskName still present after delete"
    }
    Write-Host "[install] removed task $TaskName"
    return
}

if (-not (Test-Path $Python)) { throw "python not found: $Python" }
if (-not (Test-Path (Join-Path $root "agent\auto_train.py"))) { throw "watcher not found under $root\agent" }

# S4U = "run whether or not the user is logged on"; creating one needs elevation on this
# box (the non-interactive token is treated as out-of-session persistence). Without admin
# rights we fall back to InteractiveToken -- the exact mode Hermes_Gateway runs under,
# which covers every real case here: recorders and bots only ever run in this session.
$elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
            ).IsInRole([Security.Principal.WindowsBuiltinRole]::Administrator)
$logonType = if ($elevated) { "S4U" } else { "InteractiveToken" }

$argLine = "-m agent.auto_train --once"
Write-Host "[install] action: `"$Python`" $argLine   (cwd: $root)"
if (-not $elevated) {
    Write-Host "[install] not elevated -> LogonType InteractiveToken (runs while $me is logged on; re-run elevated for S4U 'logged on or not')"
}

# Hermes_Gateway pattern: a logon trigger + a repetition interval. The repetition is also
# what makes the task Stop-Process-safe: if a cleanup kills a run mid-flight nothing is
# wedged -- the next tick simply re-evaluates the gate (--once is idempotent). Repetition
# has no Duration element = repeat indefinitely.
$xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>NitroGen auto-train: every $EveryMinutes min, one ledger gate check then agent/learning_loop.py (never --promote).</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>$me</UserId>
      <Repetition>
        <Interval>PT${EveryMinutes}M</Interval>
      </Repetition>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>$me</UserId>
      <LogonType>$logonType</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>$Python</Command>
      <Arguments>$argLine</Arguments>
      <WorkingDirectory>$root</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@

# schtasks /Create /XML wants UTF-16; /F overwrites = re-running this script is idempotent.
$xmlPath = Join-Path $env:TEMP "$TaskName.xml"
[System.IO.File]::WriteAllText($xmlPath, $xml, [System.Text.Encoding]::Unicode)
schtasks /Create /TN $TaskName /XML $xmlPath /F
if ($LASTEXITCODE -ne 0) { throw "schtasks /Create failed ($LASTEXITCODE)" }
Remove-Item $xmlPath -Force

# A clean register call proves nothing about the stored action -- read it back.
$back = Get-ScheduledTask -TaskName $TaskName
Write-Host "[install] resolved action : $($back.Actions[0].Execute) $($back.Actions[0].Arguments)"
Write-Host "[install] trigger         : $($back.Triggers[0].CimClass.CimClassName) -User $me, every $($back.Triggers[0].Repetition.Interval), principal=$($back.Principal.UserId) ($($back.Principal.LogonType))"
