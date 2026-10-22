# Launch the FC Online behavioural-cloning recorder ELEVATED.
#
# The game (fczf.exe) runs elevated, and Windows UIPI silently drops both Raw Input and low-level
# keyboard hooks for a higher-integrity foreground window -- a medium-integrity recorder records zero
# keys. So the recorder must run elevated; Windows will show one UAC prompt.
#
#   powershell -ExecutionPolicy Bypass -File agent\record_fc_admin.ps1 -Seconds 900 -Fps 12
#   powershell -ExecutionPolicy Bypass -File agent\record_fc_admin.ps1 -Seconds 600 -Out out\fc\dataset\session1

param(
    [double]$Seconds = 1800,
    [double]$Fps = 12,
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "agent\record_fc.py"

if (-not (Test-Path $py)) { throw "python not found: $py" }
if (-not (Test-Path $script)) { throw "recorder not found: $script" }

if ($Out -eq "") {
    $Out = Join-Path $root ("out\fc\dataset\" + (Get-Date -Format "yyyyMMdd_HHmmss"))
} elseif (-not [System.IO.Path]::IsPathRooted($Out)) {
    $Out = Join-Path $root $Out
}
$logDir = Join-Path $root "out\fc"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "recorder_elev.log"

# -Verb RunAs cannot redirect output and re-quotes its arguments, so the exact command line goes into a
# batch file which cmd.exe then runs elevated -- quoting and redirection behave predictably there.
$bat = Join-Path $logDir "_rec_elev.cmd"
$body = '@echo off' + "`r`n" + '"' + $py + '" "' + $script + '" --seconds ' + $Seconds + ' --fps ' + $Fps + ' --out "' + $Out + '" > "' + $log + '" 2>&1' + "`r`n"
Set-Content -Path $bat -Value $body -Encoding ASCII

Write-Host "elevated recorder -> out=$Out log=$log bat=$bat"
# -WindowStyle Minimized: the elevated console must never sit on top of the game -- a console over the
# capture region contaminates the recorded frames (seen in session ui_20261018_023010).
Start-Process -FilePath "cmd.exe" -ArgumentList "/c", ('"' + $bat + '"') -WorkingDirectory $root -Verb RunAs -WindowStyle Minimized
