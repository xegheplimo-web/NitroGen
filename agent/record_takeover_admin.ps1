# Launch the takeover/demo recorder ELEVATED for keyboard input.
#
# The game (fczf.exe) runs elevated; without elevation the low-level keyboard hook sees zero keys
# and the recorder writes a full session of EMPTY action rows (that already happened once: kb1).
# Windows will show one UAC prompt.
#
#   powershell -ExecutionPolicy Bypass -File agent\record_takeover_admin.ps1
#   powershell -ExecutionPolicy Bypass -File agent\record_takeover_admin.ps1 -Seconds 600 -Takeover
#   powershell -ExecutionPolicy Bypass -File agent\record_takeover_admin.ps1 -Out out\fc\dataset\kb2

param(
    [double]$Seconds = 3600,
    [string]$Out = "",
    [switch]$Takeover    # default = pure keyboard demo (--no-model); -Takeover = model plays, you grab
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "agent\record_takeover.py"

if (-not (Test-Path $py)) { throw "python not found: $py" }
if (-not (Test-Path $script)) { throw "recorder not found: $script" }

if ($Out -eq "") {
    $Out = Join-Path $root ("out\fc\dataset\kb_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
} elseif (-not [System.IO.Path]::IsPathRooted($Out)) {
    $Out = Join-Path $root $Out
}
$logDir = Join-Path $root "out\fc"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "takeover_elev.log"

$modeArgs = "--no-model"
if ($Takeover) { $modeArgs = "" }

# -Verb RunAs cannot redirect output and re-quotes its arguments, so the exact command line goes into a
# batch file which cmd.exe then runs elevated -- quoting and redirection behave predictably there.
$bat = Join-Path $logDir "_tk_elev.cmd"
$body = '@echo off' + "`r`n" + '"' + $py + '" "' + $script + '" --human keyboard ' + $modeArgs + ' --seconds ' + $Seconds + ' --out "' + $Out + '" > "' + $log + '" 2>&1' + "`r`n"
Set-Content -Path $bat -Value $body -Encoding ASCII

Write-Host "elevated takeover recorder -> out=$Out log=$log"
if ($Takeover) { Write-Host "mode: TAKEOVER (model on :5555, grab with keys)" } else { Write-Host "mode: DEMO (you play everything)" }
# -WindowStyle Minimized: the elevated console must never sit on top of the game -- a console over the
# capture region contaminates the recorded frames.
Start-Process -FilePath "cmd.exe" -ArgumentList "/c", ('"' + $bat + '"') -WorkingDirectory $root -Verb RunAs -WindowStyle Minimized
