# Set, clear or show the scheduler drain flag (no new lanes start while it exists).
# Usage: .\scripts\team\drain.ps1 on|off|status
# The flag lives in the shared locks dir (tests/_infra/locks.py drain_flag_path()).
# ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.
param(
    [ValidateSet("on", "off", "status")][string]$Action = "status"
)

$ErrorActionPreference = "Stop"
if ($env:OPTRAY_LOCK_DIR) { $lockDir = $env:OPTRAY_LOCK_DIR }
else { $lockDir = Join-Path $env:LOCALAPPDATA "optray\locks" }
New-Item -ItemType Directory -Force $lockDir | Out-Null
$flag = Join-Path $lockDir "drain.flag"

switch ($Action) {
    "on" {
        # No pid in the file: a drain must outlive this shell (a pid would make the python side drop it as stale).
        Set-Content -Path $flag -Value ((Get-Date).ToString("o")) -Encoding Ascii
        Write-Host "drain ON ($flag)"
    }
    "off" {
        Remove-Item -Path $flag -Force -ErrorAction SilentlyContinue
        Write-Host "drain OFF"
    }
    "status" {
        if (Test-Path $flag) { Write-Host "drain ON since $(Get-Content $flag -TotalCount 1)" }
        else { Write-Host "drain OFF" }
    }
}
