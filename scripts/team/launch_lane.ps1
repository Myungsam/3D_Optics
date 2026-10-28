# Create or reuse a lane worktree and set up its isolated environment (plan 4A.1 item 6).
# Usage (dot-source so the env vars stay in your shell):
#   . .\scripts\team\launch_lane.ps1 -Lane w1-zmx-lexer -BaseRef wave-0
# ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.
param(
    [Parameter(Mandatory = $true)][string]$Lane,
    [string]$BaseRef = "HEAD",
    # Repo used for `git worktree add`; defaults to the checkout containing this script.
    [string]$RepoRoot,
    # Original OneDrive folder (the data root: GUI file-dialog start folder; not in git).
    [string]$DataRoot = $env:OPTRAY_DATA_ROOT,
    [switch]$NoSync
)

$ErrorActionPreference = "Stop"
if (-not $RepoRoot) { $RepoRoot = (Resolve-Path (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..\..")).Path }
if ($Lane -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { throw "Invalid lane id: $Lane" }
if (-not $DataRoot) { throw "OPTRAY_DATA_ROOT is not set; pass -DataRoot <original OneDrive folder>" }

$optrayHome = Join-Path $env:LOCALAPPDATA "optray"
$worktree = Join-Path $optrayHome ("worktrees\" + $Lane)
$branch = "lane/" + $Lane

if (-not (Test-Path (Join-Path $worktree ".git"))) {
    New-Item -ItemType Directory -Force (Split-Path $worktree) | Out-Null
    & git -C $RepoRoot show-ref --verify --quiet ("refs/heads/" + $branch)
    if ($LASTEXITCODE -eq 0) {
        & git -C $RepoRoot worktree add $worktree $branch
    } else {
        & git -C $RepoRoot worktree add -b $branch $worktree $BaseRef
    }
    if ($LASTEXITCODE -ne 0) { throw "git worktree add failed for $Lane" }
}

# Override any setx default so `uv run` never uses another lane's venv/src.
$env:UV_PROJECT_ENVIRONMENT = Join-Path $worktree ".venv"
$env:UV_CACHE_DIR = Join-Path $optrayHome "uv-cache"
$env:UV_LINK_MODE = "hardlink"
$env:OPTRAY_WORKTREE = $worktree
$env:OPTRAY_DATA_ROOT = $DataRoot
$env:OMC_STATE_DIR = Join-Path $optrayHome "omc-state"
New-Item -ItemType Directory -Force (Join-Path $optrayHome "locks") | Out-Null

if (-not $NoSync) {
    Push-Location $worktree
    try {
        & uv sync
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed in $worktree" }
    } finally {
        Pop-Location
    }
}

Write-Host "Lane $Lane ready: $worktree (branch $branch)"
