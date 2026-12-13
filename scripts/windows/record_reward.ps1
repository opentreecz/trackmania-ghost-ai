# =============================================================================
# Record TMRL Reward Trajectory (reward.pkl) on Windows 11
# =============================================================================
[CmdletBinding()]
param(
    [string]$Config = "",
    [switch]$PositionGame,
    [int]$FocusDelaySeconds = 3,
    [switch]$NoFocus
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$venvPython = Assert-VenvReady
Add-VenvToPath

$configPath = Resolve-ConfigPath -Config $Config
$cfg = Get-TrainingYamlSettings -ConfigPath $configPath

Write-Banner "Trackmania Ghost AI - Record Reward Trajectory"

$proc = Get-TrackmaniaProcess
if (-not $proc) {
    Write-Warn "TrackMania 2020 is not running!"
    Write-Host "Launch it first with: scripts\windows\launch_trackmania.cmd" -ForegroundColor Yellow
    Write-Host "Load your map (e.g. tmrl-test), then re-run this script." -ForegroundColor Yellow
    exit 1
}

if ($PositionGame) {
    Set-TrackmaniaWindowLayout -X 0 -Y 0 -Width $cfg.WindowWidth -Height $cfg.WindowHeight | Out-Null
    Write-Ok "Repositioned TrackMania to (0, 0) $($cfg.WindowWidth)x$($cfg.WindowHeight)."
}

Write-Host ""
Write-Host "Instructions:" -ForegroundColor Yellow
Write-Host "  1. Make sure your track is loaded and the car is at the start line."
Write-Host "  2. Drive one clean lap at ~60-70% speed staying roughly centered on the road."
Write-Host "  3. Do not take shortcuts; recording ends automatically when you cross the finish line."
Write-Host "  4. Press Ctrl+C in this window if you want to cancel and retry."
Write-Host ""

if (-not $NoFocus) {
    Write-Info "Focusing TrackMania window in $FocusDelaySeconds second(s)..."
    Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
}

$rewardFile = Join-Paths @((Get-TmrlDataDir), "reward", "reward.pkl")
$beforeTime = if (Test-Path -LiteralPath $rewardFile) { (Get-Item -LiteralPath $rewardFile).LastWriteTime } else { $null }

& $venvPython -m tmrl --record-reward
$exitCode = $LASTEXITCODE

Write-Host ""
if (Test-Path -LiteralPath $rewardFile) {
    $after = Get-Item -LiteralPath $rewardFile
    if (-not $beforeTime -or $after.LastWriteTime -gt $beforeTime) {
        Write-Ok "Saved new reward trajectory: $rewardFile ($($after.Length) bytes)"
    } else {
        Write-Warn "reward.pkl exists ($rewardFile) but its timestamp did not change."
    }
} else {
    Write-Warn "reward.pkl was not found at $rewardFile."
}

exit $exitCode
