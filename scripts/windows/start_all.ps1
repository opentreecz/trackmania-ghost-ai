# =============================================================================
# One-Command Launcher: TrackMania 2020 + Trackmania Ghost AI on Windows 11
# =============================================================================
[CmdletBinding()]
param(
    [ValidateSet("Train", "Evaluate", "RecordReward", "RecordDemo", "Assist", "CheckEnv")]
    [string]$Action = "Train",
    [ValidateSet("Local", "Split", "Worker", "WslWorker")]
    [string]$Mode = "Local",
    [string]$Config = "",
    [string]$Weights = "",
    [int]$Episodes = 5,
    [switch]$Standalone,
    [string]$GamePath = "",
    [ValidateSet("Auto", "Exe", "Steam", "Ubisoft")]
    [string]$LaunchVia = "Auto",
    [switch]$SkipPrompt,
    [int]$FocusDelaySeconds = 4,
    [switch]$VerboseLogs
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

Assert-VenvReady | Out-Null

$configPath = Resolve-ConfigPath -Config $Config
$cfg = Get-TrainingYamlSettings -ConfigPath $configPath

$actionLabel = if ($Action -eq "Train") { "$Action ($Mode)" } else { $Action }
Write-Banner "TrackMania 2020 + Ghost AI Launcher (Windows 11)"
Write-Info "Action : $actionLabel"
Write-Info "Config : $configPath"

# -----------------------------------------------------------------------------
# 1. Launch and position TrackMania 2020
# -----------------------------------------------------------------------------
Write-Step "Step 1: Launching & Positioning TrackMania 2020"

$launchScript = Join-Path $PSScriptRoot "launch_trackmania.ps1"
$launchArgs = @{
    Config    = $configPath
    LaunchVia = $LaunchVia
}
if (-not [string]::IsNullOrWhiteSpace($GamePath)) {
    $launchArgs["GamePath"] = $GamePath
}
& $launchScript @launchArgs

# -----------------------------------------------------------------------------
# 2. Wait for in-game readiness (map + cockpit view + OpenPlanet plugin)
# -----------------------------------------------------------------------------
if (-not $SkipPrompt) {
    Write-Host "Prepare TrackMania 2020 using the checklist above, then:" -ForegroundColor Cyan
    Read-Host "Press [Enter] when the map is loaded, cockpit view is active, and OpenPlanet TMRL plugin is ready"

    # Re-apply window geometry in case TrackMania shifted while loading the map
    if (Get-TrackmaniaProcess) {
        Set-TrackmaniaWindowLayout -X 0 -Y 0 -Width $cfg.WindowWidth -Height $cfg.WindowHeight | Out-Null
        Write-Ok "Re-verified TrackMania window position (0, 0) and size $($cfg.WindowWidth)x$($cfg.WindowHeight)."
    }
}

# -----------------------------------------------------------------------------
# 3. Start the requested Trackmania Ghost AI action
# -----------------------------------------------------------------------------
Write-Step "Step 2: Starting Trackmania Ghost AI ($Action)"

switch ($Action) {
    "Assist" {
        Add-VenvToPath
        $exe = Get-VenvScript -CommandName "tm-worker"
        Write-Info "Hold F8 to drive. Center controls before releasing F8 to return to AI."
        Write-Info "Corrections save at episode end. Press Ctrl+C here to stop."
        Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
        & $exe --config $configPath --assist
        exit $LASTEXITCODE
    }
    "RecordDemo" {
        Add-VenvToPath
        $exe = Get-VenvScript -CommandName "tm-worker"
        Write-Info "You drive. Use the same map as reward.pkl. Wait for the automatic restart."
        Write-Info "Only finished laps are saved. Press Ctrl+C here to stop recording."
        Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
        & $exe --config $configPath --record-demo
        exit $LASTEXITCODE
    }
    "Train" {
        $trainScript = Join-Path $PSScriptRoot "train.ps1"
        $trainArgs = @{
            Config            = $configPath
            Mode              = $Mode
            FocusDelaySeconds = $FocusDelaySeconds
        }
        if ($VerboseLogs) { $trainArgs["VerboseLogs"] = $true }
        & $trainScript @trainArgs
        exit $LASTEXITCODE
    }
    "Evaluate" {
        $evalScript = Join-Path $PSScriptRoot "evaluate.ps1"
        $evalArgs = @{
            Config            = $configPath
            Episodes          = $Episodes
            FocusDelaySeconds = $FocusDelaySeconds
        }
        if (-not [string]::IsNullOrWhiteSpace($Weights)) { $evalArgs["Weights"] = $Weights }
        if ($Standalone) { $evalArgs["Standalone"] = $true }
        if ($VerboseLogs) { $evalArgs["VerboseLogs"] = $true }
        & $evalScript @evalArgs
        exit $LASTEXITCODE
    }
    "RecordReward" {
        $recScript = Join-Path $PSScriptRoot "record_reward.ps1"
        & $recScript -Config $configPath -FocusDelaySeconds $FocusDelaySeconds
        exit $LASTEXITCODE
    }
    "CheckEnv" {
        $chkScript = Join-Path $PSScriptRoot "check_env.ps1"
        & $chkScript -Config $configPath -RunTmrlCheck
        exit $LASTEXITCODE
    }
}
