# =============================================================================
# Evaluate / Watch Trained Trackmania Ghost AI on Windows 11
# =============================================================================
[CmdletBinding()]
param(
    [string]$Config = "",
    [string]$Weights = "",
    [int]$Episodes = 5,
    [switch]$Standalone,
    [switch]$LaunchGame,
    [switch]$PositionGame,
    [int]$FocusDelaySeconds = 4,
    [switch]$NoFocus,
    [switch]$VerboseLogs,
    [string]$GamePath = ""
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$venvPython = Assert-VenvReady
Add-VenvToPath

$projectRoot = Get-ProjectRoot
$configPath = Resolve-ConfigPath -Config $Config
$cfg = Get-TrainingYamlSettings -ConfigPath $configPath

Write-Banner "Trackmania Ghost AI - Evaluation"
Write-Info "Config   : $configPath"
Write-Info "Mode     : $(if ($Standalone) { 'Standalone (python -m tmrl --test)' } else { 'Project CLI (tm-evaluate)' })"

if ($LaunchGame) {
    $launchScript = Join-Path $PSScriptRoot "launch_trackmania.ps1"
    $launchArgs = @{ Config = $configPath }
    if (-not [string]::IsNullOrWhiteSpace($GamePath)) { $launchArgs["GamePath"] = $GamePath }
    & $launchScript @launchArgs
} elseif ($PositionGame -and (Get-TrackmaniaProcess)) {
    Set-TrackmaniaWindowLayout -X 0 -Y 0 -Width $cfg.WindowWidth -Height $cfg.WindowHeight | Out-Null
    Write-Ok "Repositioned TrackMania window to (0, 0) $($cfg.WindowWidth)x$($cfg.WindowHeight)."
}

if (-not $NoFocus -and (Get-TrackmaniaProcess)) {
    Write-Info "TrackMania window will be focused automatically in $FocusDelaySeconds second(s)..."
    Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
} elseif (-not (Get-TrackmaniaProcess)) {
    Write-Warn "TrackMania does not appear to be running. Launch it with scripts\windows\launch_trackmania.cmd."
}

Push-Location $projectRoot
try {
    if ($Standalone) {
        if (-not [string]::IsNullOrWhiteSpace($Weights)) {
            Write-Warn "-Weights is ignored in -Standalone mode; tmrl loads %USERPROFILE%\TmrlData\weights\<RUN_NAME>.tmod."
        }
        Write-Step "Running standalone test worker: python -m tmrl --test"
        & $venvPython -m tmrl --test
        exit $LASTEXITCODE
    }

    $exe = Get-VenvScript -CommandName "tm-evaluate"
    $cliArgs = @("--config", $configPath, "--episodes", "$Episodes")
    if (-not [string]::IsNullOrWhiteSpace($Weights)) {
        $cliArgs += @("--weights", $Weights)
    }
    if ($VerboseLogs) {
        $cliArgs += "--verbose"
    }

    Write-Step "Running: tm-evaluate $($cliArgs -join ' ')"
    & $exe @cliArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
