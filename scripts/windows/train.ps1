# =============================================================================
# Train Trackmania Ghost AI on Windows 11
# Supports: Local (all-in-one), Split (3 tabs/windows), Server, Trainer, Worker
# =============================================================================
[CmdletBinding()]
param(
    [string]$Config = "",
    [ValidateSet("Local", "Split", "Server", "Trainer", "Worker", "WslWorker")]
    [string]$Mode = "Local",
    [switch]$LaunchGame,
    [switch]$PositionGame,
    [int]$FocusDelaySeconds = 4,
    [switch]$NoFocus,
    [int]$TestInterval = 10,
    [int]$StartupDelaySeconds = 0,
    [switch]$SeparateWindows,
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

if (-not (Test-Path -LiteralPath $configPath)) {
    Write-Warn "Config file not found at $configPath; built-in defaults will be used."
}

Write-Banner "Trackmania Ghost AI - Training ($Mode Mode)"
Write-Info "Config : $configPath"
Write-Info "Run    : $($cfg.RunName) | Server: $($cfg.ServerIp):$($cfg.ServerPort)"

# Ensure reward.pkl warning is visible before local/worker runs
if ($Mode -in @("Local", "Split", "Worker", "WslWorker")) {
    $rewardFile = Join-Paths @((Get-TmrlDataDir), "reward", "reward.pkl")
    if (-not (Test-Path -LiteralPath $rewardFile)) {
        Write-Warn "No reward trajectory found at $rewardFile."
        Write-Info "If this is your first run on this map, record one first with: scripts\windows\record_reward.cmd"
    }
}

# Optionally launch or reposition TrackMania 2020
if ($LaunchGame) {
    $launchScript = Join-Path $PSScriptRoot "launch_trackmania.ps1"
    $launchArgs = @{ Config = $configPath }
    if (-not [string]::IsNullOrWhiteSpace($GamePath)) { $launchArgs["GamePath"] = $GamePath }
    & $launchScript @launchArgs
} elseif ($PositionGame -and (Get-TrackmaniaProcess)) {
    Set-TrackmaniaWindowLayout -X 0 -Y 0 -Width $cfg.WindowWidth -Height $cfg.WindowHeight | Out-Null
    Write-Ok "Repositioned TrackMania window to (0, 0) $($cfg.WindowWidth)x$($cfg.WindowHeight)."
}

if ($StartupDelaySeconds -gt 0) {
    Write-Info "Waiting $StartupDelaySeconds second(s) before starting $Mode..."
    Start-Sleep -Seconds $StartupDelaySeconds
}

# Handle Split mode (3 separate Windows Terminal tabs or PowerShell windows)
if ($Mode -eq "Split") {
    Write-Step "Launching Server, Trainer, and Worker in separate terminals"
    $selfScript = Join-Path $PSScriptRoot "train.ps1"
    $verboseFlag = if ($VerboseLogs) { " -VerboseLogs" } else { "" }
    $noFocusFlag = if ($NoFocus) { " -NoFocus" } else { "" }

    $wt = Get-Command wt.exe -ErrorAction SilentlyContinue
    if ($wt -and -not $SeparateWindows) {
        Write-Ok "Using Windows Terminal (wt.exe) with 3 tabs..."
        $tab1 = "new-tab --title `"TM Ghost AI - Server`" -d `"$projectRoot`" powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -File `"$selfScript`" -Mode Server -Config `"$configPath`"$verboseFlag"
        $tab2 = "new-tab --title `"TM Ghost AI - Trainer`" -d `"$projectRoot`" powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -File `"$selfScript`" -Mode Trainer -Config `"$configPath`" -StartupDelaySeconds 2$verboseFlag"
        $tab3 = "new-tab --title `"TM Ghost AI - Worker`" -d `"$projectRoot`" powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -File `"$selfScript`" -Mode Worker -Config `"$configPath`" -TestInterval $TestInterval -StartupDelaySeconds 4 -FocusDelaySeconds $FocusDelaySeconds$noFocusFlag$verboseFlag"
        $wtArgLine = "$tab1 ; $tab2 ; $tab3"
        Start-Process -FilePath $wt.Source -ArgumentList $wtArgLine
    } else {
        Write-Ok "Opening 3 PowerShell windows (Server, Trainer, Worker)..."
        $commonPsArgs = @("-NoExit", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $selfScript)

        $sArgs = $commonPsArgs + @("-Mode", "Server", "-Config", $configPath)
        if ($VerboseLogs) { $sArgs += "-VerboseLogs" }
        Start-Process -FilePath "powershell.exe" -WorkingDirectory $projectRoot -ArgumentList $sArgs

        $tArgs = $commonPsArgs + @("-Mode", "Trainer", "-Config", $configPath, "-StartupDelaySeconds", "2")
        if ($VerboseLogs) { $tArgs += "-VerboseLogs" }
        Start-Process -FilePath "powershell.exe" -WorkingDirectory $projectRoot -ArgumentList $tArgs

        $wArgs = $commonPsArgs + @("-Mode", "Worker", "-Config", $configPath, "-TestInterval", "$TestInterval", "-StartupDelaySeconds", "4", "-FocusDelaySeconds", "$FocusDelaySeconds")
        if ($NoFocus) { $wArgs += "-NoFocus" }
        if ($VerboseLogs) { $wArgs += "-VerboseLogs" }
        Start-Process -FilePath "powershell.exe" -WorkingDirectory $projectRoot -ArgumentList $wArgs
    }

    Write-Host ""
    Write-Ok "Launched Server, Trainer, and Worker. Click the TrackMania window if it is not focused automatically."
    exit 0
}

# Build CLI command for single-process modes
$cliArgs = @("--config", $configPath)
if ($VerboseLogs) { $cliArgs += "--verbose" }

Push-Location $projectRoot
try {
    switch ($Mode) {
        "Local" {
            $exe = Get-VenvScript -CommandName "tm-train"
            $cliArgs += "--local"
            if (-not $NoFocus -and (Get-TrackmaniaProcess)) {
                Write-Info "TrackMania window will be focused automatically in $FocusDelaySeconds second(s)..."
                Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
            } elseif (-not (Get-TrackmaniaProcess)) {
                Write-Warn "TrackMania does not appear to be running. Start it before training begins."
            }
            Write-Step "Running: tm-train $($cliArgs -join ' ')"
            & $exe @cliArgs
            exit $LASTEXITCODE
        }
        "Server" {
            $exe = Get-VenvScript -CommandName "tm-server"
            Write-Step "Running: tm-server $($cliArgs -join ' ')"
            & $exe @cliArgs
            exit $LASTEXITCODE
        }
        "Trainer" {
            $exe = Get-VenvScript -CommandName "tm-train"
            $cliArgs += "--trainer-only"
            Write-Step "Running: tm-train $($cliArgs -join ' ')"
            & $exe @cliArgs
            exit $LASTEXITCODE
        }
        { $_ -in @("Worker", "WslWorker") } {
            $exe = Get-VenvScript -CommandName "tm-worker"
            $cliArgs += @("--test-interval", "$TestInterval")
            if ($Mode -eq "WslWorker") {
                Write-Info "WSL2 hybrid worker mode: make sure tm-server and tm-train --trainer-only are running in WSL2."
            }
            if (-not $NoFocus -and (Get-TrackmaniaProcess)) {
                Write-Info "TrackMania window will be focused automatically in $FocusDelaySeconds second(s)..."
                Start-DelayedTrackmaniaFocus -DelaySeconds $FocusDelaySeconds
            } elseif (-not (Get-TrackmaniaProcess)) {
                Write-Warn "TrackMania does not appear to be running. Start it before worker connects."
            }
            Write-Step "Running: tm-worker $($cliArgs -join ' ')"
            & $exe @cliArgs
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
