# =============================================================================
# Launch, Resize, Position & Focus TrackMania 2020 on Windows 11
# =============================================================================
[CmdletBinding()]
param(
    [string]$GamePath = "",
    [string]$Config = "",
    [int]$Width = 0,
    [int]$Height = 0,
    [int]$X = 0,
    [int]$Y = 0,
    [ValidateSet("Auto", "Exe", "Steam", "Ubisoft")]
    [string]$LaunchVia = "Auto",
    [switch]$RepositionOnly,
    [switch]$NoWait,
    [int]$WaitTimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$configPath = Resolve-ConfigPath -Config $Config
$cfg = Get-TrainingYamlSettings -ConfigPath $configPath

$targetW = if ($Width -gt 0) { $Width } else { $cfg.WindowWidth }
$targetH = if ($Height -gt 0) { $Height } else { $cfg.WindowHeight }

Write-Banner "TrackMania 2020 Launcher (Windows 11)"
Write-Info "Target window layout: pos=($X, $Y), size=${targetW}x${targetH}"

$proc = Get-TrackmaniaProcess

if ($proc) {
    Write-Ok "TrackMania is already running (PID $($proc.Id), Title '$($proc.MainWindowTitle)')."
} elseif ($RepositionOnly) {
    Write-Err "TrackMania is not running (-RepositionOnly was specified)."
    exit 1
} else {
    Write-Step "Launching TrackMania 2020"
    $tmInstall = Find-TrackmaniaInstallation -GamePath $GamePath

    $launched = $false
    if ($LaunchVia -eq "Steam") {
        Write-Info "Starting via Steam protocol (steam://rungameid/2225070)..."
        Start-Process "steam://rungameid/2225070"
        $launched = $true
    } elseif ($LaunchVia -eq "Ubisoft") {
        Write-Info "Starting via Ubisoft Connect protocol (uplay://launch/5595/0)..."
        Start-Process "uplay://launch/5595/0"
        $launched = $true
    } elseif ($LaunchVia -eq "Exe") {
        if (-not $tmInstall.Found) {
            Write-Err "Trackmania.exe not found. Pass -GamePath 'C:\Path\To\Trackmania.exe'."
            exit 1
        }
        Write-Info "Starting executable: $($tmInstall.ExePath)"
        Start-Process -FilePath $tmInstall.ExePath -WorkingDirectory $tmInstall.GameDir
        $launched = $true
    } else {
        # Auto mode: prefer Steam/Ubisoft URI if installed via them (avoids launcher auth issues),
        # otherwise launch detected executable directly.
        if ($tmInstall.Found -and $tmInstall.Source -eq "Steam") {
            Write-Info "Detected Steam installation ($($tmInstall.ExePath)). Launching via Steam..."
            Start-Process "steam://rungameid/2225070"
            $launched = $true
        } elseif ($tmInstall.Found -and $tmInstall.Source -eq "Ubisoft") {
            Write-Info "Detected Ubisoft installation ($($tmInstall.ExePath)). Launching executable..."
            Start-Process -FilePath $tmInstall.ExePath -WorkingDirectory $tmInstall.GameDir
            $launched = $true
        } elseif ($tmInstall.Found) {
            Write-Info "Detected $($tmInstall.Source) installation. Launching: $($tmInstall.ExePath)"
            Start-Process -FilePath $tmInstall.ExePath -WorkingDirectory $tmInstall.GameDir
            $launched = $true
        } else {
            Write-Warn "Trackmania.exe was not found in standard directories."
            Write-Info "Attempting Steam launch URI (steam://rungameid/2225070)..."
            try {
                Start-Process "steam://rungameid/2225070"
                $launched = $true
            } catch {
                Write-Err "Could not launch TrackMania automatically."
                Write-Host "Pass -GamePath 'C:\Path\To\Trackmania.exe' or start TrackMania manually." -ForegroundColor Yellow
                exit 1
            }
        }
    }

    if ($launched -and -not $NoWait) {
        Write-Info "Waiting up to $WaitTimeoutSeconds seconds for the TrackMania window to appear..."
        $deadline = (Get-Date).AddSeconds($WaitTimeoutSeconds)
        while ((Get-Date) -lt $deadline) {
            $proc = Get-TrackmaniaProcess
            if ($proc) {
                break
            }
            Start-Sleep -Seconds 1
        }

        if (-not $proc) {
            Write-Warn "Timed out waiting for TrackMania window (launcher may still be updating/signing in)."
            Write-Info "Once TrackMania opens, run: scripts\windows\launch_trackmania.cmd -RepositionOnly"
            Write-InGameChecklist -Width $targetW -Height $targetH
            exit 0
        }

        Write-Ok "TrackMania window detected (PID $($proc.Id)). Waiting 2s for window initialization..."
        Start-Sleep -Seconds 2
    }
}

if ($proc) {
    Write-Step "Positioning and resizing TrackMania window"
    $moved = Set-TrackmaniaWindowLayout -X $X -Y $Y -Width $targetW -Height $targetH -Focus
    Start-Sleep -Milliseconds 300
    $rect = Get-TrackmaniaWindowRect

    if ($moved -and $rect) {
        Write-Ok "Window positioned at ($($rect.X), $($rect.Y)), outer=$($rect.Width)x$($rect.Height), client=$($rect.ClientWidth)x$($rect.ClientHeight)"
    } else {
        Write-Warn "MoveWindow reported failure (game may be in Fullscreen mode; switch to Windowed mode in TrackMania Settings -> Graphics -> Display)."
    }
}

Write-InGameChecklist -Width $targetW -Height $targetH
