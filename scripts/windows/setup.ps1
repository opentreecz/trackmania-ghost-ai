# =============================================================================
# Windows 11 First-Time Setup for TrackMania 2020 + Trackmania Ghost AI
# =============================================================================
[CmdletBinding()]
param(
    [switch]$SkipPythonSetup,
    [switch]$SkipTmrlInit,
    [switch]$CpuOnly,
    [string]$CudaIndexUrl = "https://download.pytorch.org/whl/cu124",
    [switch]$InstallVcRedist,
    [switch]$InstallOpenPlanet,
    [string]$GamePath = "",
    [switch]$ForceRecreateVenv
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$projectRoot = Get-ProjectRoot
Write-Banner "Trackmania Ghost AI - Windows 11 Setup"
Write-Info "Project root: $projectRoot"

$tmrlResourcesUrl = "https://github.com/trackmania-rl/tmrl/releases/download/v0.6.0/resources.zip"

function Initialize-TmrlDataFromResourcesZip {
    param(
        [Parameter(Mandatory = $true)][string]$TmrlDataDir,
        [Parameter(Mandatory = $true)][string]$ResourcesUrl
    )

    $zipPath = Join-Path $env:TEMP ("tmrl-resources-{0}.zip" -f ([guid]::NewGuid().ToString("N")))

    try {
        Write-Info "Downloading TMRL resources with Windows networking stack..."
        try {
            Invoke-WebRequest -Uri $ResourcesUrl -OutFile $zipPath -UseBasicParsing
        } catch {
            $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
            if (-not $curl) {
                throw
            }
            Write-Warn "Invoke-WebRequest failed: $_"
            Write-Info "Retrying download with curl.exe..."
            & $curl.Source -L $ResourcesUrl -o $zipPath
            if ($LASTEXITCODE -ne 0) {
                throw "curl.exe exited with code $LASTEXITCODE"
            }
        }

        if (-not (Test-Path -LiteralPath $zipPath)) {
            throw "Downloaded resources archive was not created: $zipPath"
        }

        if (Test-Path -LiteralPath $TmrlDataDir) {
            Write-Info "Removing incomplete TmrlData directory: $TmrlDataDir"
            Remove-Item -LiteralPath $TmrlDataDir -Recurse -Force
        }

        $folders = @("checkpoints", "dataset", "reward", "weights", "config")
        foreach ($folder in $folders) {
            New-Item -ItemType Directory -Path (Join-Path $TmrlDataDir $folder) -Force | Out-Null
        }

        Write-Info "Extracting TMRL resources to $TmrlDataDir ..."
        Expand-Archive -LiteralPath $zipPath -DestinationPath $TmrlDataDir -Force

        $resourcesDir = Join-Path $TmrlDataDir "resources"
        $requiredFiles = @(
            (Join-Path $resourcesDir "config.json"),
            (Join-Path $resourcesDir "reward.pkl"),
            (Join-Path $resourcesDir "SAC_4_LIDAR_pretrained.tmod"),
            (Join-Path $resourcesDir "SAC_4_imgs_pretrained.tmod")
        )
        foreach ($requiredFile in $requiredFiles) {
            if (-not (Test-Path -LiteralPath $requiredFile)) {
                throw "Expected resource file not found after extraction: $requiredFile"
            }
        }

        Copy-Item -LiteralPath (Join-Path $resourcesDir "config.json") -Destination (Join-Path $TmrlDataDir "config") -Force
        Copy-Item -LiteralPath (Join-Path $resourcesDir "reward.pkl") -Destination (Join-Path $TmrlDataDir "reward") -Force
        Copy-Item -LiteralPath (Join-Path $resourcesDir "SAC_4_LIDAR_pretrained.tmod") -Destination (Join-Path $TmrlDataDir "weights") -Force
        Copy-Item -LiteralPath (Join-Path $resourcesDir "SAC_4_imgs_pretrained.tmod") -Destination (Join-Path $TmrlDataDir "weights") -Force

        Write-Ok "TMRL resources initialized from fallback download."
        return $true
    } catch {
        Write-Warn "Fallback TMRL resource initialization failed: $_"
        Write-Info "Manual download URL: $ResourcesUrl"
        Write-Info "Extract it to: $TmrlDataDir"
        return $false
    } finally {
        if (Test-Path -LiteralPath $zipPath) {
            Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        }
    }
}

# -----------------------------------------------------------------------------
# 1. System & Visual C++ Redistributable x64
# -----------------------------------------------------------------------------
Write-Step "1/7 Checking Windows environment & Visual C++ Redistributable x64"

$osInfo = [System.Environment]::OSVersion.Version
Write-Info "Windows version: $($osInfo.Major).$($osInfo.Minor) (Build $($osInfo.Build))"

if (Test-VcRedistInstalled) {
    Write-Ok "Visual C++ Redistributable x64 is installed."
} else {
    Write-Warn "Visual C++ Redistributable x64 was not detected (required by OpenPlanet)."
    if ($InstallVcRedist) {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            Write-Info "Installing Visual C++ Redistributable x64 via winget..."
            & winget install --id Microsoft.VCRedist.2015+.x64 --exact --accept-source-agreements --accept-package-agreements
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "Visual C++ Redistributable x64 installed."
            } else {
                Write-Warn "winget install returned exit code $LASTEXITCODE. Install manually: https://aka.ms/vs/17/release/vc_redist.x64.exe"
            }
        } else {
            Write-Warn "winget not found. Download manually: https://aka.ms/vs/17/release/vc_redist.x64.exe"
        }
    } else {
        Write-Info "Install with: winget install Microsoft.VCRedist.2015+.x64"
        Write-Info "Or re-run setup with -InstallVcRedist (or download https://aka.ms/vs/17/release/vc_redist.x64.exe)"
    }
}

# -----------------------------------------------------------------------------
# 2. TrackMania 2020 & OpenPlanet check
# -----------------------------------------------------------------------------
Write-Step "2/7 Checking TrackMania 2020 & OpenPlanet"

$tmInstall = Find-TrackmaniaInstallation -GamePath $GamePath
if ($tmInstall.Found) {
    Write-Ok "TrackMania found ($($tmInstall.Source)): $($tmInstall.ExePath)"
} else {
    Write-Warn "TrackMania 2020 executable not auto-detected."
    Write-Info "Install free Trackmania Starter Access via Steam, Ubisoft Connect, or Epic Games,"
    Write-Info "launch it once, or pass -GamePath 'C:\Path\To\Trackmania.exe'."
}

if (Test-OpenPlanetInstalled -GameDir $tmInstall.GameDir) {
    Write-Ok "OpenPlanet detected ($(Get-OpenPlanetDir))."
} else {
    Write-Warn "OpenPlanet was not detected."
    if ($InstallOpenPlanet) {
        $installerPath = Join-Path $env:TEMP "OpenplanetInstaller.exe"
        Write-Info "Downloading OpenPlanet installer to $installerPath ..."
        try {
            Invoke-WebRequest -Uri "https://openplanet.dev/download/next" -OutFile $installerPath -UseBasicParsing
            Write-Info "Launching OpenPlanet installer (follow the installer prompts)..."
            Start-Process -FilePath $installerPath -Wait
            if (Test-OpenPlanetInstalled -GameDir $tmInstall.GameDir) {
                Write-Ok "OpenPlanet installed."
            } else {
                Write-Warn "OpenPlanet directory not created yet. Launch TrackMania once and press F3 to finish initialization."
            }
        } catch {
            Write-Warn "Could not download/run OpenPlanet installer automatically: $_"
            Write-Info "Download manually from: https://openplanet.dev/"
        }
    } else {
        Write-Info "Download and run the OpenPlanet installer from https://openplanet.dev/"
        Write-Info "Or re-run setup with -InstallOpenPlanet."
    }
}

# -----------------------------------------------------------------------------
# 3. Python 3.10+ & Virtual Environment
# -----------------------------------------------------------------------------
Write-Step "3/7 Setting up Python virtual environment (.venv)"

$venvDir = Get-VenvDir
$venvPython = Get-VenvPython

if (-not $SkipPythonSetup) {
    if ($ForceRecreateVenv -and (Test-Path -LiteralPath $venvDir)) {
        Write-Info "Removing existing .venv (-ForceRecreateVenv)..."
        Remove-Item -LiteralPath $venvDir -Recurse -Force
    }

    if (-not (Test-Path -LiteralPath $venvPython)) {
        $sysPy = Find-SystemPython
        if (-not $sysPy) {
            Write-Err "Python 3.10+ not found on this machine."
            Write-Host "Install Python 3.11 via winget:" -ForegroundColor Yellow
            Write-Host "  winget install Python.Python.3.11" -ForegroundColor White
            Write-Host "Or download from https://www.python.org/downloads/ (check 'Add Python to PATH')." -ForegroundColor Yellow
            exit 1
        }
        Write-Ok "Found Python $($sysPy.Version) at $($sysPy.Executable)"
        Write-Info "Creating virtual environment in $venvDir ..."
        $venvArgs = @()
        if ($sysPy.PrefixArgs) { $venvArgs += $sysPy.PrefixArgs }
        $venvArgs += @("-m", "venv", $venvDir)
        & $sysPy.Executable @venvArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Failed to create virtual environment."
            exit 1
        }
    } else {
        Write-Ok "Using existing virtual environment: $venvDir"
    }

    Add-VenvToPath

    Write-Info "Upgrading pip, setuptools, and wheel..."
    & $venvPython -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) {
        Write-Err "pip upgrade failed."
        exit 1
    }

    # -------------------------------------------------------------------------
    # 4. PyTorch (CUDA if NVIDIA GPU present) & project packages
    # -------------------------------------------------------------------------
    Write-Step "4/7 Installing PyTorch & trackmania-ghost-ai"

    if (-not $CpuOnly -and (Test-NvidiaGpuAvailable)) {
        Write-Ok "NVIDIA GPU detected via nvidia-smi. Installing CUDA-enabled PyTorch ($CudaIndexUrl)..."
        & $venvPython -m pip install torch --index-url $CudaIndexUrl
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "CUDA PyTorch install failed. Falling back to default PyPI PyTorch wheel."
        }
    } elseif ($CpuOnly) {
        Write-Info "CPU-only mode requested (-CpuOnly); using default PyTorch wheel."
    } else {
        Write-Info "No NVIDIA GPU detected; using default PyTorch wheel."
    }

    Write-Info "Installing trackmania-ghost-ai in editable mode with dev dependencies..."
    Push-Location $projectRoot
    try {
        & $venvPython -m pip install -e ".[dev]"
        if ($LASTEXITCODE -ne 0) {
            Write-Err "pip install -e '.[dev]' failed."
            exit 1
        }
    } finally {
        Pop-Location
    }

    # Ensure pywin32 is available for TMRL window capture on Windows
    Write-Info "Ensuring Windows dependencies (pywin32) are installed..."
    & $venvPython -m pip install pywin32
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "pywin32 installation returned non-zero exit code ($LASTEXITCODE)."
    }

    Write-Ok "Python environment and package installation complete."
} else {
    Write-Info "Skipping Python setup (-SkipPythonSetup)."
    $venvPython = Assert-VenvReady
    Add-VenvToPath
}

# -----------------------------------------------------------------------------
# 5. Initialise tmrl & ViGEmBus driver
# -----------------------------------------------------------------------------
Write-Step "5/7 Initialising tmrl (TmrlData & ViGEmBus virtual gamepad)"

if (-not $SkipTmrlInit) {
    Write-Info "Running 'python -m tmrl --install'..."
    Write-Info "NOTE: Accept the ViGEmBus virtual gamepad driver prompt if Windows asks."
    & $venvPython -m tmrl --install
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "'python -m tmrl --install' exited with code $LASTEXITCODE."
        $tmrlDataDirForFallback = Get-TmrlDataDir
        $tmrlConfigForFallback = Join-Paths @($tmrlDataDirForFallback, "config", "config.json")
        if (Test-Path -LiteralPath $tmrlConfigForFallback) {
            Write-Info "TmrlData config already exists; skipping resource fallback and checking tmrl import..."
            & $venvPython -c "import importlib.metadata as md; import tmrl; print('tmrl import OK; package version:', md.version('tmrl'))"
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "tmrl import failed even though TmrlData config exists."
            }
        } else {
            Write-Info "Attempting fallback TmrlData initialisation from resources.zip..."
            $fallbackSucceeded = Initialize-TmrlDataFromResourcesZip -TmrlDataDir $tmrlDataDirForFallback -ResourcesUrl $tmrlResourcesUrl
            if ($fallbackSucceeded) {
                Write-Info "Checking tmrl import after fallback initialisation..."
                & $venvPython -c "import importlib.metadata as md; import tmrl; print('tmrl import OK; package version:', md.version('tmrl'))"
                if ($LASTEXITCODE -ne 0) {
                    Write-Warn "tmrl import still failed after fallback resource initialization."
                }
            }
        }
    }
} else {
    Write-Info "Skipping tmrl initialisation (-SkipTmrlInit)."
}

$tmrlDataDir = Get-TmrlDataDir
if (Test-Path -LiteralPath $tmrlDataDir) {
    Write-Ok "TmrlData directory exists: $tmrlDataDir"
} else {
    Write-Warn "TmrlData directory not found at $tmrlDataDir."
}

if (Test-ViGEmBusInstalled) {
    Write-Ok "ViGEmBus virtual gamepad driver is installed."
} else {
    Write-Warn "ViGEmBus driver was not detected. TMRL needs ViGEmBus to send controller inputs."
    Write-Info "Install manually from: https://github.com/ViGEm/ViGEmBus/releases"
}

# -----------------------------------------------------------------------------
# 6. Copy TMRL OpenPlanet plugin
# -----------------------------------------------------------------------------
Write-Step "6/7 Syncing TMRL OpenPlanet plugin"

$srcPluginsDir = Join-Paths @($tmrlDataDir, "resources", "Plugins")
$dstPluginsDir = Join-Path (Get-OpenPlanetDir) "Plugins"

if (Test-Path -LiteralPath $srcPluginsDir) {
    if (-not (Test-Path -LiteralPath $dstPluginsDir)) {
        New-Item -ItemType Directory -Path $dstPluginsDir -Force | Out-Null
    }
    $pluginItems = Get-ChildItem -LiteralPath $srcPluginsDir -ErrorAction SilentlyContinue
    if ($pluginItems) {
        foreach ($item in $pluginItems) {
            Copy-Item -LiteralPath $item.FullName -Destination $dstPluginsDir -Recurse -Force
            Write-Ok "Copied plugin item '$($item.Name)' -> $dstPluginsDir"
        }
    } else {
        Write-Warn "No files found in $srcPluginsDir."
    }
} else {
    Write-Warn "Source plugin directory not found: $srcPluginsDir"
    Write-Info "Ensure 'python -m tmrl --install' completed successfully."
}

# -----------------------------------------------------------------------------
# 7. Copy TMRL practice maps to TrackMania Maps folder
# -----------------------------------------------------------------------------
Write-Step "7/7 Installing TMRL practice track maps"

$resourcesDir = Join-Path $tmrlDataDir "resources"
$mapFiles = @()
if (Test-Path -LiteralPath $resourcesDir) {
    $mapFiles = @(Get-ChildItem -LiteralPath $resourcesDir -Filter "*.Map.Gbx" -Recurse -ErrorAction SilentlyContinue)
}

if ($mapFiles.Count -gt 0) {
    $targetMapDirs = Get-TrackmaniaMapsDirs
    foreach ($dir in $targetMapDirs) {
        if (-not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
        foreach ($map in $mapFiles) {
            Copy-Item -LiteralPath $map.FullName -Destination (Join-Path $dir $map.Name) -Force
        }
        Write-Ok "Copied $($mapFiles.Count) map(s) to: $dir"
    }
} else {
    Write-Warn "No *.Map.Gbx files found under $resourcesDir."
}

# -----------------------------------------------------------------------------
# Summary & Next Steps
# -----------------------------------------------------------------------------
Write-Banner "Windows 11 Setup Finished"
Write-Host "Next steps:" -ForegroundColor Green
Write-Host "  1. Verify environment:          scripts\windows\check_env.cmd"
Write-Host "  2. Launch & position TM2020:    scripts\windows\launch_trackmania.cmd"
Write-Host "  3. Record reward trajectory:    scripts\windows\record_reward.cmd"
Write-Host "  4. Start TM2020 + Ghost AI:     scripts\windows\start_all.cmd"
Write-Host ""
Write-Host "Or run training directly:" -ForegroundColor Gray
Write-Host "  scripts\windows\train.cmd                  (all-in-one local mode)"
Write-Host "  scripts\windows\train.cmd -Mode Split      (Server / Trainer / Worker in 3 tabs)"
Write-Host "  scripts\windows\evaluate.cmd -Standalone   (watch trained AI drive)"
Write-Host ""
