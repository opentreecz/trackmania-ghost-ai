# =============================================================================
# Windows 11 Diagnostics & Pre-Flight Check for TrackMania + Ghost AI
# =============================================================================
[CmdletBinding()]
param(
    [string]$Config = "",
    [string]$GamePath = "",
    [switch]$RunTmrlCheck
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "common.ps1")

$configPath = Resolve-ConfigPath -Config $Config
$cfg = Get-TrainingYamlSettings -ConfigPath $configPath

$failures = 0
$warnings = 0

function Add-CheckResult {
    param(
        [ValidateSet("OK", "WARN", "FAIL")]
        [string]$Status,
        [string]$Message
    )
    switch ($Status) {
        "OK"   { Write-Ok $Message }
        "WARN" { Write-Warn $Message; $script:warnings++ }
        "FAIL" { Write-Err $Message; $script:failures++ }
    }
}

Write-Banner "Trackmania Ghost AI - Windows 11 Pre-Flight Check"
Write-Info "Config: $configPath (run=$($cfg.RunName), window=$($cfg.WindowWidth)x$($cfg.WindowHeight), server=$($cfg.ServerIp):$($cfg.ServerPort))"

# -----------------------------------------------------------------------------
# 1. System prerequisites
# -----------------------------------------------------------------------------
Write-Step "System Prerequisites"

$osVer = [System.Environment]::OSVersion.Version
if ($osVer.Build -ge 22000) {
    Add-CheckResult "OK" "Windows 11 detected (Build $($osVer.Build)), PowerShell $($PSVersionTable.PSVersion)"
} else {
    Add-CheckResult "WARN" "Windows Build $($osVer.Build) detected (Windows 11 is Build 22000+), PowerShell $($PSVersionTable.PSVersion)"
}

if (Test-VcRedistInstalled) {
    Add-CheckResult "OK" "Visual C++ Redistributable x64 installed"
} else {
    Add-CheckResult "FAIL" "Visual C++ Redistributable x64 missing (install: winget install Microsoft.VCRedist.2015+.x64)"
}

if (Test-ViGEmBusInstalled) {
    Add-CheckResult "OK" "ViGEmBus virtual gamepad driver detected"
} else {
    Add-CheckResult "WARN" "ViGEmBus driver not detected (required for virtual controller input; run setup.cmd or install from ViGEmBus releases)"
}

# -----------------------------------------------------------------------------
# 2. Python environment & packages
# -----------------------------------------------------------------------------
Write-Step "Python Environment & Packages"

$venvPython = Get-VenvPython
if (Test-Path -LiteralPath $venvPython) {
    Add-CheckResult "OK" "Virtual environment found: $venvPython"
    Add-VenvToPath

    $pyCheckCode = @'
import importlib.metadata as metadata
import importlib.util
import json
import sys

info = {
    "python": "%d.%d.%d" % sys.version_info[:3],
    "packages": {},
    "cuda": False,
    "gpu": None,
}

modules = {
    "tmrl": "tmrl",
    "torch": "torch",
    "numpy": "numpy",
    "gymnasium": "gymnasium",
    "rtgym": "rtgym",
    "yaml": "PyYAML",
    "vgamepad": "vgamepad",
    "win32gui": "pywin32",
    "trackmania_ghost_ai": "trackmania-ghost-ai",
}

for mod, dist in modules.items():
    if importlib.util.find_spec(mod) is None:
        info["packages"][mod] = "MISSING: module not importable"
        continue
    try:
        info["packages"][mod] = metadata.version(dist)
    except metadata.PackageNotFoundError:
        info["packages"][mod] = "installed"

try:
    import torch
    info["cuda"] = bool(torch.cuda.is_available())
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
except Exception:
    pass
print(json.dumps(info))
'@

    $pyCheckScript = Join-Path $env:TEMP ("trackmania-ghost-ai-check-{0}.py" -f ([guid]::NewGuid().ToString("N")))
    $pyCheckOutput = $null
    $pyCheckExitCode = 1
    try {
        Set-Content -LiteralPath $pyCheckScript -Value $pyCheckCode -Encoding ASCII
        $pyCheckOutput = & $venvPython $pyCheckScript 2>&1
        $pyCheckExitCode = $LASTEXITCODE
    } finally {
        if (Test-Path -LiteralPath $pyCheckScript) {
            Remove-Item -LiteralPath $pyCheckScript -Force -ErrorAction SilentlyContinue
        }
    }
    if ($pyCheckExitCode -eq 0 -and $pyCheckOutput) {
        try {
            $rawJson = ($pyCheckOutput | Select-Object -Last 1).ToString()
            $info = $rawJson | ConvertFrom-Json -ErrorAction Stop
        } catch {
            Add-CheckResult "FAIL" "Failed to parse package query output: $_"
            $info = $null
        }
    } else {
        $details = ($pyCheckOutput | Select-Object -First 1)
        if ($details) {
            Add-CheckResult "FAIL" "Failed to query packages in .venv: $details"
        } else {
            Add-CheckResult "FAIL" "Failed to query packages in .venv"
        }
        $info = $null
    }

    if ($info) {
        Add-CheckResult "OK" "Python version: $($info.python)"

        foreach ($pkg in @("tmrl", "torch", "numpy", "gymnasium", "rtgym", "yaml", "vgamepad", "win32gui", "trackmania_ghost_ai")) {
            $val = $info.packages.$pkg
            if ($val -and -not ($val.ToString().StartsWith("MISSING:"))) {
                Add-CheckResult "OK" "Package '$pkg': $val"
            } elseif ($pkg -in @("vgamepad", "win32gui")) {
                Add-CheckResult "WARN" "Package '$pkg': $val"
            } else {
                Add-CheckResult "FAIL" "Package '$pkg': $val"
            }
        }

        if ($info.cuda) {
            Add-CheckResult "OK" "PyTorch CUDA enabled: $($info.gpu)"
        } else {
            Add-CheckResult "WARN" "PyTorch CUDA not available (training will run on CPU; re-run setup.cmd on an NVIDIA GPU machine)"
        }

        $vgamepadVersion = $info.packages.vgamepad
        if ($vgamepadVersion -and -not ($vgamepadVersion.ToString().StartsWith("MISSING:"))) {
            # TMRL drives the car through a virtual Xbox 360 controller; create one the same way.
            $padOutput = & $venvPython -c "import vgamepad; vgamepad.VX360Gamepad()" 2>&1
            if ($LASTEXITCODE -eq 0) {
                Add-CheckResult "OK" "Virtual Xbox 360 controller can be created (vgamepad + ViGEmBus)"
            } else {
                Add-CheckResult "FAIL" "Cannot create a virtual Xbox 360 controller: $($padOutput | Select-Object -Last 1)"
                if ("$padOutput" -match "TARGET_NOT_PLUGGED_IN") {
                    $osName = (Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue).Caption
                    $xusbInf = Join-Path $env:WINDIR "INF\xusb22.inf"
                    Write-Info "ViGEmBus is installed, but Windows could not start the virtual controller."
                    Write-Info "OS: $osName | Xbox 360 controller driver present ($xusbInf): $(Test-Path -LiteralPath $xusbInf)"
                    Write-Info "Fix: see Troubleshooting in docs\tutorials\09-platform-windows.md"
                }
            }
        }
    }

    foreach ($cmdName in @("tm-train", "tm-server", "tm-worker", "tm-evaluate")) {
        $shim = Get-VenvScript -CommandName $cmdName
        if (Test-Path -LiteralPath $shim) {
            Add-CheckResult "OK" "CLI entry point ready: $cmdName"
        } else {
            Add-CheckResult "FAIL" "CLI entry point missing: $cmdName (run pip install -e '.[dev]')"
        }
    }
} else {
    Add-CheckResult "FAIL" "Virtual environment missing ($venvPython). Run scripts\windows\setup.cmd first."
}

# -----------------------------------------------------------------------------
# 3. TrackMania 2020, OpenPlanet & TmrlData
# -----------------------------------------------------------------------------
Write-Step "TrackMania 2020, OpenPlanet & TmrlData"

$tmInstall = Find-TrackmaniaInstallation -GamePath $GamePath
if ($tmInstall.Found) {
    Add-CheckResult "OK" "TrackMania 2020 found ($($tmInstall.Source)): $($tmInstall.ExePath)"
} else {
    Add-CheckResult "WARN" "TrackMania 2020 executable not auto-detected (set TRACKMANIA_EXE or pass -GamePath)"
}

if (Test-OpenPlanetInstalled -GameDir $tmInstall.GameDir) {
    Add-CheckResult "OK" "OpenPlanet detected ($(Get-OpenPlanetDir))"
} else {
    Add-CheckResult "FAIL" "OpenPlanet not detected (install from https://openplanet.dev/)"
}

if (Test-TmrlPluginInstalled) {
    Add-CheckResult "OK" "TMRL Grab Data plugin present in $(Join-Path (Get-OpenPlanetDir) 'Plugins')"
} else {
    Add-CheckResult "FAIL" "TMRL plugin not found in OpenplanetNext\Plugins (re-run scripts\windows\setup.cmd)"
}

$tmrlDataDir = Get-TmrlDataDir
if (Test-Path -LiteralPath $tmrlDataDir) {
    Add-CheckResult "OK" "TmrlData directory exists: $tmrlDataDir"
} else {
    Add-CheckResult "FAIL" "TmrlData directory missing ($tmrlDataDir). Run scripts\windows\setup.cmd."
}

$rewardPkl = Join-Paths @($tmrlDataDir, "reward", "reward.pkl")
if (Test-Path -LiteralPath $rewardPkl) {
    $rFile = Get-Item -LiteralPath $rewardPkl
    Add-CheckResult "OK" "Reward trajectory exists: $rewardPkl ($($rFile.Length) bytes, updated $($rFile.LastWriteTime))"
} else {
    Add-CheckResult "WARN" "Reward trajectory not yet recorded ($rewardPkl). Run scripts\windows\record_reward.cmd before training."
}

$weightsDir = Join-Path $tmrlDataDir "weights"
if (Test-Path -LiteralPath $weightsDir) {
    $tmods = @(Get-ChildItem -LiteralPath $weightsDir -Filter "*.tmod" -ErrorAction SilentlyContinue)
    Add-CheckResult "OK" "Weights directory found ($($tmods.Count) .tmod file(s) in $weightsDir)"
} else {
    Add-CheckResult "WARN" "Weights directory not found ($weightsDir)"
}

$mapFound = $false
foreach ($mapDir in (Get-TrackmaniaMapsDirs)) {
    if (Test-Path -LiteralPath $mapDir) {
        $maps = @(Get-ChildItem -LiteralPath $mapDir -Filter "tmrl-*.Map.Gbx" -ErrorAction SilentlyContinue)
        if ($maps.Count -gt 0) {
            Add-CheckResult "OK" "Found $($maps.Count) tmrl map(s) in $mapDir"
            $mapFound = $true
        }
    }
}
if (-not $mapFound) {
    Add-CheckResult "WARN" "No tmrl-*.Map.Gbx maps found in Trackmania\Maps\My Maps or Downloaded (re-run scripts\windows\setup.cmd)"
}

# -----------------------------------------------------------------------------
# 4. Live TrackMania window status
# -----------------------------------------------------------------------------
Write-Step "Running TrackMania Window Status"

$rect = Get-TrackmaniaWindowRect
if ($rect) {
    Add-CheckResult "OK" "TrackMania is running (PID $($rect.Process.Id), Title '$($rect.Title)')"
    if ($rect.IsMinimized) {
        Add-CheckResult "WARN" "TrackMania window is minimized! Run scripts\windows\launch_trackmania.cmd -RepositionOnly"
    } else {
        $posOk = ([Math]::Abs($rect.X) -le 12) -and ([Math]::Abs($rect.Y) -le 12)
        $sizeOk = ([Math]::Abs($rect.Width - $cfg.WindowWidth) -le 32) -and ([Math]::Abs($rect.Height - $cfg.WindowHeight) -le 48)
        if ($posOk -and $sizeOk) {
            Add-CheckResult "OK" "Window geometry: pos=($($rect.X), $($rect.Y)) size=$($rect.Width)x$($rect.Height) (client $($rect.ClientWidth)x$($rect.ClientHeight))"
        } else {
            Add-CheckResult "WARN" "Window geometry pos=($($rect.X), $($rect.Y)) size=$($rect.Width)x$($rect.Height) differs from expected (0, 0) $($cfg.WindowWidth)x$($cfg.WindowHeight). Run: scripts\windows\launch_trackmania.cmd -RepositionOnly"
        }
    }
} else {
    Add-CheckResult "WARN" "TrackMania is not currently running. Launch with: scripts\windows\launch_trackmania.cmd"
}

# -----------------------------------------------------------------------------
# 5. Optional live TMRL environment check
# -----------------------------------------------------------------------------
if ($RunTmrlCheck) {
    Write-Step "Running Live TMRL Environment Check (python -m tmrl --check-environment)"
    $venvPython = Assert-VenvReady
    if ($rect) {
        Write-Info "Focusing TrackMania window in 3 seconds... Drive manually to verify LIDAR."
        Start-DelayedTrackmaniaFocus -DelaySeconds 3
    } else {
        Write-Warn "TrackMania does not appear to be running. Start it before running --check-environment."
    }
    & $venvPython -m tmrl --check-environment
    if ($LASTEXITCODE -ne 0) {
        Add-CheckResult "FAIL" "python -m tmrl --check-environment exited with code $LASTEXITCODE"
    }
}

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
Write-Banner "Pre-Flight Summary"
Write-Host "  Failures : $failures" -ForegroundColor $(if ($failures -gt 0) { "Red" } else { "Green" })
Write-Host "  Warnings : $warnings" -ForegroundColor $(if ($warnings -gt 0) { "Yellow" } else { "Green" })
Write-Host ""

if ($failures -gt 0) {
    exit 1
}
exit 0
