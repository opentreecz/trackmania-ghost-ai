# =============================================================================
# Shared Windows 11 PowerShell helpers for Trackmania Ghost AI
# Compatible with Windows PowerShell 5.1 and PowerShell 7+
# =============================================================================

Set-StrictMode -Version Latest

function Join-Paths {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Parts
    )
    $result = $Parts[0]
    for ($i = 1; $i -lt $Parts.Length; $i++) {
        $result = Join-Path $result $Parts[$i]
    }
    return $result
}

function Write-Banner {
    param([Parameter(Mandatory = $true)][string]$Title)
    $line = "=" * 72
    Write-Host ""
    Write-Host $line -ForegroundColor Cyan
    Write-Host "  $Title" -ForegroundColor Cyan
    Write-Host $line -ForegroundColor Cyan
}

function Write-Step {
    param([Parameter(Mandatory = $true)][string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Info {
    param([Parameter(Mandatory = $true)][string]$Message)
    Write-Host "[INFO] $Message" -ForegroundColor Gray
}

function Write-Ok {
    param([Parameter(Mandatory = $true)][string]$Message)
    Write-Host "[OK]   $Message" -ForegroundColor Green
}

function Write-Warn {
    param([Parameter(Mandatory = $true)][string]$Message)
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Write-Err {
    param([Parameter(Mandatory = $true)][string]$Message)
    Write-Host "[FAIL] $Message" -ForegroundColor Red
}

function Get-ProjectRoot {
    # common.ps1 lives in <repo>\scripts\windows\common.ps1
    $scriptsDir = Split-Path -Parent $PSScriptRoot
    return (Split-Path -Parent $scriptsDir)
}

function Get-DefaultConfigPath {
    $root = Get-ProjectRoot
    return (Join-Paths @($root, "configs", "training.yaml"))
}

function Resolve-ConfigPath {
    param([string]$Config)
    if ([string]::IsNullOrWhiteSpace($Config)) {
        return (Get-DefaultConfigPath)
    }
    if ([System.IO.Path]::IsPathRooted($Config)) {
        return $Config
    }
    $fromCwd = Join-Path (Get-Location).Path $Config
    if (Test-Path -LiteralPath $fromCwd) {
        return (Resolve-Path -LiteralPath $fromCwd).Path
    }
    $fromRoot = Join-Path (Get-ProjectRoot) $Config
    return $fromRoot
}

function Get-TrainingYamlSettings {
    param([string]$ConfigPath)

    $settings = @{
        RunName      = "ghost-ai-default"
        WindowWidth  = 958
        WindowHeight = 488
        ServerIp     = "127.0.0.1"
        ServerPort   = 6666
        LocalMode    = $true
    }

    if ([string]::IsNullOrWhiteSpace($ConfigPath) -or -not (Test-Path -LiteralPath $ConfigPath)) {
        return $settings
    }

    $section = ""
    foreach ($rawLine in (Get-Content -LiteralPath $ConfigPath)) {
        $line = ($rawLine -replace '#.*$', '').TrimEnd()
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        if ($line -match '^([A-Za-z0-9_]+):\s*$') {
            $section = $Matches[1]
            continue
        }
        if ($line -match '^\s{2}([A-Za-z0-9_]+):\s*(.+?)\s*$') {
            $key = $Matches[1]
            $val = $Matches[2].Trim().Trim('"').Trim("'")
            if ($section -eq "run" -and $key -eq "name") {
                $settings.RunName = $val
            } elseif ($section -eq "environment" -and $key -eq "window_width") {
                $parsed = 0
                if ([int]::TryParse($val, [ref]$parsed)) { $settings.WindowWidth = $parsed }
            } elseif ($section -eq "environment" -and $key -eq "window_height") {
                $parsed = 0
                if ([int]::TryParse($val, [ref]$parsed)) { $settings.WindowHeight = $parsed }
            } elseif ($section -eq "networking" -and $key -eq "server_ip") {
                $settings.ServerIp = $val
            } elseif ($section -eq "networking" -and $key -eq "server_port") {
                $parsed = 0
                if ([int]::TryParse($val, [ref]$parsed)) { $settings.ServerPort = $parsed }
            } elseif ($section -eq "networking" -and $key -eq "local_mode") {
                $settings.LocalMode = ($val.ToLowerInvariant() -eq "true")
            }
        }
    }

    return $settings
}

# -----------------------------------------------------------------------------
# Python / Virtual environment helpers
# -----------------------------------------------------------------------------

function Get-VenvDir {
    return (Join-Path (Get-ProjectRoot) ".venv")
}

function Get-VenvPython {
    return (Join-Paths @((Get-VenvDir), "Scripts", "python.exe"))
}

function Get-VenvScript {
    param([Parameter(Mandatory = $true)][string]$CommandName)
    $scriptsDir = Join-Paths @((Get-VenvDir), "Scripts")
    $exePath = Join-Path $scriptsDir ($CommandName + ".exe")
    if (Test-Path -LiteralPath $exePath) {
        return $exePath
    }
    return (Join-Path $scriptsDir $CommandName)
}

function Test-PythonCandidate {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$PrefixArgs = @()
    )
    try {
        $argsList = @()
        if ($PrefixArgs) { $argsList += $PrefixArgs }
        $argsList += @("-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])")
        $out = & $Executable @argsList 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) {
            return $null
        }
        $verText = ($out | Select-Object -First 1).ToString().Trim()
        $ver = [version]$verText
        if ($ver -ge [version]"3.10.0") {
            return @{
                Executable = $Executable
                PrefixArgs = $PrefixArgs
                Version    = $ver
            }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-SystemPython {
    $candidates = @(
        @{ Exe = "py";      Args = @("-3.12") },
        @{ Exe = "py";      Args = @("-3.11") },
        @{ Exe = "py";      Args = @("-3.10") },
        @{ Exe = "py";      Args = @("-3")    },
        @{ Exe = "python";  Args = @()        },
        @{ Exe = "python3"; Args = @()        }
    )

    foreach ($c in $candidates) {
        $cmd = Get-Command $c.Exe -ErrorAction SilentlyContinue
        if ($cmd) {
            # Skip Microsoft Store alias stub
            if ($cmd.Source -like "*\WindowsApps\python*.exe") {
                continue
            }
            $found = Test-PythonCandidate -Executable $cmd.Source -PrefixArgs $c.Args
            if ($found) {
                return $found
            }
        }
    }

    # Fallback: scan standard per-user and system Python install directories
    $roots = @(
        (Join-Paths @($env:LOCALAPPDATA, "Programs", "Python")),
        "C:\Python312",
        "C:\Python311",
        "C:\Python310"
    )
    foreach ($r in $roots) {
        if (-not (Test-Path -LiteralPath $r)) { continue }
        $directExe = Join-Path $r "python.exe"
        if (Test-Path -LiteralPath $directExe) {
            $found = Test-PythonCandidate -Executable $directExe
            if ($found) { return $found }
        }
        $dirs = Get-ChildItem -LiteralPath $r -Directory -Filter "Python3*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending
        foreach ($d in $dirs) {
            $exe = Join-Path $d.FullName "python.exe"
            if (Test-Path -LiteralPath $exe) {
                $found = Test-PythonCandidate -Executable $exe
                if ($found) { return $found }
            }
        }
    }

    return $null
}

function Assert-VenvReady {
    $venvPython = Get-VenvPython
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Write-Err "Virtual environment not found at: $venvPython"
        Write-Host "Run first-time setup first:" -ForegroundColor Yellow
        Write-Host "  scripts\windows\setup.cmd" -ForegroundColor White
        exit 1
    }
    return $venvPython
}

function Add-VenvToPath {
    $venvScripts = Join-Paths @((Get-VenvDir), "Scripts")
    if ((Test-Path -LiteralPath $venvScripts) -and ($env:Path -notlike "*$venvScripts*")) {
        $env:Path = "$venvScripts;$env:Path"
    }
    $env:VIRTUAL_ENV = Get-VenvDir
}

# -----------------------------------------------------------------------------
# Windows 11 paths (Documents / OneDrive / TmrlData / OpenPlanet)
# -----------------------------------------------------------------------------

function Get-TmrlDataDir {
    return (Join-Path $env:USERPROFILE "TmrlData")
}

function Get-OpenPlanetDir {
    return (Join-Path $env:USERPROFILE "OpenplanetNext")
}

function Get-RealDocumentsPath {
    $docs = [Environment]::GetFolderPath("MyDocuments")
    if ([string]::IsNullOrWhiteSpace($docs)) {
        $docs = Join-Path $env:USERPROFILE "Documents"
    }
    return $docs
}

function Get-TrackmaniaMapsDirs {
    $dirs = New-Object System.Collections.Generic.List[string]
    $realDocs = Get-RealDocumentsPath
    foreach ($leaf in @("My Maps", "Downloaded")) {
        $dirs.Add((Join-Paths @($realDocs, "Trackmania", "Maps", $leaf)))
    }

    # On Windows 11 with OneDrive backup enabled, MyDocuments may differ from
    # %USERPROFILE%\Documents. Include both if different so Trackmania finds maps.
    $profileDocs = Join-Path $env:USERPROFILE "Documents"
    if ($profileDocs.TrimEnd('\').ToLowerInvariant() -ne $realDocs.TrimEnd('\').ToLowerInvariant()) {
        foreach ($leaf in @("My Maps", "Downloaded")) {
            $dirs.Add((Join-Paths @($profileDocs, "Trackmania", "Maps", $leaf)))
        }
    }
    return $dirs.ToArray()
}

# -----------------------------------------------------------------------------
# TrackMania 2020 discovery
# -----------------------------------------------------------------------------

function Get-SteamLibraryFolders {
    $libraries = New-Object System.Collections.Generic.List[string]
    $steamPaths = New-Object System.Collections.Generic.List[string]

    $regKeys = @(
        "HKCU:\Software\Valve\Steam",
        "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam",
        "HKLM:\SOFTWARE\Valve\Steam"
    )
    foreach ($rk in $regKeys) {
        if (Test-Path $rk) {
            $props = Get-ItemProperty -Path $rk -ErrorAction SilentlyContinue
            if ($props) {
                foreach ($propName in @("SteamPath", "InstallPath")) {
                    if ($props.PSObject.Properties.Name -contains $propName) {
                        $p = $props.$propName
                        if (-not [string]::IsNullOrWhiteSpace($p)) {
                            $norm = $p -replace '/', '\'
                            if (-not $steamPaths.Contains($norm)) { $steamPaths.Add($norm) }
                        }
                    }
                }
            }
        }
    }

    foreach ($defaultPath in @("C:\Program Files (x86)\Steam", "C:\Program Files\Steam")) {
        if ((Test-Path -LiteralPath $defaultPath) -and (-not $steamPaths.Contains($defaultPath))) {
            $steamPaths.Add($defaultPath)
        }
    }

    foreach ($sp in $steamPaths) {
        if (-not $libraries.Contains($sp)) { $libraries.Add($sp) }
        $vdf = Join-Paths @($sp, "steamapps", "libraryfolders.vdf")
        if (Test-Path -LiteralPath $vdf) {
            foreach ($line in (Get-Content -LiteralPath $vdf -ErrorAction SilentlyContinue)) {
                if ($line -match '"path"\s+"([^"]+)"') {
                    $libPath = $Matches[1] -replace '\\\\', '\'
                    if ((Test-Path -LiteralPath $libPath) -and (-not $libraries.Contains($libPath))) {
                        $libraries.Add($libPath)
                    }
                }
            }
        }
    }

    return $libraries.ToArray()
}

function Find-TrackmaniaInstallation {
    param([string]$GamePath)

    # 1. Explicit parameter or environment variable
    $explicitPaths = @()
    if (-not [string]::IsNullOrWhiteSpace($GamePath)) { $explicitPaths += $GamePath }
    if (-not [string]::IsNullOrWhiteSpace($env:TRACKMANIA_EXE)) { $explicitPaths += $env:TRACKMANIA_EXE }

    foreach ($p in $explicitPaths) {
        $candidate = $p
        if ((Test-Path -LiteralPath $candidate -PathType Container)) {
            $candidate = Join-Path $candidate "Trackmania.exe"
        }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $resolved = (Resolve-Path -LiteralPath $candidate).Path
            return @{
                Found   = $true
                ExePath = $resolved
                GameDir = (Split-Path -Parent $resolved)
                Source  = "Custom"
            }
        }
    }

    # 2. Steam libraries (App ID 2225070)
    foreach ($lib in (Get-SteamLibraryFolders)) {
        $steamExe = Join-Paths @($lib, "steamapps", "common", "Trackmania", "Trackmania.exe")
        if (Test-Path -LiteralPath $steamExe -PathType Leaf) {
            return @{
                Found   = $true
                ExePath = $steamExe
                GameDir = (Split-Path -Parent $steamExe)
                Source  = "Steam"
            }
        }
    }

    # 3. Ubisoft Connect registry & common install paths (Game ID 5595)
    $ubiRegKeys = @(
        "HKLM:\SOFTWARE\WOW6432Node\Ubisoft\Launcher\Installs\5595",
        "HKLM:\SOFTWARE\Ubisoft\Launcher\Installs\5595"
    )
    foreach ($rk in $ubiRegKeys) {
        if (Test-Path $rk) {
            $props = Get-ItemProperty -Path $rk -ErrorAction SilentlyContinue
            if ($props -and ($props.PSObject.Properties.Name -contains "InstallDir")) {
                $ubiExe = Join-Path ($props.InstallDir -replace '/', '\') "Trackmania.exe"
                if (Test-Path -LiteralPath $ubiExe -PathType Leaf) {
                    return @{
                        Found   = $true
                        ExePath = $ubiExe
                        GameDir = (Split-Path -Parent $ubiExe)
                        Source  = "Ubisoft"
                    }
                }
            }
        }
    }
    $ubiDefaults = @(
        "C:\Program Files (x86)\Ubisoft\Ubisoft Game Launcher\games\Trackmania\Trackmania.exe",
        "C:\Program Files\Ubisoft\Ubisoft Game Launcher\games\Trackmania\Trackmania.exe"
    )
    foreach ($ubiExe in $ubiDefaults) {
        if (Test-Path -LiteralPath $ubiExe -PathType Leaf) {
            return @{
                Found   = $true
                ExePath = $ubiExe
                GameDir = (Split-Path -Parent $ubiExe)
                Source  = "Ubisoft"
            }
        }
    }

    # 4. Epic Games Launcher manifests & common paths
    $epicManifestDir = "C:\ProgramData\Epic\EpicGamesLauncher\Data\Manifests"
    if (Test-Path -LiteralPath $epicManifestDir) {
        $items = Get-ChildItem -LiteralPath $epicManifestDir -Filter "*.item" -ErrorAction SilentlyContinue
        foreach ($item in $items) {
            try {
                $json = Get-Content -LiteralPath $item.FullName -Raw | ConvertFrom-Json
                if ($json.DisplayName -like "*Trackmania*" -and $json.InstallLocation) {
                    $epicExe = Join-Path $json.InstallLocation "Trackmania.exe"
                    if (Test-Path -LiteralPath $epicExe -PathType Leaf) {
                        return @{
                            Found   = $true
                            ExePath = $epicExe
                            GameDir = (Split-Path -Parent $epicExe)
                            Source  = "Epic"
                        }
                    }
                }
            } catch {
                # Ignore unreadable manifests
            }
        }
    }
    $epicDefault = "C:\Program Files\Epic Games\Trackmania\Trackmania.exe"
    if (Test-Path -LiteralPath $epicDefault -PathType Leaf) {
        return @{
            Found   = $true
            ExePath = $epicDefault
            GameDir = (Split-Path -Parent $epicDefault)
            Source  = "Epic"
        }
    }

    return @{
        Found   = $false
        ExePath = $null
        GameDir = $null
        Source  = "None"
    }
}

# -----------------------------------------------------------------------------
# Prerequisite checks (VC++ Redist, OpenPlanet, TMRL plugin, ViGEmBus, GPU)
# -----------------------------------------------------------------------------

function Test-VcRedistInstalled {
    $keys = @(
        "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
    )
    foreach ($k in $keys) {
        if (Test-Path $k) {
            $props = Get-ItemProperty -Path $k -ErrorAction SilentlyContinue
            if ($props -and $props.Installed -eq 1) {
                return $true
            }
        }
    }
    return $false
}

function Test-OpenPlanetInstalled {
    param([string]$GameDir)
    $opDir = Get-OpenPlanetDir
    if (Test-Path -LiteralPath $opDir) {
        return $true
    }
    if (-not [string]::IsNullOrWhiteSpace($GameDir)) {
        $dinput = Join-Path $GameDir "dinput8.dll"
        if (Test-Path -LiteralPath $dinput) {
            return $true
        }
    }
    return $false
}

function Test-TmrlPluginInstalled {
    $pluginsDir = Join-Path (Get-OpenPlanetDir) "Plugins"
    if (-not (Test-Path -LiteralPath $pluginsDir)) {
        return $false
    }
    $matches = Get-ChildItem -LiteralPath $pluginsDir -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "*TMRL*" -or $_.Name -like "*GrabData*" }
    return ($null -ne $matches -and @($matches).Count -gt 0)
}

function Test-ViGEmBusInstalled {
    try {
        $svc = Get-Service -Name "ViGEmBus" -ErrorAction SilentlyContinue
        if ($svc) { return $true }
    } catch {}

    try {
        if (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue) {
            $dev = Get-PnpDevice -ErrorAction SilentlyContinue |
                Where-Object { $_.FriendlyName -like "*ViGEm*" -or $_.InstanceId -like "*VIGEM*" }
            if ($dev) { return $true }
        }
    } catch {}

    try {
        $driver = Get-CimInstance Win32_SystemDriver -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like "*ViGEm*" -or $_.DisplayName -like "*ViGEm*" }
        if ($driver) { return $true }
    } catch {}

    return $false
}

function Test-NvidiaGpuAvailable {
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $cmd) {
        return $false
    }
    try {
        & $cmd.Source --query-gpu=name --format=csv,noheader 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

# -----------------------------------------------------------------------------
# Win32 DPI-aware TrackMania window positioning and focusing
# -----------------------------------------------------------------------------

function Initialize-Win32WindowApi {
    if (-not ([System.Management.Automation.PSTypeName]"TmGhostWin32.NativeWindow").Type) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

namespace TmGhostWin32
{
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    public static class NativeWindow
    {
        public const int SW_RESTORE = 9;
        public const int SW_SHOW = 5;
        public const uint SWP_NOZORDER = 0x0004;
        public const uint SWP_SHOWWINDOW = 0x0040;
        public static readonly IntPtr DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = new IntPtr(-4);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool SetProcessDpiAwarenessContext(IntPtr value);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool MoveWindow(IntPtr hWnd, int X, int Y, int nWidth, int nHeight, bool bRepaint);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool GetClientRect(IntPtr hWnd, out RECT lpRect);

        [DllImport("user32.dll")]
        public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

        [DllImport("user32.dll")]
        public static extern bool IsIconic(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern bool SetForegroundWindow(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern bool BringWindowToTop(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern IntPtr GetForegroundWindow();

        [DllImport("user32.dll")]
        public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

        [DllImport("kernel32.dll")]
        public static extern uint GetCurrentThreadId();

        [DllImport("user32.dll")]
        public static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);

        public static void EnableDpiAwareness()
        {
            try
            {
                SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            }
            catch
            {
                // Best-effort on older builds
            }
        }

        public static bool ForceForeground(IntPtr hWnd)
        {
            if (hWnd == IntPtr.Zero) return false;
            if (IsIconic(hWnd))
            {
                ShowWindow(hWnd, SW_RESTORE);
            }
            else
            {
                ShowWindow(hWnd, SW_SHOW);
            }

            IntPtr fg = GetForegroundWindow();
            uint fgPid;
            uint fgThread = (fg != IntPtr.Zero) ? GetWindowThreadProcessId(fg, out fgPid) : 0;
            uint targetPid;
            uint targetThread = GetWindowThreadProcessId(hWnd, out targetPid);
            uint currentThread = GetCurrentThreadId();

            bool attachedFg = false;
            bool attachedTarget = false;
            try
            {
                if (fgThread != 0 && fgThread != currentThread)
                {
                    attachedFg = AttachThreadInput(currentThread, fgThread, true);
                }
                if (targetThread != 0 && targetThread != currentThread)
                {
                    attachedTarget = AttachThreadInput(currentThread, targetThread, true);
                }
                BringWindowToTop(hWnd);
                return SetForegroundWindow(hWnd);
            }
            finally
            {
                if (attachedTarget) AttachThreadInput(currentThread, targetThread, false);
                if (attachedFg) AttachThreadInput(currentThread, fgThread, false);
            }
        }
    }
}
"@
    }
    [TmGhostWin32.NativeWindow]::EnableDpiAwareness()
}

function Get-TrackmaniaProcess {
    $procs = Get-Process -Name "Trackmania" -ErrorAction SilentlyContinue |
        Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero }
    if ($procs) {
        return ($procs | Select-Object -First 1)
    }

    # Fallback: match by window title if process name differs (e.g. TrackmaniaNext / TMNF)
    $byTitle = Get-Process -ErrorAction SilentlyContinue |
        Where-Object {
            $_.MainWindowHandle -ne [IntPtr]::Zero -and
            $_.MainWindowTitle -match '^Trackmania'
        }
    if ($byTitle) {
        return ($byTitle | Select-Object -First 1)
    }
    return $null
}

function Get-TrackmaniaWindowRect {
    $proc = Get-TrackmaniaProcess
    if (-not $proc) {
        return $null
    }
    Initialize-Win32WindowApi
    $rect = New-Object TmGhostWin32.RECT
    $ok = [TmGhostWin32.NativeWindow]::GetWindowRect($proc.MainWindowHandle, [ref]$rect)
    if (-not $ok) {
        return $null
    }
    $clientRect = New-Object TmGhostWin32.RECT
    [TmGhostWin32.NativeWindow]::GetClientRect($proc.MainWindowHandle, [ref]$clientRect) | Out-Null

    return @{
        Process      = $proc
        Handle       = $proc.MainWindowHandle
        Title        = $proc.MainWindowTitle
        X            = $rect.Left
        Y            = $rect.Top
        Width        = ($rect.Right - $rect.Left)
        Height       = ($rect.Bottom - $rect.Top)
        ClientWidth  = ($clientRect.Right - $clientRect.Left)
        ClientHeight = ($clientRect.Bottom - $clientRect.Top)
        IsMinimized  = [TmGhostWin32.NativeWindow]::IsIconic($proc.MainWindowHandle)
    }
}

function Set-TrackmaniaWindowLayout {
    param(
        [int]$X = 0,
        [int]$Y = 0,
        [int]$Width = 958,
        [int]$Height = 488,
        [switch]$Focus
    )
    $proc = Get-TrackmaniaProcess
    if (-not $proc) {
        return $false
    }
    Initialize-Win32WindowApi
    $hWnd = $proc.MainWindowHandle

    if ([TmGhostWin32.NativeWindow]::IsIconic($hWnd)) {
        [TmGhostWin32.NativeWindow]::ShowWindow($hWnd, [TmGhostWin32.NativeWindow]::SW_RESTORE) | Out-Null
        Start-Sleep -Milliseconds 250
    }

    $moved = [TmGhostWin32.NativeWindow]::MoveWindow($hWnd, $X, $Y, $Width, $Height, $true)
    if ($Focus) {
        [TmGhostWin32.NativeWindow]::ForceForeground($hWnd) | Out-Null
    }
    return $moved
}

function Focus-TrackmaniaWindow {
    $proc = Get-TrackmaniaProcess
    if (-not $proc) {
        return $false
    }
    Initialize-Win32WindowApi
    return [TmGhostWin32.NativeWindow]::ForceForeground($proc.MainWindowHandle)
}

function Start-DelayedTrackmaniaFocus {
    param([int]$DelaySeconds = 4)
    if ($DelaySeconds -le 0) {
        return
    }
    $commonPath = (Join-Path $PSScriptRoot "common.ps1").Replace("'", "''")
    $cmd = "Start-Sleep -Seconds $DelaySeconds; . '$commonPath'; Focus-TrackmaniaWindow | Out-Null"
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-Command", $cmd) `
        -WindowStyle Hidden | Out-Null
}

function Write-InGameChecklist {
    param(
        [int]$Width = 958,
        [int]$Height = 488
    )
    Write-Host ""
    Write-Host "In-Game TrackMania 2020 Checklist (required for TM20LIDAR):" -ForegroundColor Yellow
    Write-Host "  1. Settings -> Graphics -> Display: Windowed mode (NOT Fullscreen/Borderless)"
    Write-Host "  2. Settings -> Graphics: lowest quality and a 30 FPS limit (prevents 'Time-step timed out')"
    Write-Host "  3. Window size & position: ${Width}x${Height} at top-left (0, 0) [do NOT minimize]"
    Write-Host "  4. Load map: Play -> Local -> My Maps/Downloaded -> tmrl-test (or tmrl-train)"
    Write-Host "  5. Press [3] for cockpit view"
    Write-Host "  6. Press [Alt+C] to hide the car model"
    Write-Host "  7. Press [F3] -> Developer -> (Re)load plugin -> TMRL Grab Data"
    Write-Host "     (Openplanet -> Log should show: 'waiting for incoming connection')"
    Write-Host "  8. Press [F3] again to close the OpenPlanet overlay"
    Write-Host ""
}
