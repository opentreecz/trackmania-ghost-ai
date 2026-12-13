@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_trackmania.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
echo %CMDCMDLINE% | find /i "%~nx0" >nul 2>&1
if not errorlevel 1 (
    echo.
    pause
)
exit /b %EXIT_CODE%
