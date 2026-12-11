@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-GpuLoad.ps1" -Duty 0.8
echo.
pause
