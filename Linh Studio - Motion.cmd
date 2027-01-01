@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" launch.py --motion
) else (
    python launch.py --motion
)
if errorlevel 1 pause
