@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" launch.py --pick %*
) else (
    python launch.py --pick %*
)
if errorlevel 1 pause
