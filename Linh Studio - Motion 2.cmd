@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" launch.py --motion2
) else (
    python launch.py --motion2
)
if errorlevel 1 pause
