@echo off
REM Live dashboard (dataset replay + lab packets) on http://127.0.0.1:8001/live. Add --chain for a local chain.
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe scripts\start_live.py %*
) else (
  python scripts\start_live.py %*
)
