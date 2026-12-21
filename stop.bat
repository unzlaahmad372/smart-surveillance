@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
if "%1"=="--force" (
    python main.py stop --force
) else (
    python main.py stop
)
