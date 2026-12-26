@echo off
setlocal
cd /d "%~dp0"
set "WAN_DIR=..\Wan2.2"
if defined WAN22_DIR set "WAN_DIR=%WAN22_DIR%"
if not exist "%WAN_DIR%\.venv\Scripts\python.exe" (
  echo [ERROR] Python environment not found at "%WAN_DIR%\.venv\Scripts\python.exe"
  echo Clone Wan2.2 next to this folder and set up its .venv first ^(see README.md^).
  exit /b 1
)
start "" http://127.0.0.1:7860/
"%WAN_DIR%\.venv\Scripts\python.exe" -u "server.py"
if errorlevel 1 pause
