@echo off
setlocal
cd /d "%~dp0.."
set "WAN_DIR=..\Wan2.2"
if defined WAN22_DIR set "WAN_DIR=%WAN22_DIR%"
if not exist "%WAN_DIR%\.venv\Scripts\python.exe" (
  echo [ERROR] Python environment not found at "%WAN_DIR%\.venv\Scripts\python.exe"
  echo Clone Wan2.2 next to this folder and set up its .venv first ^(see README.md^).
  exit /b 1
)
"%WAN_DIR%\.venv\Scripts\python.exe" -u run_lowvram.py --size 1280*704 --frame_num 121 --sample_steps 50 --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." %*
if errorlevel 1 pause
endlocal
