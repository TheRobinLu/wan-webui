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
rem Fast 480p smoke test (17 frames, 4 steps, shift 3.0). Takes a few minutes on a 12 GB card.
"%WAN_DIR%\.venv\Scripts\python.exe" -u run_lowvram.py --size 832*480 --frame_num 17 --sample_steps 4 --sample_shift 3.0 --prompt "a red fox running through fresh snow at sunrise, cinematic" --save_file outputs\quick_test.mp4 %*
if errorlevel 1 pause
endlocal
