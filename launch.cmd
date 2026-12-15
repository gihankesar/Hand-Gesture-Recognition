@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install Python 3.12 and follow the setup in RELEASE_CANDIDATE_REPORT.md first.
  pause
  exit /b 1
)
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
".venv\Scripts\python.exe" "gui_hybrid.py" %*
if errorlevel 1 (
  echo Launch failed. Run .venv\Scripts\python.exe verify_install.py to check setup.
  pause
  exit /b 1
)
endlocal
