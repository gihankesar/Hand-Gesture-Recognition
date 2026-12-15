$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Install requirements-packaging.txt in .venv first." }
& $python -m pip check
if ($LASTEXITCODE) { throw "Package conflicts found." }
& $python verify_install.py
if ($LASTEXITCODE) { throw "Verification failed." }
# Keep stdin for the short-lived local SAPI child. Add only the two public assets.
& $python -m PyInstaller --onedir --console --name GestureCommunicator `
    --collect-all mediapipe --collect-submodules pyttsx3.drivers `
    --hidden-import pyttsx3.drivers.sapi5 --hidden-import comtypes.client `
    --add-data "hand_landmarker.task:." `
    --add-data "datasets/gesture_v2_20261209_155757_864396.csv:datasets" `
    gui_hybrid.py
if ($LASTEXITCODE) { throw "Build failed." }
Write-Host "Run .\dist\GestureCommunicator\GestureCommunicator.exe with or without --developer"
