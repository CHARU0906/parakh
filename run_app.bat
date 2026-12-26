@echo off
rem Opens Parakh in your browser. Everything stays on this computer.
cd /d "%~dp0"
if not exist .venv python -m venv .venv || goto fail
.venv\Scripts\python -c "import cv2, scipy, onnxruntime, imageio_ffmpeg" 2>nul || .venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt || goto fail
.venv\Scripts\python -m parakh.app || goto fail
exit /b 0
:fail
echo Something failed. Read the message above.
pause
exit /b 1
