@echo off
rem Live demo: opens a local page where you choose a photo and press Run. Models stay loaded between photos.
rem Uses the virtual environment in %VENV% if set, otherwise %USERPROFILE%\venv if it exists.
if defined VENV (
  call "%VENV%\Scripts\activate.bat"
) else if exist "%USERPROFILE%\venv\Scripts\activate.bat" (
  call "%USERPROFILE%\venv\Scripts\activate.bat"
)
cd /d %~dp0
set HF_HUB_OFFLINE=1
python scripts\demo.py --bf16 --serve
pause
