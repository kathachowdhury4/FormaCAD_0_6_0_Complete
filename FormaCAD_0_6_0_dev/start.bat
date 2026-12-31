@echo off
rem First start installs everything into this folder; later starts open the program at once.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First start: installing. This needs the internet and takes a few minutes.
  call setup.bat || exit /b 1
)
if "%~1"=="" (
  .venv\Scripts\python.exe main.py --open
) else (
  .venv\Scripts\python.exe main.py %*
)
