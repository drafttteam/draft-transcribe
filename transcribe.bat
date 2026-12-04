@echo off
rem Usage: transcribe.bat "recording.m4a" --out "folder" [--glossary file] [--speakers N] [--name NAME]
chcp 65001 >nul
if not exist "%~dp0venv\Scripts\python.exe" (
  echo FAILED: this computer is not set up yet. Run setup.bat first.
  exit /b 2
)
"%~dp0venv\Scripts\python.exe" -u "%~dp0transcribe.py" %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" echo FAILED with exit code %RC%. The log file in the output folder says why.
exit /b %RC%
