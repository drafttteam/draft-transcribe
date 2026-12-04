@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo SETUP FAILED: Python is not installed. Install it with:  winget install Python.Python.3.12
  if not "%1"=="nopause" pause
  exit /b 1
)
%PY% setup.py %2 %3
set RC=%ERRORLEVEL%
if not "%1"=="nopause" pause
exit /b %RC%
