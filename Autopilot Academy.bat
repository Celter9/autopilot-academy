@echo off
rem Start Autopilot Academy. Double-click this file.
rem Uses the virtual environment in %USERPROFILE%\autopilot\venv (see README, Setup).
title Autopilot Academy
set "PY=%USERPROFILE%\autopilot\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Python environment not found at %PY%
    echo See README.md, Setup.
    pause
    exit /b 1
)
cd /d "%~dp0"
"%PY%" run.py %*
if errorlevel 1 pause
