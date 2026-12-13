@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Shiyin Studio
if not exist ".venv\Scripts\python.exe" (
  echo Please run the installer first. See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u "studio.py" --open
if errorlevel 1 pause
