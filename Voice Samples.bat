@echo off
title Companion voice samples
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python voice_samples.py
echo.
pause
