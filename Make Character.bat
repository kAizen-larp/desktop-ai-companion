@echo off
title Making Companion
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
fc /b requirements.txt ".venv\installed.txt" >nul 2>nul || (
  echo Installing new packages...
  pip install -r requirements.txt && copy /y requirements.txt ".venv\installed.txt" >nul
)
python make_character.py
echo.
pause
