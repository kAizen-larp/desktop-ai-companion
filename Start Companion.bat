@echo off
title Companion
cd /d "%~dp0"

set PY=
where py >nul 2>nul && set PY=py
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY goto nopython
%PY% --version >nul 2>nul || goto nopython

if not exist ".venv\Scripts\python.exe" (
  echo Setting up Companion for the first time, this takes a few minutes...
  %PY% -m venv .venv
)
call ".venv\Scripts\activate.bat"

fc /b requirements.txt ".venv\installed.txt" >nul 2>nul || (
  python -m pip install --upgrade pip
  pip install -r requirements.txt || goto failed
  copy /y requirements.txt ".venv\installed.txt" >nul
)

findstr /c:"GEMINI_API_KEY" ".env" >nul 2>nul || (
  copy /y ".env.example" ".env" >nul
  echo.
  echo  FREE: paste a Gemini key from https://aistudio.google.com/apikey after GEMINI_API_KEY=
  echo  or leave it empty to use Ollama offline. Then SAVE and close Notepad.
  echo.
  start /wait notepad ".env"
)

findstr /r /c:"^GEMINI_API_KEY=..*" ".env" >nul 2>nul || findstr /r /c:"^ANTHROPIC_API_KEY=..*" ".env" >nul 2>nul || (
  where ollama >nul 2>nul && (
    echo No API key set - using Ollama. Downloading the companion's offline brain the first time, about 3 GB...
    ollama pull gemma3:4b
  )
)

python companion.py
echo.
pause
exit /b

:nopython
echo Python is not installed. Install Python 3.12 from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" during install), then double-click this file again.
pause
exit /b

:failed
echo Installing the packages failed - check your internet connection and try again, or open an issue on GitHub.
pause
