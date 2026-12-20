@echo off
title Making Companion clips
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python make_clips.py
