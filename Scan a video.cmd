@echo off
cd /d "%~dp0"
python scan_video.py %*
if errorlevel 1 pause
