@echo off
cd /d "%~dp0"
python -m splatscan serve "runs/standing-book/bundle" --port 0 --open
if errorlevel 1 pause
