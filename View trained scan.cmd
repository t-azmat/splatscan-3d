@echo off
cd /d "%~dp0"
python -m splatscan serve "runs/videos/book/front-2/bundle" --port 0 --open
if errorlevel 1 pause
