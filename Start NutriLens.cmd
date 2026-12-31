@echo off
cd /d "%~dp0"
python launch_studio.py --wsl %*
if errorlevel 1 pause
