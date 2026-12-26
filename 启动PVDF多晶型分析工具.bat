@echo off
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" phase_gui.py %*
