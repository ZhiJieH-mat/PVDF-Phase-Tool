@echo off
cd /d "%~dp0"
python -m PyInstaller --noconfirm --clean --onefile --windowed --noupx --name PVDF_Phase_Tool --add-data "ftir_peak_db.json:." phase_gui.py
exit /b %errorlevel%
