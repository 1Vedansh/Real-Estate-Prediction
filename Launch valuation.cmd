@echo off
cd /d "%~dp0"
python -B code/valuation_application/valuation_app.py
if errorlevel 1 pause
