@echo off
rem Opens the asset viewer in your browser. Needs Python 3. Only this computer can reach it.
cd /d "%~dp0"
python viewer\serve.py %*
if errorlevel 1 pause
