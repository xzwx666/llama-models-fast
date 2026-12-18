@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 "%~dp0llama_autotune.py"
if errorlevel 1 pause
