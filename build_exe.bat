@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

py -3 -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name llama-models-fast ^
  --distpath dist ^
  --workpath build\pyinstaller ^
  --specpath build\pyinstaller ^
  llama_autotune.py

if errorlevel 1 (
  echo 构建失败，请确认已安装 PyInstaller：py -3 -m pip install pyinstaller
  exit /b 1
)
echo 构建完成：dist\llama-models-fast.exe
