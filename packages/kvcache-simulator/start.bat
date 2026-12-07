@echo off
chcp 65001 >nul
cd /d "%~dp0"
netstat -ano | findstr ":8765" | findstr /C:"LISTENING" >nul
if %errorlevel%==0 (
    echo.
    echo   端口 8765 上已经在跑一个实例了（Windows 允许多个并存，会导致你看到的页面时新时旧）。
    echo   直接用浏览器打开 http://127.0.0.1:8765 即可；
    echo   如果一定要重启：先关掉所有 python 黑窗口，或运行  taskkill /F /IM python.exe  后再双击本文件。
    echo.
    pause
    exit /b 1
)
echo.
echo   K3 + 3FS 缓存模拟器 —— 正在启动……
echo   启动后浏览器会自动打开。关掉这个黑窗口就是停止。
echo.
python webapp.py
if errorlevel 1 (
  echo.
  echo   启动失败。常见原因：
  echo     1. 没装 Python（需要 3.10 或更新）：https://www.python.org/downloads/
  echo     2. 端口被占用：试试  python webapp.py --port 8800
  echo.
  pause
)
