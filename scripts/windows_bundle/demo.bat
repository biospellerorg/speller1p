@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
"%~dp0python\python.exe" -X utf8 "%~dp0speller1p\scripts\replay_demo.py" %*
set "STATUS=%ERRORLEVEL%"
pause
exit /b %STATUS%
