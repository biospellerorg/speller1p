@echo off
setlocal
if not exist "%~dp0python\python.exe" (
    echo Extract the whole ZIP before running start.bat.
    pause
    exit /b 1
)
"%~dp0python\python.exe" -X utf8 "%~dp0launch.py"
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%
