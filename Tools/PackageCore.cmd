@echo off
setlocal
python "%~dp0package_core.py"
set "result=%errorlevel%"
if not "%result%"=="0" echo Packaging failed. Check that Python 3.9 or newer is installed.
pause
exit /b %result%
