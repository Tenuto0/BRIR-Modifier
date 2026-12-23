@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"

set "PY=.venv\Scripts\python.exe"
%PY% -c "import sys; sys.exit(0)" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto found

set "PY=skill\brir-modifier\.venv\Scripts\python.exe"
%PY% -c "import sys; sys.exit(0)" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto found

set "PY=py -3"
%PY% -c "import sys; sys.exit(0)" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto found

set "PY=python"
%PY% -c "import sys; sys.exit(0)" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto found

echo Python was not found.
echo Install Python 3.10 or newer from https://www.python.org/downloads/
echo and run this file again.
pause
exit /b 1

:found
%PY% -c "import numpy, scipy, soundfile" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto run

if exist ".venv\Scripts\python.exe" goto install
echo Creating virtual environment in .venv ...
%PY% -m venv .venv
if not "%ERRORLEVEL%"=="0" goto install_failed

:install
set "PY=.venv\Scripts\python.exe"
echo Installing required packages ...
%PY% -m pip install -r requirements.txt
if not "%ERRORLEVEL%"=="0" goto install_failed

:run
%PY% -B brir_modifier_gui.py %*
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
pause
exit /b %RC%

:install_failed
echo.
echo Setup failed. Check the messages above and your network connection.
echo If it keeps failing, delete the .venv folder and run this file again.
pause
exit /b 1
