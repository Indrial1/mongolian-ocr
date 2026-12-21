@echo off
rem One-time setup: creates a private Python environment in this folder (.venv)
rem and installs the libraries (about 300 MB, needs internet, 2-5 minutes).
rem Needs Python 3.10 - 3.14 (onnxruntime has no Python 3.15 version yet).
cd /d "%~dp0"
:find
set PY=
for %%v in (3.13 3.14 3.12 3.11 3.10) do ( if not defined PY ( py -%%v -c "1" >nul 2>nul && set "PY=py -%%v" ) )
if not defined PY ( python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,14) else 1)" >nul 2>nul && set "PY=python" )
if not defined PY goto nopython
echo Using %PY%
if exist .venv rmdir /s /q .venv
%PY% -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
echo.
echo Setup finished. Now double-click "Start Mongolian OCR.bat".
pause
exit /b
:nopython
echo.
echo No suitable Python found. Installed versions:
py -0 2>nul
echo.
echo This program needs Python 3.10 - 3.14 (3.15 is too new for onnxruntime).
if defined TRIED goto manual
choice /M "Install Python 3.13 now with winget (Windows package manager)"
if errorlevel 2 goto manual
set TRIED=1
winget install -e --id Python.Python.3.13 --accept-package-agreements --accept-source-agreements
goto find
:manual
echo Please install Python 3.13 from https://www.python.org/downloads/release/python-3139/
echo (or any 3.10 - 3.14), tick "Add python.exe to PATH", then run Setup.bat again.
start "" https://www.python.org/downloads/windows/
pause
exit /b
:fail
echo Setup failed - see the messages above.
pause
