@echo off
rem One-time setup: creates a private Python environment in this folder (.venv)
rem and installs the libraries (about 300 MB, needs internet, 2-5 minutes).
cd /d "%~dp0"
set PY=
for %%v in (3.12 3.13 3.11 3.10) do ( if not defined PY ( py -%%v -c "1" >nul 2>nul && set "PY=py -%%v" ) )
if not defined PY ( python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul && set "PY=python" )
if not defined PY goto nopython
echo Using %PY%
%PY% -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
echo.
echo Setup finished. Now double-click "Start Mongolian OCR.bat".
pause
exit /b
:nopython
echo Python 3.10 - 3.13 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/  (tick "Add python.exe to PATH"),
echo then run Setup.bat again.
start "" https://www.python.org/downloads/
pause
exit /b
:fail
echo Setup failed - see the messages above.
pause
