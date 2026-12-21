@echo off
rem Opens the Mongolian OCR web UI (starts the local server if it is not running yet).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" ( echo Please run Setup.bat first. & pause & exit /b )
curl.exe -s -o nul http://127.0.0.1:8000 && goto open
start "Mongolian OCR server - close this window to stop" /min ".venv\Scripts\python.exe" app\ocr_ui.py
set /a n=0
:wait
timeout /t 1 /nobreak >nul
curl.exe -s -o nul http://127.0.0.1:8000 && goto open
set /a n+=1
if %n% lss 60 goto wait
echo The server did not start. Open the minimized "Mongolian OCR server" window to see the error.
pause
exit /b
:open
start "" http://127.0.0.1:8000
