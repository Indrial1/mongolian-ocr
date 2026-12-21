@echo off
taskkill /FI "WINDOWTITLE eq Mongolian OCR server*" /T /F >nul 2>nul
echo Mongolian OCR stopped.
timeout /t 2 >nul
