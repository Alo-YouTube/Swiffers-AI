@echo off
setlocal
cd /d "%~dp0"
title SWIFFERS

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [SWIFFERS] Python-Umgebung nicht gefunden: %PY%
    echo Bitte zuerst die Installation laut docs\INSTALLATION.md ausfuehren.
    pause
    exit /b 1
)

if not exist "backend\app\main.py" (
    echo [SWIFFERS] Projektdateien fehlen. Dieses Skript muss im SWIFFERS-Ordner liegen.
    pause
    exit /b 1
)

if exist "SWIFFERS.exe" (
    echo [SWIFFERS] Starte SWIFFERS.exe ...
    start "" "SWIFFERS.exe" %*
    exit /b 0
)

echo [SWIFFERS] Starte App (Standardadresse: http://127.0.0.1:8765) ...
echo [SWIFFERS] Browserfenster oeffnet sich gleich. Beenden: Fenster schliessen oder Strg+C.
echo.
"%PY%" run_app.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [SWIFFERS] App wurde mit Fehlercode %RC% beendet.
    pause
)
endlocal
