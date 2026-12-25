@echo off
setlocal EnableExtensions EnableDelayedExpansion
title SWIFFERS Installer Download
cd /d "%~dp0"
set "VER=0.4.0"
set "BASE=https://github.com/Alo-YouTube/Swiffers-AI/releases/download/v%VER%"
set "EXE=Swiffers-Setup-%VER%.exe"
set "FULLSIZE=2940340448"
set "FULLHASH=2973da9112fec85a050699331932e399e705d9ce7f5b21bf4ca5bf44bd9ea1f6"

if exist "%EXE%" goto :verify
where curl.exe >nul 2>nul
if errorlevel 1 goto :fail
call :part 1 800000000
if errorlevel 1 goto :fail
call :part 2 800000000
if errorlevel 1 goto :fail
call :part 3 800000000
if errorlevel 1 goto :fail
call :part 4 540340448
if errorlevel 1 goto :fail
echo Fuege Teile zusammen...
copy /b "%EXE%.part1"+"%EXE%.part2"+"%EXE%.part3"+"%EXE%.part4" "%EXE%" >nul
if errorlevel 1 goto :fail

:verify
for %%A in ("%EXE%") do set "SIZE=%%~zA"
if not "!SIZE!"=="%FULLSIZE%" goto :badsize
echo Pruefe SHA256...
certutil -hashfile "%EXE%" SHA256 | findstr /i "%FULLHASH%" >nul
if errorlevel 1 goto :badsize
del /f /q "%EXE%.part*" >nul 2>nul
echo Starte Installer...
start "" "%EXE%"
exit /b 0

:part
set "P=%EXE%.part%~1"
if exist "%P%" (
  for %%A in ("%P%") do set "PS=%%~zA"
  if "!PS!"=="%~2" exit /b 0
  del /f /q "%P%" >nul 2>nul
)
echo Lade %P% ...
curl.exe -fL --retry 5 --retry-delay 3 -o "%P%" "%BASE%/%P%"
if errorlevel 1 exit /b 1
for %%A in ("%P%") do set "PS=%%~zA"
if not "!PS!"=="%~2" exit /b 1
exit /b 0

:badsize
echo Datei ist unvollstaendig oder beschaedigt.
goto :fail

:fail
echo.
echo Download oder Installation fehlgeschlagen.
echo Bitte Internetverbindung pruefen und das Skript erneut starten.
pause
exit /b 1
