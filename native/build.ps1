$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$sdkVersion = "1.0.4402.50"
$sdkDir = Join-Path $root "third_party\webview2"
$header = Join-Path $sdkDir "build\native\include\WebView2.h"
if (-not (Test-Path -LiteralPath $header)) {
    Write-Host "Lade WebView2 SDK $sdkVersion ..."
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $sdkDir) | Out-Null
    $zip = Join-Path $env:TEMP "webview2-sdk.zip"
    $url = "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$sdkVersion/microsoft.web.webview2.$sdkVersion.nupkg"
    Invoke-WebRequest -Uri $url -OutFile $zip
    if (Test-Path -LiteralPath $sdkDir) { Remove-Item -Recurse -Force -LiteralPath $sdkDir }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $sdkDir)
    Remove-Item -LiteralPath $zip -Force
}

Copy-Item -LiteralPath (Join-Path $sdkDir "build\native\x64\WebView2Loader.dll") -Destination (Join-Path $root "WebView2Loader.dll") -Force

$gxx = (Get-Command g++ -ErrorAction SilentlyContinue).Source
if (-not $gxx) { throw "g++ nicht gefunden (MinGW/MSYS2 im PATH erforderlich)." }
$windres = (Get-Command windres -ErrorAction SilentlyContinue).Source
if (-not $windres) { throw "windres nicht gefunden (MinGW/MSYS2 im PATH erforderlich)." }

$res = Join-Path $root "native\app.res"
& $windres -I (Join-Path $root "native") (Join-Path $root "native\app.rc") -O coff -o $res
if ($LASTEXITCODE -ne 0) { throw "Ressourcen-Build fehlgeschlagen (Exit $LASTEXITCODE)." }

& $gxx -std=c++17 -O2 -municode -mwindows `
    (Join-Path $root "native\main.cpp") `
    $res `
    -o (Join-Path $root "SWIFFERS.exe") `
    -I (Join-Path $sdkDir "build\native\include") `
    -lole32 -loleaut32 -luuid -luser32 -lgdi32 -ladvapi32 -lwinhttp -lshell32 -lws2_32 `
    -static -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) { throw "Build fehlgeschlagen (Exit $LASTEXITCODE)." }
Get-Item (Join-Path $root "SWIFFERS.exe"), (Join-Path $root "WebView2Loader.dll") | Select-Object Name, Length, LastWriteTime
