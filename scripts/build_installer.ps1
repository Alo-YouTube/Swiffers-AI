param(
    [string]$IsccPath = "",
    [switch]$StageOnly
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$buildDir = Join-Path $root "build"
$cacheDir = Join-Path $buildDir "cache"
$stageDir = Join-Path $buildDir "installer-stage"
$distDir = Join-Path $root "dist"
$pythonZip = Join-Path $cacheDir "python-3.14.7-embed-amd64.zip"
$webviewSetup = Join-Path $cacheDir "MicrosoftEdgeWebView2Setup.exe"

New-Item -ItemType Directory -Force -Path $cacheDir, $distDir | Out-Null

if (-not (Test-Path $pythonZip)) {
    Write-Host "Lade Python 3.14.7 Embeddable Package..."
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.14.7/python-3.14.7-embed-amd64.zip" -OutFile $pythonZip -UseBasicParsing
}
if (-not (Test-Path $webviewSetup)) {
    Write-Host "Lade WebView2 Runtime Bootstrapper..."
    Invoke-WebRequest -Uri "https://go.microsoft.com/fwlink/p/?LinkId=2124703" -OutFile $webviewSetup -UseBasicParsing
}

foreach ($required in @("SWIFFERS.exe", "WebView2Loader.dll", "run_app.py", "models\Qwen3VL-4B-Instruct-Q4_K_M.gguf", "models\mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", "tools\llama.cpp\llama-server.exe")) {
    if (-not (Test-Path (Join-Path $root $required))) {
        throw "Fehlende Datei fuer den Installer: $required"
    }
}

Write-Host "Erzeuge Staging-Verzeichnis: $stageDir"
if (Test-Path $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stageDir, (Join-Path $stageDir "config"), (Join-Path $stageDir "models"), (Join-Path $stageDir "tools"), (Join-Path $stageDir "workspace") | Out-Null

foreach ($file in @("SWIFFERS.exe", "WebView2Loader.dll", "run_app.py", "README.md")) {
    Copy-Item -LiteralPath (Join-Path $root $file) -Destination $stageDir
}
Copy-Item -LiteralPath (Join-Path $root "backend") -Destination $stageDir -Recurse
Copy-Item -LiteralPath (Join-Path $root "desktop\web") -Destination (Join-Path $stageDir "desktop") -Recurse
Copy-Item -LiteralPath (Join-Path $root "config\engine.json") -Destination (Join-Path $stageDir "config")
Copy-Item -LiteralPath (Join-Path $root "models\Qwen3VL-4B-Instruct-Q4_K_M.gguf") -Destination (Join-Path $stageDir "models")
Copy-Item -LiteralPath (Join-Path $root "models\mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf") -Destination (Join-Path $stageDir "models")
Copy-Item -LiteralPath (Join-Path $root "tools\llama.cpp") -Destination (Join-Path $stageDir "tools") -Recurse
Copy-Item -LiteralPath (Join-Path $root "workspace\README.md") -Destination (Join-Path $stageDir "workspace")

Get-ChildItem -LiteralPath $stageDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -LiteralPath $stageDir -Recurse -File | Where-Object { $_.Extension -in ".pyc", ".pyo" } | Remove-Item -Force

Write-Host "Entpacke portable Python-Runtime..."
$runtimeDir = Join-Path $stageDir "runtime"
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
Expand-Archive -LiteralPath $pythonZip -DestinationPath $runtimeDir -Force
$pthFile = Get-ChildItem -LiteralPath $runtimeDir -Filter "*._pth" | Select-Object -First 1
if (-not $pthFile) { throw "python*._pth nicht gefunden" }
@(
    "python314.zip"
    "."
    "Lib\site-packages"
    ".."
    "import site"
) | Set-Content -LiteralPath $pthFile.FullName -Encoding ASCII

$siteDir = Join-Path $runtimeDir "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $siteDir | Out-Null

Write-Host "Installiere schlanke Backend-Abhaengigkeiten..."
$pipArgs = @("-m", "pip", "install", "--target", $siteDir, "--upgrade", "--no-cache-dir", "--disable-pip-version-check", "-r", (Join-Path $root "backend\requirements.txt"))
& py -3.14 @pipArgs
if ($LASTEXITCODE -ne 0) { throw "pip install fuer Installer-Runtime fehlgeschlagen" }

Get-ChildItem -LiteralPath $siteDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -LiteralPath $siteDir -Recurse -File | Where-Object { $_.Extension -in ".pyc", ".pyo" } | Remove-Item -Force
if (Test-Path (Join-Path $siteDir "bin")) {
    Remove-Item -LiteralPath (Join-Path $siteDir "bin") -Recurse -Force
}

Write-Host "Teste gebuendelte Runtime..."
$env:PYTHONNOUSERSITE = "1"
& (Join-Path $runtimeDir "python.exe") -c "import fastapi, uvicorn, pydantic, httpx, backend.app.main; print('runtime-ok')"
if ($LASTEXITCODE -ne 0) { throw "Gebuendelte Python-Runtime konnte das Backend nicht importieren" }
Remove-Item Env:PYTHONNOUSERSITE

$runtimeSize = (Get-ChildItem -LiteralPath $runtimeDir -Recurse -File | Measure-Object Length -Sum).Sum
$stageSize = (Get-ChildItem -LiteralPath $stageDir -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Runtime: {0:N1} MB, Staging gesamt: {1:N1} MB" -f ($runtimeSize / 1MB), ($stageSize / 1MB))

if ($StageOnly) {
    Write-Host "Staging abgeschlossen."
    exit 0
}

if (-not $IsccPath) {
    $candidates = @(
        (Join-Path $env:TEMP "swiffers-installer-tools\InnoSetup\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe")
    )
    $IsccPath = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $IsccPath) {
        $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
        if ($cmd) { $IsccPath = $cmd.Source }
    }
}
if (-not $IsccPath -or -not (Test-Path $IsccPath)) {
    throw "ISCC.exe nicht gefunden. Bitte Inno Setup 6 installieren oder -IsccPath angeben."
}

Write-Host "Kompiliere Installer mit $IsccPath ..."
& $IsccPath "/Qp" (Join-Path $root "installer\Swiffers.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup Kompilierung fehlgeschlagen" }
Get-ChildItem -LiteralPath $distDir -Filter "Swiffers-Setup-*.exe" | Select-Object FullName, Length, LastWriteTime
