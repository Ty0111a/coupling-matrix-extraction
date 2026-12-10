$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $Root

$Py = Get-Command py -ErrorAction SilentlyContinue
if ($Py) {
    & py -3 -m venv .venv
} else {
    & python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw 'Could not create the .venv virtual environment.' }

$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip.' }
& $VenvPython -m pip install -r requirements-train.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install requirements-train.txt.' }

Write-Host "Environment ready: $VenvPython"
& $VenvPython --version
& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Installed dependencies have conflicts.' }
