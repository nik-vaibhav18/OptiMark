# Build the OFFLINE client package.  Run on the dev machine (needs internet once, to collect wheels).
#   powershell -ExecutionPolicy Bypass -File scripts\build_bundle.ps1 [-Version 0.1.0] [-SkipPack]
#
# Result: dist\OptiMark_offline_<version>.zip containing
#   optimark-env.tar.gz   whole Python environment (conda-pack): the client needs neither conda nor internet
#   wheelhouse\           every pinned wheel; kept beside the zip (dist\wheelhouse_<version>) unless -IncludeWheelhouse
#   app\                  config.yaml, models\ (+ manifest with sha256), docs, .streamlit
#   install.bat / run_cli.bat / run_ui.bat    (generated below)
# ChokePoint data, test videos, the database and torch are NOT included.
param([string]$Version = "0.1.0", [switch]$SkipPack, [switch]$ZipOnly, [switch]$IncludeWheelhouse)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$dist = Join-Path $root "dist"
$stage = Join-Path $dist "OptiMark_offline_$Version"
$wheels = Join-Path $stage "wheelhouse"
$py = "conda run -n optimark python"

if (-not $ZipOnly) {
# 0. the models the client needs must be present and checksummed
conda run -n optimark python -m optimark.cli models verify
if ($LASTEXITCODE -ne 0) { throw "models are missing or corrupted: run scripts/assets.py first" }

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force $wheels, "$stage\app\models", "$stage\app\docs" | Out-Null

# 1. wheels: pinned dependencies + our own package
conda run -n optimark python -m pip download -r requirements.lock -d $wheels
conda run -n optimark python -m pip wheel . --no-deps -w $wheels

# 2. application files (no data, no dev weights)
Copy-Item config.yaml, LICENSE, THIRD_PARTY_LICENSES.md "$stage\app\"
Copy-Item .streamlit "$stage\app\.streamlit" -Recurse
Copy-Item README.md "$stage\app\"
if (Test-Path docs\GUIDE.md) { Copy-Item docs\GUIDE.md "$stage\app\docs\" }   # docs\ is not in git; copied when present
$manifest = Get-Content models\manifest.json | ConvertFrom-Json
foreach ($m in $manifest.models.PSObject.Properties) { Copy-Item "models\$($m.Value.file)" "$stage\app\models\" }
Copy-Item models\manifest.json "$stage\app\models\"

# 3. launchers
@'
@echo off
rem Unpacks the Python environment and checks the models. Run once. No internet needed.
cd /d "%~dp0"
if not exist env mkdir env
tar -xzf optimark-env.tar.gz -C env || (echo unpack failed & exit /b 1)
call env\Scripts\conda-unpack.exe
set OPTIMARK_OFFLINE=1
set OPTIMARK_CONFIG=%~dp0app\config.yaml
cd app
..\env\python.exe -m optimark.cli db init
..\env\python.exe -m optimark.cli models verify
echo.
echo Installed. Next: run_ui.bat  (web page)  or  run_cli.bat --help
'@ | Set-Content "$stage\install.bat" -Encoding ascii
@'
@echo off
set OPTIMARK_OFFLINE=1
set OPTIMARK_CONFIG=%~dp0app\config.yaml
cd /d "%~dp0app"
..\env\python.exe -m optimark.cli %*
'@ | Set-Content "$stage\run_cli.bat" -Encoding ascii
@'
@echo off
set OPTIMARK_OFFLINE=1
set OPTIMARK_CONFIG=%~dp0app\config.yaml
cd /d "%~dp0app"
start "" http://127.0.0.1:8501
..\env\python.exe -m optimark.cli ui
'@ | Set-Content "$stage\run_ui.bat" -Encoding ascii

# 4. prove the wheelhouse is complete: install it OFFLINE into a brand-new env, then pack that env
if (-not $SkipPack) {
    conda env remove -n optimark_bundle -y 2>$null
    conda create -n optimark_bundle python=3.11 -y
    conda run -n optimark_bundle python -m pip install --no-index --find-links $wheels -r requirements.lock
    $whl = (Get-ChildItem $wheels -Filter "optimark-*.whl").FullName
    conda run -n optimark_bundle python -m pip install --no-index --find-links $wheels --no-deps $whl
    conda run -n optimark_bundle python -m pip install conda-pack
    conda run -n optimark_bundle conda-pack -n optimark_bundle -o "$stage\optimark-env.tar.gz" --force
}

}

# 5. zip (System.IO.Compression supports zip64; Compress-Archive fails above 2 GB)
$zip = Join-Path $dist "OptiMark_offline_$Version.zip"
if (Test-Path $zip) { Remove-Item $zip }
if (-not $IncludeWheelhouse -and (Test-Path $wheels)) {
    $keep = Join-Path $dist "wheelhouse_$Version"
    if (Test-Path $keep) { Remove-Item $keep -Recurse -Force }
    Move-Item $wheels $keep   # the packed environment is the primary install path; the wheels are a fallback
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
Write-Host ("`nBundle: {0}  ({1:N0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB))
