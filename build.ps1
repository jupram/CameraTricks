param([switch]$Offline)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Build-tool discovery may invoke VsDevCmd.bat. Its documented process-local
# guard skips Send-VsDevShellTelemetry; no global IDE/privacy setting is changed.
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:POWERSHELL_TELEMETRY_OPTOUT = '1'
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.uv-cache'
$env:TEMP = Join-Path $env:UV_CACHE_DIR 'tmp'
$env:TMP = $env:TEMP
New-Item -Path $env:TEMP -ItemType Directory -Force | Out-Null
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    if ($Offline) { throw 'Offline build requires the existing .venv environment.' }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --python 3.12
    } else {
        python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
}
if ($Offline) {
    $env:UV_OFFLINE = '1'
    $env:PIP_NO_INDEX = '1'
    & .venv\Scripts\python.exe -c 'import cv2, numpy, PIL, PyInstaller'
} elseif (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --link-mode=copy --python .venv\Scripts\python.exe -e '.[build]'
} else {
    & .venv\Scripts\python.exe -m pip install -e '.[build]'
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$assetsSource = Join-Path $PSScriptRoot 'focusdepth\assets'
& .venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed --name CameraTricks --add-data "$assetsSource;focusdepth/assets" --distpath build/release --workpath build --specpath build camera_tricks.py
if ($LASTEXITCODE -ne 0) { throw 'Executable packaging failed.' }
$packageSource = Join-Path $PSScriptRoot 'build\release\CameraTricks.exe'
New-Item -Path (Join-Path $PSScriptRoot 'dist') -ItemType Directory -Force | Out-Null
$packageDestination = Join-Path $PSScriptRoot 'dist\CameraTricks.exe'
try {
    Copy-Item -LiteralPath $packageSource -Destination $packageDestination -Force -ErrorAction Stop
} catch {
    # Preserve a running app and its unsaved in-memory session.
    $packageDestination = Join-Path $PSScriptRoot 'dist\CameraTricks-3D.exe'
    Copy-Item -LiteralPath $packageSource -Destination $packageDestination -Force -ErrorAction Stop
}
Write-Output "Built: $packageDestination"
