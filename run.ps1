param([switch]$Demo)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.uv-cache'
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --python 3.12
        if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
    } else {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.10+ or uv, then run again.' }
    }
}
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python .venv\Scripts\python.exe -e .
} else {
    & .venv\Scripts\python.exe -m pip install -e .
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if ($Demo) { & .venv\Scripts\python.exe -m focusdepth --demo }
else { & .venv\Scripts\python.exe -m focusdepth }
