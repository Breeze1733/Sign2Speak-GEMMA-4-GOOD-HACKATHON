param(
    [Parameter(Mandatory=$true)][string]$LanIp,
    [int]$Port = 8080
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $python = '.venv-edge/Scripts/python.exe'
    if (-not (Test-Path $python)) {
        uv venv .venv-edge --python 3.11
        if ($LASTEXITCODE) { throw 'uv venv failed' }
    }
    uv pip install --python $python -r server/p1/requirements.txt
    if ($LASTEXITCODE) { throw 'uv pip install failed' }
    uv run --no-project --python $python python server/edge.py --host $LanIp --port $Port
    if ($LASTEXITCODE) { throw 'Edge server stopped with an error' }
} finally {
    Pop-Location
}
