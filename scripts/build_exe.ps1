# Build standalone single-file Windows executable: dist\dotstealer.exe
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $Py = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path $Py)) {
        throw "Virtual environment not found at $Py. Run: py -3.14 -m venv .venv"
    }

    Write-Host "[1/3] Generating crisp square app icons..."
    & $Py scripts\generate_icon.py

    Write-Host "[2/3] Running test suite..."
    & $Py -m pytest -q

    Write-Host "[3/3] Packaging standalone dist\dotstealer.exe..."
    & $Py -m PyInstaller --noconfirm --clean dotstealer.spec

    $Exe = Join-Path $Root "dist\dotstealer.exe"
    if (Test-Path $Exe) {
        $SizeMB = [Math]::Round((Get-Item $Exe).Length / 1MB, 2)
        Write-Host "BUILD COMPLETE: $Exe ($SizeMB MB)"
    } else {
        throw "Expected output executable not found: $Exe"
    }
} finally {
    Pop-Location
}
