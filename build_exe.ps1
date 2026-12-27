# Build standalone Windows executable for FrameTag Suite v2.0
$ErrorActionPreference = "Stop"

$pyinstaller = Join-Path $PSScriptRoot ".venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $pyinstaller)) {
    throw "PyInstaller not found at $pyinstaller. Run: pip install pyinstaller"
}

Write-Host "Cleaning previous build artifacts..." -ForegroundColor Cyan
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist\FrameTag-Suite.exe") { Remove-Item -Force "dist\FrameTag-Suite.exe" }

Write-Host "Building FrameTag-Suite.exe..." -ForegroundColor Cyan
& $pyinstaller --noconfirm --clean "FrameTag-Suite.spec"

$exePath = "dist\FrameTag-Suite.exe"
if (Test-Path $exePath) {
    $sizeMB = [math]::Round((Get-Item $exePath).Length / 1MB, 2)
    Write-Host "Build succeeded: $exePath ($sizeMB MB)" -ForegroundColor Green
} else {
    throw "Build failed: $exePath was not produced."
}
