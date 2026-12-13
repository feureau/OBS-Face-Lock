[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

function Find-CMake {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $vsCmake = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path $vsCmake) { return $vsCmake }
    $vsComCmake = "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path $vsComCmake) { return $vsComCmake }
    return $null
}

Write-Host "=== OBS Face Lock Environment Check ==="
$cmake = Find-CMake
if (-not $cmake) { throw "CMake not found in PATH or VS 2022 Build Tools." }
Write-Host "CMake: $cmake"
& $cmake --version | Select-Object -First 1

$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $git) { throw "Git not found." }
Write-Host "Git: $($git.Source)"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
} else {
    Write-Warning "nvidia-smi not found."
}

if ($env:MAXINE_ROOT) {
    Write-Host "MAXINE_ROOT: $env:MAXINE_ROOT"
} else {
    Write-Host "MAXINE_ROOT: (not set; G1 builds in baseline mode without Maxine SDK)"
}
