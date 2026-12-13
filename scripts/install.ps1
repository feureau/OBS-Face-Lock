[CmdletBinding()]
param(
    [string]$Config = "RelWithDebInfo",
    [string]$InstallRoot = "C:\ProgramData\obs-studio\plugins\obs-face-lock"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

if (Get-Process obs64 -ErrorAction SilentlyContinue) {
    throw "OBS Studio (obs64.exe) is currently running. Please close OBS before installing."
}

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue)?.Source
if (-not $cmake) {
    $cmake = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
}
if (-not (Test-Path $cmake)) { throw "CMake not found." }

$StageDir = Join-Path $RepoRoot "stage"
& $cmake --install "$RepoRoot\build_x64" --config $Config --prefix $StageDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$SourcePluginDir = Join-Path $StageDir "obs-face-lock"
if (-not (Test-Path $SourcePluginDir)) {
    throw "Staged plugin directory not found at $SourcePluginDir"
}

New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
Copy-Item -Path "$SourcePluginDir\*" -Destination $InstallRoot -Recurse -Force
Write-Host "Installed obs-face-lock to: $InstallRoot"
