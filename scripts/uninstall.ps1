[CmdletBinding()]
param(
    [string]$InstallRoot = "C:\ProgramData\obs-studio\plugins\obs-face-lock"
)

$ErrorActionPreference = "Stop"

if (Get-Process obs64 -ErrorAction SilentlyContinue) {
    throw "OBS Studio (obs64.exe) is currently running. Please close OBS before uninstalling."
}

if (Test-Path $InstallRoot) {
    Remove-Item -Path $InstallRoot -Recurse -Force
    Write-Host "Removed obs-face-lock from: $InstallRoot"
} else {
    Write-Host "Nothing to remove at: $InstallRoot"
}
