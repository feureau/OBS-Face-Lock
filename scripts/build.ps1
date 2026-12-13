[CmdletBinding()]
param(
    [switch]$CoreOnly,
    [string]$Config = "RelWithDebInfo",
    [string]$MaxineRoot = $env:MAXINE_ROOT
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue)?.Source
if (-not $cmake) {
    $cmake = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
}
if (-not (Test-Path $cmake)) { throw "CMake not found." }
$ctest = Join-Path (Split-Path -Parent $cmake) "ctest.exe"

Push-Location $RepoRoot
try {
    if ($CoreOnly) {
        & $cmake -S $RepoRoot -B "$RepoRoot\build_core" -G "Visual Studio 17 2022" -A x64 -DFACE_LOCK_CORE_TESTS_ONLY=ON
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $cmake --build "$RepoRoot\build_core" --config $Config
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $ctest --test-dir "$RepoRoot\build_core" -C $Config --output-on-failure
        exit $LASTEXITCODE
    }

    $extraArgs = @()
    if ($MaxineRoot) {
        $extraArgs += "-DMAXINE_ROOT=$MaxineRoot"
    }
    & $cmake --preset windows-x64 @extraArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $cmake --build --preset windows-x64 --config $Config
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $ctest --test-dir "$RepoRoot\build_x64" -C $Config --output-on-failure
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
