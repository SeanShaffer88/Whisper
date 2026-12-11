# Compile and run the C caller proofs against a BUILT or STAGED DLL:
#   - tests/c_smoke.c        (current ABI, from the shipped header)
#   - tests/c_compat_v011.c  (v0.1.1-era call surface only)
# Both link the import library and LoadLibrary() the DLL given on the
# command line, so they prove exactly what a downstream C program does.
#
# Used by ci.yml (fresh build) and package.ps1 (zip-extracted copy).
param(
    [Parameter(Mandatory)][ValidateSet("abi", "full")][string]$Mode,
    [Parameter(Mandatory)][string]$Dll,
    [string]$Lib,
    [string]$HeaderDir = "include",
    [string]$Model,
    [string]$Wav,
    [string]$ExpectedVersion,
    [string]$OutDir = "target/c-smoke"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$Dll = (Resolve-Path $Dll).Path
if (-not $Lib) { $Lib = [IO.Path]::ChangeExtension($Dll, ".lib") }
if (-not (Test-Path $Lib)) {
    # MSVC import lib for a cdylib is named whisper.dll.lib.
    $Lib = "$Dll.lib"
}
$Lib = (Resolve-Path $Lib).Path
$HeaderDir = (Resolve-Path $HeaderDir).Path

# --- import the MSVC environment (vcvars64) into this process ---------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found — MSVC build tools missing" }
$vsPath = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $vsPath) { throw "no Visual Studio with C++ tools found" }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
cmd /s /c "`"$vcvars`" && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') {
        Set-Item -Path "env:$($matches[1])" -Value $matches[2]
    }
}
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) { throw "cl.exe not on PATH after vcvars64" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

function Build-Smoke([string]$Source, [string]$Exe) {
    Write-Host "cl $Source -> $Exe"
    & cl /nologo /W4 /WX /I $HeaderDir $Source "/Fe:$Exe" "/Fo:$OutDir\\" `
        /link $Lib
    if ($LASTEXITCODE -ne 0) { throw "cl failed for $Source" }
}

Build-Smoke "tests/c_smoke.c" (Join-Path $OutDir "c_smoke.exe")
Build-Smoke "tests/c_compat_v011.c" (Join-Path $OutDir "c_compat_v011.exe")

$smoke = Join-Path $OutDir "c_smoke.exe"
$compat = Join-Path $OutDir "c_compat_v011.exe"

Write-Host "== c_smoke --abi =="
if ($ExpectedVersion) {
    & $smoke --abi $Dll $ExpectedVersion
} else {
    & $smoke --abi $Dll
}
if ($LASTEXITCODE -ne 0) { throw "c_smoke --abi failed ($LASTEXITCODE)" }

Write-Host "== c_compat_v011 (link/API proof) =="
& $compat $Dll
if ($LASTEXITCODE -ne 0) { throw "c_compat_v011 failed ($LASTEXITCODE)" }

if ($Mode -eq "full") {
    if (-not $Model -or -not $Wav) { throw "-Mode full requires -Model and -Wav" }
    $Model = (Resolve-Path $Model).Path
    $Wav = (Resolve-Path $Wav).Path
    Write-Host "== c_smoke --full (real transcription) =="
    & $smoke --full $Dll $Model $Wav
    if ($LASTEXITCODE -ne 0) { throw "c_smoke --full failed ($LASTEXITCODE)" }
    Write-Host "== c_compat_v011 full (v0.1.1-style transcription) =="
    & $compat $Dll $Model $Wav
    if ($LASTEXITCODE -ne 0) { throw "c_compat_v011 full failed ($LASTEXITCODE)" }
}

Write-Host "C caller proofs passed ($Mode)."
