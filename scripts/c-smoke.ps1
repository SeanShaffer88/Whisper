# Compile and run the C caller proofs against a BUILT or STAGED DLL:
#   - tests/c_smoke.c        (current ABI, from the shipped header)
#   - tests/c_compat_v011.c  (v0.1.1-era call surface only)
# Both link the import library and LoadLibrary() the DLL given on the
# command line, so they prove exactly what a downstream C program does.
#
# Failures emit GitHub `::error::` annotations (the sandbox cannot
# read raw job logs, so the message must survive through the API).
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

function Fail([string]$Msg) {
    Write-Host "::error::$Msg"
    throw $Msg
}

$Dll = (Resolve-Path $Dll).Path
if (-not $Lib) { $Lib = "$Dll.lib" }
if (-not (Test-Path $Lib)) { Fail "import library not found next to $Dll (looked for $Lib)" }
$Lib = (Resolve-Path $Lib).Path
$HeaderDir = (Resolve-Path $HeaderDir).Path

# --- import the MSVC environment (vcvars64) into this process ---------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Fail "vswhere.exe not found - MSVC build tools missing" }
$vsPath = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $vsPath) { Fail "no Visual Studio with C++ tools found" }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
cmd /s /c "`"$vcvars`" && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') {
        Set-Item -Path "env:$($matches[1])" -Value $matches[2]
    }
}
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) { Fail "cl.exe not on PATH after vcvars64" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

function Build-Smoke([string]$Source, [string]$Exe) {
    Write-Host "cl $Source -> $Exe"
    $out = & cl /nologo /W4 "/I$HeaderDir" $Source "/Fe:$Exe" "/Fo:$OutDir\" /link $Lib 2>&1 |
        Out-String
    Write-Host $out
    if ($LASTEXITCODE -ne 0) { Fail "cl failed for ${Source}: $out" }
}

Build-Smoke "tests/c_smoke.c" (Join-Path $OutDir "c_smoke.exe")
Build-Smoke "tests/c_compat_v011.c" (Join-Path $OutDir "c_compat_v011.exe")

$smoke = Join-Path $OutDir "c_smoke.exe"
$compat = Join-Path $OutDir "c_compat_v011.exe"

# The import library binds whisper.dll at PROCESS START (before main's
# LoadLibrary runs), so the DLL's directory must be resolvable: put it
# on PATH for the child processes.
$env:Path = (Split-Path $Dll) + ";" + $env:Path

function Run-Checked([string[]]$Argv, [string]$What) {
    Write-Host "== $What =="
    $out = & $Argv[0] @($Argv[1..($Argv.Count - 1)]) 2>&1 | Out-String
    Write-Host $out
    if ($LASTEXITCODE -ne 0) { Fail "$What failed (exit $LASTEXITCODE): $out" }
}

Write-Host "== c_smoke --abi =="
if ($ExpectedVersion) {
    Run-Checked @($smoke, "--abi", $Dll, $ExpectedVersion) "c_smoke --abi"
} else {
    Run-Checked @($smoke, "--abi", $Dll) "c_smoke --abi"
}

Run-Checked @($compat, $Dll) "c_compat_v011 (link/API proof)"

if ($Mode -eq "full") {
    if (-not $Model -or -not $Wav) { Fail "-Mode full requires -Model and -Wav" }
    $Model = (Resolve-Path $Model).Path
    $Wav = (Resolve-Path $Wav).Path
    Run-Checked @($smoke, "--full", $Dll, $Model, $Wav) "c_smoke --full (real transcription)"
    Run-Checked @($compat, $Dll, $Model, $Wav) "c_compat_v011 full (v0.1.1-style transcription)"
}

Write-Host "C caller proofs passed ($Mode)."
