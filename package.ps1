# Package the x64 Whisper DLL + CLI into dist/Whisper-<version>-x64.zip.
#
# This is the SINGLE packaging path: ci.yml's package job and the
# release workflow both call this script, so what validation exercised
# is byte-for-byte what a release ships.
#
#   powershell -ExecutionPolicy Bypass -File package.ps1 [-Version 0.2.0] `
#       [-Model vendor/ggml-tiny.en.bin] [-Wav vendor/src-whisper/samples/jfk.wav]
#
# Steps: stage -> SHA256SUMS.txt (inside the zip) -> zip -> extract the
# zip to a temp dir -> C caller proofs (c_smoke + v0.1.1 compat)
# against the EXTRACTED copy (a clean-machine-style smoke: nothing
# from target/ can leak in) -> CLI version agreement + old-invocation
# compatibility -> PE/signature report -> dist/SHA256SUMS.txt for the
# release attachment. Binaries are UNSIGNED (reported, not hidden).
param(
    [string]$Version,
    [string]$Model,
    [string]$Wav
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not $Version) {
    $meta = cargo metadata --no-deps --format-version 1 | ConvertFrom-Json
    $Version = $meta.packages[0].version
}
# Tags are v-prefixed (v0.2.0); package version is bare (0.2.0).
$tagVersion = $Version.TrimStart("v")

# Version agreement: Cargo.toml must match what we are packaging.
$cargoVersion = (Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"([^"]+)"' |
    Select-Object -First 1).Matches[0].Groups[1].Value
if ($cargoVersion -ne $tagVersion) {
    throw "version disagreement: Cargo.toml=$cargoVersion requested=$tagVersion"
}

$stageName = "Whisper-$tagVersion-x64"
$stage = Join-Path $root "dist/$stageName"
$zip = Join-Path $root "dist/$stageName.zip"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
if (Test-Path $zip) { Remove-Item -Force $zip }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

foreach ($f in @(
        "target/release/whisper.dll",
        "target/release/whisper.exe",
        "target/release/whisper.dll.lib",
        "include/whisper.h",
        "LICENSE",
        "README.md",
        "CHANGELOG.md"
    )) {
    if (-not (Test-Path $f)) { throw "missing package input: $f (build release first)" }
    Copy-Item $f $stage
}

# SHA-256 of every staged file, shipped inside the zip.
$lines = Get-ChildItem $stage -File | Sort-Object Name | ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 -Path $_.FullName).Hash.ToLower()
    "$h  $($_.Name)"
}
Set-Content -Path (Join-Path $stage "SHA256SUMS.txt") -Value $lines

Compress-Archive -Path "$stage/*" -DestinationPath $zip -Force
Write-Host "packaged $zip"

# --- clean-copy smoke: run against the ZIP's contents only ------------
$smokeRoot = Join-Path $root "dist/.smoke-$tagVersion"
if (Test-Path $smokeRoot) { Remove-Item -Recurse -Force $smokeRoot }
Expand-Archive -Path $zip -DestinationPath $smokeRoot -Force
$stagedDll = Join-Path $smokeRoot "whisper.dll"
$stagedLib = Join-Path $smokeRoot "whisper.dll.lib"
$stagedHeader = Join-Path $smokeRoot "whisper.h"

# PE machine check (must be x64 / 0x8664) + signature status.
function Get-PEMachine([string]$Path) {
    $b = [IO.File]::ReadAllBytes($Path)
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    [BitConverter]::ToUInt16($b, $pe + 4)
}
foreach ($exe in @($stagedDll, (Join-Path $smokeRoot "whisper.exe"))) {
    $m = Get-PEMachine $exe
    if ($m -ne 0x8664) { throw "$exe is not x64 (machine=0x$($m.ToString('X4')))" }
    $sig = Get-AuthenticodeSignature $exe
    Write-Host ("signature {0}: {1}" -f (Split-Path $exe -Leaf), $sig.Status)
    if ($sig.Status -eq "Valid") {
        Write-Host "  (binaries are signed)"
    } else {
        Write-Host "  (binaries are UNSIGNED — documented as such in README)"
    }
}

# C caller proofs against the extracted header + import lib + DLL.
$smokeArgs = @{
    Mode         = "abi"
    Dll          = $stagedDll
    Lib          = $stagedLib
    HeaderDir    = $smokeRoot
    ExpectedVersion = $tagVersion
    OutDir       = "target/c-smoke-package"
}
& (Join-Path $root "scripts/c-smoke.ps1") @smokeArgs

# CLI checks against the extracted copy: version agreement and the
# v0.1.1 invocation shape (same flags, documented error, empty stdout).
$cli = Join-Path $smokeRoot "whisper.exe"
$cliVersion = (& $cli --version).Trim()
$expect = "whisper $tagVersion"
if ($cliVersion -ne $expect) { throw "CLI version '$cliVersion' != '$expect'" }
Write-Host "CLI version agreement: $cliVersion"

$o = & $cli transcribe --model definitely-missing.bin --wav missing.wav 2>&1 |
    Out-String
$code = $LASTEXITCODE
if ($code -ne 3) { throw "old invocation must exit 3 (NOT_FOUND), got $code" }
Write-Host "v0.1.1-style CLI invocation exits 3 as before"

if ($Model -and $Wav) {
    $Model = (Resolve-Path $Model).Path
    $Wav = (Resolve-Path $Wav).Path
    & (Join-Path $root "scripts/c-smoke.ps1") -Mode full -Dll $stagedDll `
        -Lib $stagedLib -HeaderDir $smokeRoot -Model $Model -Wav $Wav `
        -ExpectedVersion $tagVersion -OutDir "target/c-smoke-package"
    # CLI transcription of the JFK fixture through the staged copy.
    $json = & $cli transcribe --model $Model --wav $Wav --no-segments |
        Out-String
    if ($LASTEXITCODE -ne 0) { throw "staged CLI transcription failed" }
    if ($json -notmatch "fellow Americans" -and $json -notmatch "fellow americans") {
        throw "staged CLI did not produce the JFK line: $json"
    }
    Write-Host "staged CLI transcription OK"
}

Remove-Item -Recurse -Force $smokeRoot

# Release-facing checksum of the zip itself.
$zipHash = (Get-FileHash -Algorithm SHA256 -Path $zip).Hash.ToLower()
Set-Content -Path (Join-Path $root "dist/SHA256SUMS.txt") -Value "$zipHash  $(Split-Path $zip -Leaf)"
Write-Host "zip sha256: $zipHash"
Write-Host "package ready: $zip"
