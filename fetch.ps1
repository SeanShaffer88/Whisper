# Download the pinned upstream sources (and, on request, the test model)
# into vendor/ and verify SHA-256 against pins.txt.
# Sources are NEVER committed; vendor/ is gitignored.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File fetch.ps1                 # sources + test model (historical behavior)
#   powershell -ExecutionPolicy Bypass -File fetch.ps1 -Source         # hash-pinned sources only (normal builds)
#   powershell -ExecutionPolicy Bypass -File fetch.ps1 -Model          # test model only (test jobs)
#   powershell -ExecutionPolicy Bypass -File fetch.ps1 -Source -Model  # both (same as no arguments)
#
# Downloads are staged as vendor/<file>.part, verified, and only then
# moved over the final name, so an interrupted or mismatched download
# never clobbers an existing good copy. A file already on disk that
# matches the pin is kept as-is. This is the Windows twin of fetch.sh:
# same pins.txt, same staging, same atomic replace.
param(
    [switch]$Source,
    [switch]$Model
)
$ErrorActionPreference = "Stop"

if (-not $Source -and -not $Model) {
    $Source = $true
    $Model = $true
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# Windows PowerShell 5.1 defaults to TLS 1.0, which GitHub rejects.
[System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12

# pins.txt is KEY=VALUE lines; comments and blanks ignored.
$pins = @{}
foreach ($line in Get-Content (Join-Path $root "pins.txt")) {
    $line = $line.Trim()
    if ($line -eq "" -or $line.StartsWith("#")) { continue }
    $i = $line.IndexOf("=")
    if ($i -lt 1) { continue }
    $pins[$line.Substring(0, $i)] = $line.Substring($i + 1)
}
function Pin([string]$Name) {
    if (-not $pins.ContainsKey($Name)) { throw "pins.txt is missing an entry for $Name" }
    $pins[$Name]
}

New-Item -ItemType Directory -Force -Path (Join-Path $root "vendor") | Out-Null

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLower()
}

# Fetch-Url URL FILE PINNED_SHA256 — keep an existing good copy,
# otherwise download to FILE.part, verify, then atomically replace.
function Fetch-Url {
    param([string]$Url, [string]$File, [string]$Want)
    $dest = Join-Path $root "vendor/$File"
    if (Test-Path $dest) {
        $got = Get-Sha256 $dest
        if ($got -eq $Want.ToLower()) {
            Write-Host "verified $File ($got)"
            return
        }
        Write-Host "existing $File does not match the pin — replacing it"
        Remove-Item -Force $dest
    }
    Write-Host "downloading $Url"
    $part = "$dest.part"
    Remove-Item -Force -ErrorAction SilentlyContinue $part
    try {
        Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing
    } catch {
        Remove-Item -Force -ErrorAction SilentlyContinue $part
        throw "fetch.ps1: download failed: $Url"
    }
    $got = Get-Sha256 $part
    if ($got -ne $Want.ToLower()) {
        Remove-Item -Force $part
        throw "SHA-256 MISMATCH for $File`n  pinned: $Want`n  actual: $got"
    }
    Move-Item -Force $part $dest
    Write-Host "verified $File ($got)"
}

$whisperVersion = Pin "WHISPER_VERSION"
$whisperDir = Pin "WHISPER_DIR"
$whisperUrl = Pin "WHISPER_URL"
$whisperSha = Pin "WHISPER_SHA256"

if ($Source) {
    Fetch-Url $whisperUrl "whisper-$whisperVersion.tar.gz" $whisperSha

    # Extract into a staging tree, validate it, and only then replace
    # vendor/src-whisper — a failed extraction never leaves a broken
    # tree where a good one was.
    $tmp = Join-Path $root "vendor/tmp-whisper"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    $tarball = Join-Path $root "vendor/whisper-$whisperVersion.tar.gz"
    try {
        tar -xzf $tarball -C $tmp
        if ($LASTEXITCODE -ne 0) { throw "tar exited with $LASTEXITCODE" }
    } catch {
        Remove-Item -Recurse -Force $tmp
        throw "fetch.ps1: extraction failed for vendor/whisper-$whisperVersion.tar.gz"
    }
    $cmake = Join-Path $tmp "$whisperDir/CMakeLists.txt"
    $header = Join-Path $tmp "$whisperDir/include/whisper.h"
    if (-not (Test-Path $cmake) -or -not (Test-Path $header)) {
        Remove-Item -Recurse -Force $tmp
        throw "fetch.ps1: extracted tree is missing CMakeLists.txt or include/whisper.h"
    }
    $srcRoot = Join-Path $root "vendor/src-whisper"
    if (Test-Path $srcRoot) { Remove-Item -Recurse -Force $srcRoot }
    Move-Item (Join-Path $tmp $whisperDir) $srcRoot
    Remove-Item -Recurse -Force $tmp
    # Tar extraction preserves the release-date mtime, which cargo's
    # build-script fingerprint can mistake for "unchanged" if a build ran
    # while the tree was absent. Stamp the FINAL header so the probe
    # re-runs (the temp path is gone after the move above).
    $finalHeader = Join-Path $srcRoot "include/whisper.h"
    if (-not (Test-Path $finalHeader)) {
        throw "fetch.ps1: vendor/src-whisper/include/whisper.h missing after move"
    }
    (Get-Item $finalHeader).LastWriteTime = Get-Date
    Write-Host "sources ready in vendor/src-whisper"
}

if ($Model) {
    $modelName = Pin "TEST_MODEL_NAME"
    $modelUrl = Pin "TEST_MODEL_URL"
    $modelSha = Pin "TEST_MODEL_SHA256"
    Fetch-Url $modelUrl $modelName $modelSha
    Write-Host "test model at vendor/$modelName"
}
