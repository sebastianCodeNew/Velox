#!/usr/bin/env powershell
# Build the transpose gate standalone test

$ErrorActionPreference = "Stop"

$clPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64"
$env:PATH = "$clPath;$env:PATH"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$src = Join-Path $scriptDir "transpose_gate.cu"
$out = Join-Path $scriptDir "transpose_gate.exe"

if (Test-Path $out) { Remove-Item -Force $out }

Set-Location "C:\Sebastian\Project\Velox"
nvcc -std=c++17 -arch=sm_86 -O3 --use_fast_math -Xcompiler "/EHsc /O2" `
     "$src" -o "$out"

if (-not (Test-Path $out)) {
    Write-Error "Build failed"
    exit 1
}
Write-Host "[OK] built $out"