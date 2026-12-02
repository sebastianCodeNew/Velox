# Builds scripts\test_attn.exe -- the LFM3 attention layer gate (slice 4).
$ErrorActionPreference = 'Stop'

$clPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64"
$env:PATH = "$clPath;$env:PATH"
$incPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\include"
$libPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\lib\x64"
$winSdkInc = "C:\Program Files (x86)\Windows Kits\10\Include"
$winSdkLib = "C:\Program Files (x86)\Windows Kits\10\Lib"
$sdkVer = (Get-ChildItem $winSdkInc -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name
$env:INCLUDE = "$incPath;$winSdkInc\$sdkVer\ucrt;$winSdkInc\$sdkVer\um;$winSdkInc\$sdkVer\shared"
$env:LIB = "$libPath;$winSdkLib\$sdkVer\ucrt\x64;$winSdkLib\$sdkVer\um\x64"

Set-Location "C:\Sebastian\Project\Velox"
nvcc -o scripts\test_attn.exe scripts\lfm3_attn_test.cu -arch=sm_86 -O3 --use_fast_math -Xcompiler "/EHsc /O2" -Xptxas -v
if ($LASTEXITCODE -ne 0) {
    Write-Error "nvcc failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}
if (-not (Test-Path "scripts\test_attn.exe")) {
    Write-Error "nvcc reported success but scripts\test_attn.exe is missing"
    exit 1
}
Write-Host "[OK] built scripts\test_attn.exe"