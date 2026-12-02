# Builds scripts\test_shortconv.exe -- the LFM3 short-conv layer gate (slice 3).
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
nvcc -o scripts\test_shortconv.exe scripts\lfm3_shortconv_test.cu -arch=sm_86 -O3 --use_fast_math -Xcompiler "/EHsc /O2" -Xptxas -v
if ($LASTEXITCODE -ne 0) {
    Write-Error "nvcc failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}
if (-not (Test-Path "scripts\test_shortconv.exe")) {
    Write-Error "nvcc reported success but scripts\test_shortconv.exe is missing"
    exit 1
}
Write-Host "[OK] built scripts\test_shortconv.exe"