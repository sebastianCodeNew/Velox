# Builds scripts\llama_logits_dump.exe -- a llama.cpp logit/embeddings dumper.
#
# Uses the DLLs in tools\llama-cpp-cuda (gitignored) and headers fetched from the
# matching llama.cpp commit (372dc5ca1, build 12199). Import libs are generated
# from the DLLs so no .lib ships with the build.
$ErrorActionPreference = 'Stop'
$commit = '372dc5ca1'
$root = "C:\Sebastian\Project\Velox"
$inc = "$root\tools\llama-cpp-cuda\include"
$dllDir = "$root\tools\llama-cpp-cuda"
New-Item -ItemType Directory -Force -Path $inc | Out-Null

$headers = @{
    'llama.h'        = "include/llama.h"
    'ggml.h'         = "ggml/include/ggml.h"
    'ggml-cpu.h'     = "ggml/include/ggml-cpu.h"
    'ggml-backend.h' = "ggml/include/ggml-backend.h"
    'ggml-alloc.h'   = "ggml/include/ggml-alloc.h"
    'ggml-opt.h'     = "ggml/include/ggml-opt.h"
    'ggml-metal.h'   = "ggml/include/ggml-metal.h"
    'ggml-cann.h'    = "ggml/include/ggml-cann.h"
    'ggml-sycl.h'    = "ggml/include/ggml-sycl.h"
    'gguf.h'         = "ggml/include/gguf.h"
}
foreach ($name in $headers.Keys) {
    $url = "https://raw.githubusercontent.com/ggml-org/llama.cpp/$commit/$($headers[$name])"
    (Invoke-WebRequest -Uri $url -UseBasicParsing).Content | Out-File "$inc\$name" -Encoding ascii -NoNewline
}

$clPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64"
$env:PATH = "$clPath;$env:PATH"
$sdk = (Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\Include" -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name
$env:INCLUDE = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\include;C:\Program Files (x86)\Windows Kits\10\Include\$sdk\ucrt;C:\Program Files (x86)\Windows Kits\10\Include\$sdk\um;C:\Program Files (x86)\Windows Kits\10\Include\$sdk\shared"
$env:LIB = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\lib\x64;C:\Program Files (x86)\Windows Kits\10\Lib\$sdk\ucrt\x64;C:\Program Files (x86)\Windows Kits\10\Lib\$sdk\um\x64"

Set-Location $root
foreach ($dll in @('llama','ggml-base','ggml')) {
    $out = dumpbin /exports "$dllDir\$dll.dll" 2>&1
    $names = $out | ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)$') { $matches[1] } }
    "LIBRARY $dll.dll" | Out-File "$dll.def" -Encoding ascii
    "EXPORTS" | Out-File "$dll.def" -Append -Encoding ascii
    $names | Out-File "$dll.def" -Append -Encoding ascii
    lib /def:$dll.def /out:$dll.lib /machine:x64 | Out-Null
    Remove-Item "$dll.def" -ErrorAction SilentlyContinue
}

cl /nologo /EHsc /std:c++17 /I $inc scripts\llama_logits_dump.cpp llama.lib ggml-base.lib ggml.lib /Fe:scripts\llama_logits_dump.exe
if ($LASTEXITCODE -ne 0) { Write-Error "cl failed"; exit $LASTEXITCODE }
cl /nologo /EHsc /std:c++17 /I $inc scripts\llama_layer_dump.cpp llama.lib ggml-base.lib ggml.lib /Fe:scripts\llama_layer_dump.exe
if ($LASTEXITCODE -ne 0) { Write-Error "cl (layer dump) failed"; exit $LASTEXITCODE }
cl /nologo /EHsc /std:c++17 /I $inc scripts\llama_greedy.cpp llama.lib ggml-base.lib ggml.lib /Fe:scripts\llama_greedy.exe
if ($LASTEXITCODE -ne 0) { Write-Error "cl (greedy) failed"; exit $LASTEXITCODE }
Copy-Item "$dllDir\*.dll" scripts\ -Force
Write-Host "[OK] built scripts\llama_logits_dump.exe scripts\llama_layer_dump.exe scripts\llama_greedy.exe"
