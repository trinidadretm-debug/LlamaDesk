<#
.SYNOPSIS
  Compila ik_llama.cpp (llama-server) con CUDA y para CPU y lo deja en
  src-tauri/binaries/engine/{ik-cuda,ik-cpu}, desde donde se empaqueta en el instalador.
  Fija el commit usado en engines.lock.json (sección "ik").

.PARAMETER Variant
  cuda | cpu | all (por defecto all)
.PARAMETER Native
  Optimiza para ESTE PC (CPU nativa y solo la arquitectura de tu GPU). Es lo que usa el botón
  "Recompilar ik_llama.cpp para este PC". Sin -Native se compila un build distribuible
  (AVX2 + CUDA para GTX 10xx, 16xx/RTX 20xx, RTX 30xx/40xx y RTX 50xx).
.PARAMETER SourceDir
  Clon existente de ik_llama.cpp que reutilizar (no se modifica: los builds van a .cache/).
.PARAMETER Commit
  Commit a compilar (por defecto el de engines.lock.json, o el último si no hay).
.PARAMETER OutRoot
  Carpeta de salida (por defecto src-tauri/binaries/engine). La app usa otra para el botón de recompilar.

.EXAMPLE
  ./scripts/build-ik-llama.ps1
  ./scripts/build-ik-llama.ps1 -Variant cpu -Native
  ./scripts/build-ik-llama.ps1 -SourceDir "J:\otro\ik_llama.cpp"
#>
param(
    [ValidateSet("cuda", "cpu", "all")][string]$Variant = "all",
    [switch]$Native,
    [string]$SourceDir = "",
    [string]$Commit = "",
    [string]$OutRoot = "",
    [string]$CudaDir = "",
    [string]$VcVars = "14.44"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$lockFile = Join-Path $root "engines.lock.json"
$cache = Join-Path $root ".cache"
if (-not $OutRoot) { $OutRoot = Join-Path $root "src-tauri/binaries/engine" }
New-Item -ItemType Directory -Force $cache | Out-Null

# ── Herramientas ───────────────────────────────────────────────────
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Falta Visual Studio Build Tools (con C++)." }
$vsDir = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsDir) { throw "Visual Studio Build Tools no tiene las herramientas de C++ (MSVC)." }
$vcvarsBat = Join-Path $vsDir "VC\Auxiliary\Build\vcvars64.bat"
$cmakeBin = Join-Path $vsDir "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
$ninjaBin = Join-Path $vsDir "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
# CUDA 12.x solo admite el compilador de VS 2022 (MSVC 14.4x): si existe se usa esa versión.
$vcvarsArg = if (Test-Path (Join-Path $vsDir "VC\Tools\MSVC\$VcVars*")) { "-vcvars_ver=$VcVars" } else { "" }

if ($Variant -ne "cpu") {
    if (-not $CudaDir) {
        $CudaDir = if ($env:CUDA_PATH) { $env:CUDA_PATH } else {
            Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
                Where-Object Name -like "v12*" | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
        }
    }
    if (-not $CudaDir -or -not (Test-Path "$CudaDir\bin\nvcc.exe")) { throw "Falta el CUDA Toolkit 12 (nvcc). Instálalo o usa -Variant cpu." }
}

# ── Código fuente ──────────────────────────────────────────────────
$lock = if (Test-Path $lockFile) { Get-Content $lockFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
if (-not $Commit -and $lock.PSObject.Properties["ik"]) { $Commit = $lock.ik.commit }

if ($SourceDir) {
    if (-not (Test-Path "$SourceDir\CMakeLists.txt")) { throw "$SourceDir no parece un clon de ik_llama.cpp" }
    $src = $SourceDir
    $head = (git -C $src rev-parse HEAD).Trim()
    if ($Commit -and $head -ne $Commit) { Write-Warning "El clon está en $head, no en $Commit (no se toca un clon ajeno)." }
    $Commit = $head
} else {
    $src = Join-Path $cache "ik_llama.cpp"
    if (-not (Test-Path "$src\.git")) {
        Write-Host "Clonando ik_llama.cpp..."
        git clone https://github.com/ikawrakow/ik_llama.cpp.git $src
        if ($LASTEXITCODE) { throw "git clone falló" }
    }
    if ($Commit) {
        git -C $src fetch --quiet origin
        git -C $src checkout --quiet $Commit
    } else {
        git -C $src pull --quiet --ff-only
    }
    if ($LASTEXITCODE) { throw "No se pudo preparar el commit $Commit" }
    $Commit = (git -C $src rev-parse HEAD).Trim()
}
Write-Host "ik_llama.cpp @ $Commit"

# ── Compilación ────────────────────────────────────────────────────
function Invoke-Build([string]$kind) {
    $suffix = if ($Native) { "$kind-native" } else { $kind }
    $build = Join-Path $cache "ik-build-$suffix"
    $common = "-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_SCHED_MAX_COPIES=1 -DGGML_IQK_FA_ALL_QUANTS=OFF"
    $cpu = if ($Native) { "-DGGML_NATIVE=ON" } else { "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON" }
    if ($kind -eq "cuda") {
        # 61 = GTX 10xx, 75 = GTX 16xx/RTX 20xx, 86 = RTX 30xx/40xx, 120 = RTX 50xx
        $arch = if ($Native) { "native" } else { "61-real;75-real;86-real;120-real" }
        $extra = "-DGGML_CUDA=ON -DGGML_CUDA_USE_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=`"$arch`" -DCMAKE_CUDA_COMPILER=`"$CudaDir\bin\nvcc.exe`" -DCUDAToolkit_ROOT=`"$CudaDir`""
        $path = "$cmakeBin;$ninjaBin;$CudaDir\bin"
    } else {
        $extra = "-DGGML_CUDA=OFF"
        $path = "$cmakeBin;$ninjaBin"
    }
    $jobs = [Environment]::ProcessorCount
    # vcvars64.bat necesita vswhere.exe en el PATH.
    $installer = Split-Path -Parent $vswhere
    # Todo el PATH antes de vcvars: en una línea de cmd, %PATH% se expande una sola vez al principio.
    $cmd = "set `"PATH=$installer;$path;%PATH%`" && call `"$vcvarsBat`" $vcvarsArg >nul && where cl >nul && " +
           "cmake -S `"$src`" -B `"$build`" $common $cpu $extra && " +
           "cmake --build `"$build`" --config Release --target llama-server -j $jobs"
    Write-Host "Compilando ik_llama.cpp ($suffix)... puede tardar bastante."
    cmd /c $cmd
    if ($LASTEXITCODE) { throw "La compilación ($suffix) falló" }

    $dest = Join-Path $OutRoot "ik-$kind"
    if (Test-Path $dest) { Get-ChildItem $dest -Exclude ".gitkeep" | Remove-Item -Recurse -Force }
    New-Item -ItemType Directory -Force $dest | Out-Null
    Get-ChildItem "$build\bin" -Recurse -Include "llama-server.exe", "*.dll" | Copy-Item -Destination $dest -Force
    if ($kind -eq "cuda") {
        # Runtime de CUDA en la carpeta compartida (engine/cuda-runtime): el usuario solo necesita el
        # driver NVIDIA. Se usa la versión más reciente (compatible hacia atrás dentro de CUDA 12).
        $rt = Join-Path $OutRoot "cuda-runtime"
        New-Item -ItemType Directory -Force $rt | Out-Null
        foreach ($dll in "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll") {
            if (Test-Path "$CudaDir\bin\$dll") { Copy-Item "$CudaDir\bin\$dll" $rt -Force }
        }
        New-Item -ItemType File -Force (Join-Path $rt ".gitkeep") | Out-Null
    }
    # Runtime de Visual C++ (no depende de que esté instalado en el PC).
    foreach ($dll in "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll") {
        if (Test-Path "$env:SystemRoot\System32\$dll") { Copy-Item "$env:SystemRoot\System32\$dll" $dest -Force }
    }
    New-Item -ItemType File -Force (Join-Path $dest ".gitkeep") | Out-Null
    # --version escribe en stderr: con cmd para que PowerShell 5.1 no lo trate como error.
    $exe = Join-Path $dest "llama-server.exe"
    $rt = Join-Path $OutRoot "cuda-runtime"
    $ver = cmd /c "set `"PATH=$rt;%PATH%`" && `"$exe`" --version 2>&1"
    $ver | Select-Object -First 2 | ForEach-Object { Write-Host "  $_" }
    $mb = (Get-ChildItem $dest -Recurse | Measure-Object Length -Sum).Sum / 1MB
    Write-Host ("  ik-{0}: {1:N0} MB en {2}" -f $kind, $mb, $dest)
}

$kinds = if ($Variant -eq "all") { @("cuda", "cpu") } else { @($Variant) }
foreach ($k in $kinds) { Invoke-Build $k }

# ── Fijar versión ──────────────────────────────────────────────────
if (-not $Native -and $OutRoot -eq (Join-Path $root "src-tauri/binaries/engine")) {
    $ik = [ordered]@{ repo = "https://github.com/ikawrakow/ik_llama.cpp"; commit = $Commit; built = (Get-Date).ToString("s"); variants = $kinds }
    $lock | Add-Member -NotePropertyName ik -NotePropertyValue $ik -Force
    $lock | ConvertTo-Json -Depth 5 | Set-Content $lockFile -Encoding utf8
    Write-Host "Commit fijado en engines.lock.json"
}
Write-Host "Listo."
