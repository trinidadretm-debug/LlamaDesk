<#
.SYNOPSIS
  Descarga los builds oficiales de llama-server (ggml-org/llama.cpp) para Windows
  y los deja en src-tauri/binaries/engine/{cuda,cpu}. Fija la versión en engines.lock.json.

.EXAMPLE
  ./scripts/fetch-engines.ps1                 # usa la versión de engines.lock.json (o la última si no existe)
  ./scripts/fetch-engines.ps1 -Tag latest     # actualiza a la última release
  ./scripts/fetch-engines.ps1 -Tag b13574     # fija una release concreta
#>
param(
    [string]$Tag = "",
    [string]$CudaVersion = "12.4"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$root = Split-Path -Parent $PSScriptRoot
$lockFile = Join-Path $root "engines.lock.json"
$engineDir = Join-Path $root "src-tauri/binaries/engine"
$api = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
$headers = @{ "User-Agent" = "llamadesk-fetch-engines" }

if (-not $Tag) {
    if (Test-Path $lockFile) { $Tag = (Get-Content $lockFile -Raw | ConvertFrom-Json).tag } else { $Tag = "latest" }
}
$release = if ($Tag -eq "latest") { Invoke-RestMethod "$api/latest" -Headers $headers } else { Invoke-RestMethod "$api/tags/$Tag" -Headers $headers }
$Tag = $release.tag_name
Write-Host "llama.cpp $Tag"

# El runtime de CUDA (cudart/cublas) va a engine/cuda-runtime y lo comparten los dos motores
# (llama.cpp oficial e ik_llama.cpp): la app lo añade al PATH de llama-server.
$wanted = [ordered]@{
    "cpu"          = @("llama-$Tag-bin-win-cpu-x64.zip")
    "cuda"         = @("llama-$Tag-bin-win-cuda-$CudaVersion-x64.zip")
    "cuda-runtime" = @("cudart-llama-bin-win-cuda-$CudaVersion-x64.zip")
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) "llamadesk-engines-$Tag"
New-Item -ItemType Directory -Force $tmp | Out-Null
$lock = [ordered]@{ tag = $Tag; cuda = $CudaVersion; fetched = (Get-Date).ToString("s"); assets = @() }

foreach ($kind in $wanted.Keys) {
    $dest = Join-Path $engineDir $kind
    if (Test-Path $dest) { Get-ChildItem $dest -Exclude ".gitkeep" | Remove-Item -Recurse -Force }
    New-Item -ItemType Directory -Force $dest | Out-Null
    foreach ($name in $wanted[$kind]) {
        $asset = $release.assets | Where-Object name -eq $name
        if (-not $asset) { throw "No encuentro el archivo $name en la release $Tag" }
        $zip = Join-Path $tmp $name
        if (-not (Test-Path $zip) -or (Get-Item $zip).Length -ne $asset.size) {
            Write-Host ("Descargando {0} ({1:N0} MB)..." -f $name, ($asset.size / 1MB))
            Invoke-WebRequest $asset.browser_download_url -OutFile $zip -Headers $headers
        }
        if ((Get-Item $zip).Length -ne $asset.size) { throw "Tamaño incorrecto en $name" }
        $sha = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
        if ($asset.digest -and $asset.digest -ne "sha256:$sha") { throw "SHA256 no coincide en $name" }
        Expand-Archive $zip -DestinationPath $dest -Force
        # Algunas releases traen los binarios dentro de una subcarpeta: aplanar.
        $exe = Get-ChildItem $dest -Recurse -Include "llama-server.exe", "cudart64_*.dll" | Select-Object -First 1
        if ($exe -and $exe.DirectoryName -ne $dest) {
            Get-ChildItem $exe.DirectoryName | Move-Item -Destination $dest -Force
        }
        $lock.assets += [ordered]@{ kind = $kind; name = $name; size = $asset.size; sha256 = $sha }
    }
    # Solo nos interesa el servidor y sus DLLs: quitar el resto de herramientas para reducir el instalador.
    Get-ChildItem $dest -Filter "*.exe" | Where-Object Name -ne "llama-server.exe" | Remove-Item -Force
    if ($kind -ne "cuda-runtime" -and -not (Test-Path (Join-Path $dest "llama-server.exe"))) { throw "Falta llama-server.exe en $dest" }
    New-Item -ItemType File -Force (Join-Path $dest ".gitkeep") | Out-Null
    $mb = (Get-ChildItem $dest -Recurse | Measure-Object Length -Sum).Sum / 1MB
    Write-Host ("  {0}: {1:N0} MB" -f $kind, $mb)
}

$lock | ConvertTo-Json -Depth 4 | Set-Content $lockFile -Encoding utf8
Write-Host "Listo. Versión fijada en engines.lock.json"
