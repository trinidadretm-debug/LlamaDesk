<#
.SYNOPSIS
  Genera el instalador de LlamaDesk (NSIS .exe y, si cabe, .msi).

.PARAMETER Lite
  Instalador SIN motores (para medir el objetivo de < 15 MB o distribuir aparte los motores).
  Sin -Lite se incluyen los motores de src-tauri/binaries/engine (llama.cpp oficial + ik_llama.cpp,
  CUDA y CPU, con el runtime de CUDA compartido).

.EXAMPLE
  ./scripts/build-installer.ps1
  ./scripts/build-installer.ps1 -Lite
#>
param([switch]$Lite)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$engine = Join-Path $root "src-tauri/binaries/engine"
if (-not $Lite) {
    foreach ($need in "cpu", "cuda") {
        if (-not (Test-Path "$engine/$need/llama-server.exe")) { throw "Falta el motor ${need}: ejecuta scripts/fetch-engines.ps1" }
    }
    if (-not (Test-Path "$engine/ik-cuda/llama-server.exe") -and -not (Test-Path "$engine/ik-cpu/llama-server.exe")) {
        Write-Warning "ik_llama.cpp no está compilado: el instalador solo llevará llama.cpp oficial (scripts/build-ik-llama.ps1)."
    }
    $mb = (Get-ChildItem $engine -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
    Write-Host ("Motores a empaquetar: {0:N0} MB sin comprimir" -f $mb)
}

npm install --no-fund --no-audit
if ($LASTEXITCODE) { throw "npm install falló" }

if ($Lite) {
    # Sin motores: solo el script de compilación de ik y el perfil Ultron.
    # Un array sustituye a la lista de recursos (un objeto se fusionaría con la de los motores).
    $override = '{"bundle":{"targets":["nsis"],"resources":["../scripts/build-ik-llama.ps1","../profiles/ultron.json"]}}'
    $cfg = Join-Path $env:TEMP "llamadesk-lite.json"
    Set-Content $cfg $override -Encoding utf8
    npx tauri build --config $cfg
} else {
    # MSI (WiX) no admite archivos de más de 2 GB en total: con motores se genera NSIS.
    npx tauri build --bundles nsis
}
if ($LASTEXITCODE) { throw "tauri build falló" }

$out = Get-ChildItem (Join-Path $root "src-tauri/target/release/bundle") -Recurse -Include *.exe, *.msi | Sort-Object LastWriteTime -Descending
$out | ForEach-Object { Write-Host ("{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB)) }
if ($Lite) {
    $setup = $out | Where-Object Extension -eq ".exe" | Select-Object -First 1
    if ($setup -and $setup.Length -lt 15MB) { Write-Host "OK: instalador sin motores por debajo de 15 MB" } else { Write-Warning "El instalador sin motores supera 15 MB" }
}
