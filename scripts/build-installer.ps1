<#
.SYNOPSIS
  Genera en dist-installer/ el instalador de LlamaDesk y, junto a él, el paquete de motores.
  NSIS no admite más de 2 GB: el instalador (~6 MB) detecta LlamaDesk-motores.zip en su misma
  carpeta, comprueba su SHA256 y lo instala. Sin el paquete, la app descarga los motores.

.PARAMETER Lite
  Solo el instalador, sin paquete de motores.
#>
param([switch]$Lite)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "dist-installer"
$hash = Join-Path $root "src-tauri/installer/engines-hash.nsh"
$zip = Join-Path $out "LlamaDesk-motores.zip"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force $out | Out-Null
if (Test-Path $hash) { Remove-Item $hash }

if (-not $Lite) {
    $engine = Join-Path $root "src-tauri/binaries/engine"
    $kinds = "ik-cuda", "ik-cpu", "cuda", "cpu", "cuda-runtime"
    foreach ($k in $kinds) {
        $probe = if ($k -eq "cuda-runtime") { "cudart64_12.dll" } else { "llama-server.exe" }
        if (-not (Test-Path "$engine/$k/$probe")) { throw "Falta el motor ${k}: ejecuta scripts/fetch-engines.ps1 y scripts/build-ik-llama.ps1" }
    }
    Write-Host "Comprimiendo los motores..."
    & "$env:SystemRoot\System32\tar.exe" -a -c -f $zip --exclude=.gitkeep -C $engine $kinds
    if ($LASTEXITCODE) { throw "No se pudo crear el paquete de motores" }
    $sha = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    Set-Content $hash "!define ENGINES_SHA256 `"$sha`"" -Encoding ascii
}

npm install --no-fund --no-audit
if ($LASTEXITCODE) { throw "npm install falló" }
npx tauri build --bundles nsis
if ($LASTEXITCODE) { throw "tauri build falló" }

$setup = Get-ChildItem (Join-Path $root "src-tauri/target/release/bundle/nsis") -Filter *.exe | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Copy-Item $setup.FullName $out
Get-ChildItem $out | ForEach-Object { Write-Host ("{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB)) }
if ($setup.Length -ge 15MB) { Write-Warning "El instalador supera 15 MB" }
