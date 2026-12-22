<#
.SYNOPSIS
  Genera en dist-installer/ el instalador de LlamaDesk y, junto a él, el paquete de motores.
  NSIS no admite más de 2 GB: el instalador (~6 MB) detecta LlamaDesk-motores.zip en su misma
  carpeta, comprueba su SHA256 y lo instala. Sin el paquete, la app descarga los motores.

.PARAMETER Lite
  Solo el instalador, sin paquete de motores.

.PARAMETER Bump
  Qué parte de la versión sube: patch (0.1.0 → 0.1.1, por defecto), minor (0.2.0), major (1.0.0)
  o none (repetir la misma). La versión vive en package.json; de ahí la toman la app y el instalador.
#>
param([switch]$Lite, [ValidateSet("patch", "minor", "major", "none")][string]$Bump = "patch")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "dist-installer"
$hash = Join-Path $root "src-tauri/installer/engines-hash.nsh"
$zip = Join-Path $out "LlamaDesk-motores.zip"
New-Item -ItemType Directory -Force $out | Out-Null
if (Test-Path $hash) { Remove-Item $hash }
if ($Lite -and (Test-Path $zip)) { Remove-Item $zip }

function Set-AppVersion([string]$v) {
    npm version $v --no-git-tag-version --allow-same-version | Out-Null
    if ($LASTEXITCODE) { throw "No se pudo cambiar la versión" }
    $toml = Join-Path $root "src-tauri/Cargo.toml"
    $new = (Get-Content (Join-Path $root "package.json") -Raw | ConvertFrom-Json).version
    $text = [IO.File]::ReadAllText($toml)
    [IO.File]::WriteAllText($toml, ([regex]'(?m)^version = "[^"]*"').Replace($text, "version = `"$new`"", 1))
    $new
}

if (-not $Lite) {
    $engine = Join-Path $root "src-tauri/binaries/engine"
    $kinds = "ik-cuda", "ik-cpu", "cuda", "cpu", "cuda-runtime"
    foreach ($k in $kinds) {
        $probe = if ($k -eq "cuda-runtime") { "cudart64_12.dll" } else { "llama-server.exe" }
        if (-not (Test-Path "$engine/$k/$probe")) { throw "Falta el motor ${k}: ejecuta scripts/fetch-engines.ps1 y scripts/build-ik-llama.ps1" }
    }
    # Solo se vuelve a comprimir si algún motor ha cambiado.
    $newest = ($kinds | ForEach-Object { Get-ChildItem "$engine/$_" -Recurse -File } | Measure-Object LastWriteTime -Maximum).Maximum
    if ((Test-Path $zip) -and (Get-Item $zip).LastWriteTime -gt $newest) {
        Write-Host "Motores sin cambios: se reutiliza el paquete."
    } else {
        Write-Host "Comprimiendo los motores..."
        & "$env:SystemRoot\System32\tar.exe" -a -c -f $zip --exclude=.gitkeep -C $engine $kinds
        if ($LASTEXITCODE) { Remove-Item $zip -ErrorAction SilentlyContinue; throw "No se pudo crear el paquete de motores" }
    }
    $sha = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    Set-Content $hash "!define ENGINES_SHA256 `"$sha`"" -Encoding ascii
}

npm install --no-fund --no-audit
if ($LASTEXITCODE) { throw "npm install falló" }
$old = (Get-Content (Join-Path $root "package.json") -Raw | ConvertFrom-Json).version
$version = $old
try {
    if ($Bump -ne "none") { $version = Set-AppVersion $Bump }
    Write-Host "LlamaDesk $old -> $version"
    npx tauri build --bundles nsis
    if ($LASTEXITCODE) { throw "tauri build falló" }
} catch {
    # Una compilación fallida no gasta número de versión.
    if ($version -ne $old) { Set-AppVersion $old | Out-Null }
    throw
}

$setup = Get-Item (Join-Path $root "src-tauri/target/release/bundle/nsis/LlamaDesk_${version}_x64-setup.exe")
Get-ChildItem $out -Filter "LlamaDesk_*-setup.exe" | Remove-Item
Copy-Item $setup.FullName $out
Get-ChildItem $out | ForEach-Object { Write-Host ("{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB)) }
if ($setup.Length -ge 15MB) { Write-Warning "El instalador supera 15 MB" }
