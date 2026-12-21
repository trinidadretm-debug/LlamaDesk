# Convierte branding/installer.html en los BMP de la ventana del instalador (usa Microsoft Edge).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
$png = Join-Path $env:TEMP "llamadesk-installer.png"
Remove-Item $png -ErrorAction SilentlyContinue
Start-Process $edge -Wait -ArgumentList "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--user-data-dir=`"$env:TEMP\llamadesk-edge`"", "--window-size=600,400", "--screenshot=`"$png`"", "`"file:///$($root -replace '\\','/')/branding/installer.html`""
Add-Type -AssemblyName System.Drawing
$img = [Drawing.Bitmap]::new($png)
foreach ($a in @(@("sidebar", 0, 164, 314), @("header", 200, 150, 57))) {
    $rect = [Drawing.Rectangle]::new($a[1], 0, $a[2], $a[3])
    $bmp = $img.Clone($rect, [Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $bmp.Save("$root\src-tauri\installer\$($a[0]).bmp", [Drawing.Imaging.ImageFormat]::Bmp)
    $bmp.Dispose()
}
$img.Dispose()
Write-Host "Imagenes del instalador generadas."
