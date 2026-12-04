# Temiz Windows ortaminda exe testi (Python gerektirmez). Kullanim:
#   powershell -ExecutionPolicy Bypass -File paketleme\temiz_windows_testi.ps1 -Exe <PaspasDXF.exe> [-Ornekler ornekler\tiff] [-Referanslar refdata]
param([Parameter(Mandatory=$true)][string]$Exe, [string]$Ornekler = "ornekler\tiff", [string]$Referanslar = "")
$ErrorActionPreference = "Stop"
$Exe = (Resolve-Path $Exe).Path
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $pyMsg = "YOK (beklenen)" }
elseif ($py.Source -match "WindowsApps") { $pyMsg = "YOK (yalniz Microsoft Store kisayolu: $($py.Source))" }
else { $pyMsg = "VAR: $($py.Source)" }
Write-Host "PATH'te python: $pyMsg"
$tmp = Join-Path $env:TEMP ("paspas_test_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
function Calistir($argumanlar) {
  $p = Start-Process -FilePath $Exe -ArgumentList $argumanlar -Wait -PassThru -WindowStyle Hidden
  return $p.ExitCode
}
$hatalar = @()
# 1) Toplu donusturme (komut satiri kipi): 3 basarili (biri katalog disi renkli), 2 hatali (ornekler)
$out1 = Join-Path $tmp "toplu"
$rc = Calistir @("--klasor", "`"$Ornekler`"", "--cikis", "`"$out1`"")
$oz = Get-Content (Join-Path $out1 "toplu_rapor.json") -Raw -Encoding UTF8 | ConvertFrom-Json
Write-Host "Toplu: cikis=$rc toplam=$($oz.toplam) basarili=$($oz.basarili) hatali=$($oz.hatali) onay=$($oz.onay_bekliyor)"
if ($rc -ne 5 -or $oz.toplam -ne 5 -or $oz.basarili -ne 3 -or $oz.hatali -ne 2 -or $oz.onay_bekliyor -ne 0) { $hatalar += "toplu sayilar" }
foreach ($ad in @("ornek_logo.dxf", "BUYUK_HARF_UZANTI.dxf")) { if (-not (Test-Path (Join-Path $out1 $ad))) { $hatalar += "eksik $ad" } }
if (-not (Test-Path (Join-Path $out1 "raporlar\dpi_yok.rapor.html"))) { $hatalar += "hata raporu yok" }
# 2) Tekli donusturme korunuyor
$dxf = Join-Path $tmp "tekli\ornek_logo.dxf"
$rc = Calistir @("`"$(Join-Path $Ornekler 'ornek_logo.tif')`"", "`"$dxf`"", "--sessiz")
Write-Host "Tekli: cikis=$rc dxf=$(Test-Path $dxf)"
if ($rc -ne 0 -or -not (Test-Path $dxf)) { $hatalar += "tekli" }
# 3) Pencereli arayuz oz-testi (toplu + tekli, pencere icerikleri)
$res = Join-Path $tmp "gui.json"
$rc = Calistir @("--gui-test", "`"$Ornekler`"", "`"$(Join-Path $tmp 'gui')`"", "`"$res`"")
$g = Get-Content $res -Raw -Encoding UTF8 | ConvertFrom-Json
Write-Host "Arayuz: cikis=$rc ozet='$($g.ozet)' tekli=$($g.tekli_durum) ($($g.tekli_dosya)) dxf=$($g.tekli_dxf_var)"
if ($rc -ne 0 -or $g.ozet -notmatch "Toplam: 5" -or $g.listeler.basarili.Count -ne 3 -or $g.listeler.hatali.Count -ne 2 -or $g.listeler.onay_bekliyor.Count -ne 0) { $hatalar += "arayuz toplu" }
if ($g.tekli_durum -ne "basarili" -or -not $g.tekli_dxf_var) { $hatalar += "arayuz tekli" }
# 4) Istege bagli: referans TIFF'ler (9 dosya: 8 basarili + 10.tif onay bekliyor)
if ($Referanslar -and (Test-Path $Referanslar)) {
  $out4 = Join-Path $tmp "referans"
  $rc = Calistir @("--klasor", "`"$Referanslar`"", "--cikis", "`"$out4`"")
  $r = Get-Content (Join-Path $out4 "toplu_rapor.json") -Raw -Encoding UTF8 | ConvertFrom-Json
  Write-Host "Referanslar: toplam=$($r.toplam) basarili=$($r.basarili) hatali=$($r.hatali) onay=$($r.onay_bekliyor)"
  if ($r.toplam -ne 9 -or $r.basarili -ne 8 -or $r.hatali -ne 0 -or $r.onay_bekliyor -ne 1) { $hatalar += "referanslar" }
}
Write-Host "Test klasoru: $tmp"
if ($hatalar.Count) { Write-Host "BASARISIZ: $($hatalar -join ', ')"; exit 1 } else { Write-Host "TUM TESTLER GECTI"; exit 0 }
