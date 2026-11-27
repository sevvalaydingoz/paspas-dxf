@echo off
REM Paspas DXF - Windows exe derleme (yalniz GELISTIRICI icin; son kullanici bunu calistirmaz).
REM Gerekli: Python 3.12 (64 bit). Cikti: dist\PaspasDXF\PaspasDXF.exe ve dist\PaspasDXF-windows.zip
setlocal
cd /d "%~dp0\.."
py -3.12 -m venv .venv-build || goto :hata
call .venv-build\Scripts\activate.bat
python -m pip install --upgrade pip || goto :hata
python -m pip install -r requirements-build.txt || goto :hata
pyinstaller --noconfirm --clean paketleme\PaspasDXF.spec || goto :hata
powershell -NoProfile -Command "Compress-Archive -Force -Path dist\PaspasDXF -DestinationPath dist\PaspasDXF-windows.zip" || goto :hata
echo.
echo Derleme tamam: dist\PaspasDXF\PaspasDXF.exe
echo Duman testi icin: powershell -ExecutionPolicy Bypass -File paketleme\temiz_windows_testi.ps1 -Exe dist\PaspasDXF\PaspasDXF.exe
exit /b 0
:hata
echo DERLEME HATASI
exit /b 1
