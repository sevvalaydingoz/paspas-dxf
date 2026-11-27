"""Windows exe giris noktasi. Arguman yoksa pencereli uygulama, varsa komut satiri (toplu donusturmenin
her dosyayi ayri surecte islemek icin kullandigi kip)."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from paspas_dxf.__main__ import main
    sys.exit(main())
