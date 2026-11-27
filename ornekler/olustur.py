"""Ornek (sentetik, sirket verisi olmayan) test TIFF'leri uretir: toplu donusturme ve Windows testi icin.
Kullanim: python ornekler/olustur.py HEDEF_KLASOR"""
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile


def logo(metin_rengi=(255, 255, 255), zemin=(0x23, 0x23, 0x23), daire=(255, 0, 0), w=1134, h=567, metin="TEST"):
    """1134 x 567 px = 400 x 200 mm (72 DPI'da tam mm'ye yakin, R03)."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = zemin
    cv2.putText(img, metin, (260, 360), cv2.FONT_HERSHEY_DUPLEX, 5.0, metin_rengi, 22, cv2.LINE_AA)
    cv2.circle(img, (150, 283), 60, daire, -1, cv2.LINE_AA)
    cv2.circle(img, (150, 283), 22, zemin, -1, cv2.LINE_AA)       # halka: ici zemin
    return img


def yaz(p, img, dpi=72):
    kw = dict(photometric="rgb", compression="lzw")
    if dpi:
        kw.update(resolution=(dpi, dpi), resolutionunit="INCH")
    tifffile.imwrite(p, img, **kw)


def olustur(hedef):
    h = Path(hedef)
    h.mkdir(parents=True, exist_ok=True)
    yaz(h / "ornek_logo.tif", logo())
    yaz(h / "BUYUK_HARF_UZANTI.TIF", logo(metin="ABC"))
    yaz(h / "ornek_onay_gerekli.tif", logo(metin_rengi=(0x0B, 0x63, 0xC0)))   # katalogda olmayan ton (Belirsiz)
    yaz(h / "dpi_yok.tif", logo(), dpi=None)
    (h / "bozuk.tif").write_bytes(b"II*\x00" + bytes(range(256)) * 8)        # TIFF gibi gorunen bozuk dosya
    (h / "tiff_degil.png").write_bytes(b"\x89PNG\r\n")                       # yok sayilmali
    return h


if __name__ == "__main__":
    print(olustur(sys.argv[1] if len(sys.argv) > 1 else "ornek_tiffler"))
