"""Paspas DXF: 72 DPI TIFF -> kakma paspas DXF.

Kullanim:
  (arguman yok)                                  -> pencereli uygulama (toplu + tekli donusturme)
  GIRIS.tif CIKIS.dxf [--rapor R.html] [--json R.json] [--ayar A.yaml] [--referans REF.dxf] [--sessiz]
                                                 -> tekli donusturme
  --klasor KLASOR [--cikis KLASOR] [--alt-klasorler] [--birlestir] [--ayar A.yaml]
                                                 -> toplu donusturme (komut satiri); --birlestir: TIFF iceren her
                                                    klasor tek DXF (adet dosya adindan: 2adet, 3ad)
  --siparis KLASOR CIKIS.dxf [--rapor R.html] [--json R.json] [--ayar A.yaml] [--sessiz]
                                                 -> tek siparis klasoru -> tek DXF
Cikis kodlari (tekli, siparis): 0 DXF uretildi · 3 dogrulama kapisi kaldi / onay gerekli (DXF yazilmadi)
                       2 girdi ya da tasarim hatasi · 1 beklenmeyen hata
Cikis kodlari (toplu): 0 hepsi basarili · 5 hatali ya da onay bekleyen dosya var · 2 klasor hatasi
"""
import argparse
import json
import os
import sys
import traceback


def _konsol_hazirla():
    # pencereli (konsolsuz) exe'de stdout/stderr yoktur
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _hata_raporu_yaz(json_yolu, html_yolu, giris, mesaj, ayrinti=""):
    from pathlib import Path
    from .batch import _hata_raporu
    if json_yolu and html_yolu:
        _hata_raporu(Path(json_yolu), Path(html_yolu), giris, mesaj, ayrinti)


def tekli(argv):
    ap = argparse.ArgumentParser(prog="paspas_dxf", description="72 DPI TIFF -> kakma paspas DXF (referans standardi)")
    ap.add_argument("giris", help="TIFF dosyasi (RGB, 72 DPI)")
    ap.add_argument("cikis", help="uretilecek DXF")
    ap.add_argument("--rapor", help="HTML rapor yolu (varsayilan: CIKIS.rapor.html)")
    ap.add_argument("--json", help="JSON rapor yolu (varsayilan: CIKIS.rapor.json)")
    ap.add_argument("--ayar", help="config.yaml uzerine yazilacak ayar dosyasi (K8 varsayilanlari vb.)")
    ap.add_argument("--referans", help="karsilastirma icin referans DXF (istege bagli)")
    ap.add_argument("--sessiz", action="store_true")
    a = ap.parse_args(argv)
    base = a.cikis[:-4] if a.cikis.lower().endswith(".dxf") else a.cikis
    rhtml, rjson = a.rapor or base + ".rapor.html", a.json or base + ".rapor.json"
    from .io_scale import InputError
    from .settings import load_config
    from .topology import DesignError
    try:
        cfg = load_config(a.ayar)
        from .pipeline import convert
        res = convert(a.giris, a.cikis, cfg, a.referans, rhtml, rjson,
                      progress=(lambda *_: None) if a.sessiz else (lambda m: print(m, file=sys.stderr)))
    except (InputError, DesignError, FileNotFoundError) as e:
        print(f"HATA: {e}", file=sys.stderr)
        _hata_raporu_yaz(rjson, rhtml, a.giris, str(e))
        return 2
    except Exception as e:
        tb = traceback.format_exc()
        print(f"BEKLENMEYEN HATA: {e!r}\n{tb}", file=sys.stderr)
        _hata_raporu_yaz(rjson, rhtml, a.giris, f"Beklenmeyen hata: {e!r}", tb)
        return 1
    for g in res["gates"]:
        print(f"{g.durum:6s} {g.ad}: {g.ayrinti}")
    print(f"Durum: {res['durum']}  ({res['sure_sn']:.0f} sn)")
    return 0 if res["durum"] == "URETILDI" else 3


def siparis(argv):
    ap = argparse.ArgumentParser(prog="paspas_dxf --siparis", description="Klasordeki TIFF'leri (adetleriyle) tek DXF'te birlestirir")
    ap.add_argument("--siparis", required=True, dest="klasor", help="siparis klasoru (TIFF'ler)")
    ap.add_argument("cikis", help="uretilecek DXF")
    ap.add_argument("--rapor", help="HTML rapor yolu (varsayilan: CIKIS.rapor.html)")
    ap.add_argument("--json", help="JSON rapor yolu (varsayilan: CIKIS.rapor.json)")
    ap.add_argument("--ayar", help="ayar dosyasi (YAML)")
    ap.add_argument("--sessiz", action="store_true")
    a = ap.parse_args(argv)
    base = a.cikis[:-4] if a.cikis.lower().endswith(".dxf") else a.cikis
    rhtml, rjson = a.rapor or base + ".rapor.html", a.json or base + ".rapor.json"
    try:
        from .settings import load_config
        from .siparis import birlesik_donustur
        rap = birlesik_donustur(a.klasor, a.cikis, load_config(a.ayar), rhtml, rjson,
                                progress=(lambda *_: None) if a.sessiz else (lambda m: print(m, file=sys.stderr)))
    except Exception as e:
        tb = traceback.format_exc()
        print(f"BEKLENMEYEN HATA: {e!r}\n{tb}", file=sys.stderr)
        _hata_raporu_yaz(rjson, rhtml, a.klasor, f"Beklenmeyen hata: {e!r}", tb)
        return 1
    for t in rap["tasarimlar"]:
        print(f"{t['dosya']} x{t['adet']}: {t['durum']} {t['aciklama']}")
    for g in rap["kapilar"]:
        print(f"{g['durum']:6s} {g['ad']}: {g['ayrinti']}")
    print(f"Durum: {rap['durum']}" + (f" ({rap['hata']})" if rap.get("hata") else ""))
    return {"URETILDI": 0, "HATA": 2}.get(rap["durum"], 3)


def toplu(argv):
    ap = argparse.ArgumentParser(prog="paspas_dxf --klasor", description="Klasordeki tum TIFF'leri donusturur")
    ap.add_argument("--klasor", required=True, help="TIFF klasoru")
    ap.add_argument("--cikis", help="DXF cikis klasoru (varsayilan: KLASOR/DXF_cikti)")
    ap.add_argument("--alt-klasorler", action="store_true", help="alt klasorleri de tara")
    ap.add_argument("--birlestir", action="store_true", help="TIFF iceren her klasor tek DXF (adet dosya adindan)")
    ap.add_argument("--ayar", help="ayar dosyasi (YAML)")
    a = ap.parse_args(argv)
    from .batch import DURUM_ADI, toplu_donustur

    def ilerleme(olay, i, n, veri):
        if olay == "basla":
            print(f"[{i + 1}/{n}] {veri} ...", flush=True)
        else:
            print(f"      -> {DURUM_ADI[veri.durum]} ({veri.sure_sn} sn): {veri.aciklama}", flush=True)
    try:
        oz = toplu_donustur(a.klasor, a.cikis, a.ayar, a.alt_klasorler, ilerleme, birlestir=a.birlestir)
    except NotADirectoryError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 2
    print(f"Toplam: {oz['toplam']}  Başarılı: {oz['basarili']}  Hatalı: {oz['hatali']}  "
          f"Onay bekleyen: {oz['onay_bekliyor']}  ({oz['sure_sn']} sn)")
    print(f"Toplu rapor: {os.path.join(oz['cikis_klasoru'], 'toplu_rapor.html')}")
    return 0 if oz["basarili"] == oz["toplam"] else 5


def main(argv=None):
    _konsol_hazirla()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .gui import calistir
        return calistir()
    if argv[0] == "--gui-test":                  # otomatik arayuz testi: --gui-test GIRIS CIKIS SONUC.json
        from .gui import oz_test
        return oz_test(*argv[1:4])
    if "--siparis" in argv:
        return siparis(argv)
    if "--klasor" in argv:
        return toplu(argv)
    return tekli(argv)


if __name__ == "__main__":
    sys.exit(main())
