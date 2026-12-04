"""Toplu TIFF -> DXF donusturme.

- Klasordeki tum desteklenen TIFF dosyalari (.tif, .tiff; buyuk/kucuk harf farketmez) bulunur.
- Her dosya AYRI BIR SURECTE islenir: bir dosya hata verse ya da cokse bile digerleri islenmeye devam eder.
- DXF'ler cikis klasorune, orijinal dosya adlari korunarak yazilir; her dosya icin kalite kontrol raporu
  (raporlar/<ad>.rapor.html + .json) ve sonunda toplu rapor (toplu_rapor.html + .json) olusur.
- Siniflar: basarili (DXF uretildi), onay_bekliyor (karar gereken durum), hatali (girdi/tasarim hatasi ya da cokme).
"""
from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

DESTEKLENEN = (".tif", ".tiff")
BASARILI, HATALI, ONAY = "basarili", "hatali", "onay_bekliyor"
DURUM_ADI = {BASARILI: "Başarılı", HATALI: "Hatalı", ONAY: "Onay bekliyor"}
# karar/onay gerektiren kapilar (K2/K10 orta cizgi onayi; K6 katalogda olmayan renk yalniz belirsiz_renkte_uret: false iken)
ONAY_KAPILARI = {"Detay kaybi", "Renk adi"}
VARSAYILAN_ZAMAN_ASIMI = 30 * 60


@dataclass
class DosyaSonucu:
    dosya: str
    goreli: str
    durum: str
    aciklama: str
    sure_sn: float
    dxf: str | None = None
    rapor_html: str | None = None
    rapor_json: str | None = None
    uyarilar: list = field(default_factory=list)


def tiff_bul(klasor, alt_klasorler=False):
    """Klasordeki desteklenen TIFF dosyalari (isme gore sirali). Gecici/gizli dosyalar atlanir."""
    k = Path(klasor)
    if not k.is_dir():
        raise NotADirectoryError(f"Klasör bulunamadı: {k}")
    it = k.rglob("*") if alt_klasorler else k.iterdir()
    out = [p for p in it if p.is_file() and p.suffix.lower() in DESTEKLENEN
           and not p.name.startswith(("~$", "._", "."))]
    return sorted(out, key=lambda p: str(p.relative_to(k)).lower())


def _cikis_yollari(tif, giris_klasoru, cikis_klasoru):
    rel = Path(tif).relative_to(giris_klasoru) if giris_klasoru else Path(Path(tif).name)
    if Path(tif).is_dir():                             # siparis klasoru: klasor adiyla tek DXF
        rel = Path(Path(tif).name if rel == Path(".") else rel)
        rap = Path(cikis_klasoru) / "raporlar" / rel
        return Path(cikis_klasoru) / (str(rel) + ".dxf"), Path(str(rap) + ".rapor.html"), Path(str(rap) + ".rapor.json")
    dxf = Path(cikis_klasoru) / rel.with_suffix(".dxf")
    rap = Path(cikis_klasoru) / "raporlar" / rel.parent / rel.stem
    return dxf, Path(str(rap) + ".rapor.html"), Path(str(rap) + ".rapor.json")


def _komut(tif, dxf, rhtml, rjson, ayar=None, referans=None):
    if getattr(sys, "frozen", False):            # paketlenmis exe: kendini komut satiri kipinde cagirir
        base = [sys.executable]
    else:
        base = [sys.executable, "-m", "paspas_dxf"]
    cmd = base + (["--siparis"] if Path(tif).is_dir() else []) + [str(tif), str(dxf), "--rapor", str(rhtml),
                                                                    "--json", str(rjson), "--sessiz"]
    if ayar:
        cmd += ["--ayar", str(ayar)]
    if referans:
        cmd += ["--referans", str(referans)]
    return cmd


def siniflandir(rapor):
    """Dosya raporundan (JSON) sinif ve kisa aciklama."""
    if rapor.get("durum") == "HATA":
        return HATALI, rapor.get("hata", "hata")
    kapilar = rapor.get("kapilar", [])
    kalan = [g for g in kapilar if g.get("engelleyici") and g.get("durum") == "KALDI"]
    uyari = [g["ad"] for g in kapilar if g.get("durum") == "UYARI"]
    bekleyen = rapor.get("bekleyenler") or []
    if rapor.get("durum") == "URETILDI":
        if bekleyen:
            konular = sorted({b.get("konu", "") for b in bekleyen})
            return ONAY, f"DXF üretildi; {len(bekleyen)} parça karar bekliyor ve üretilmedi: {'; '.join(konular)}"
        renk = [g for g in kapilar if g.get("ad") == "Renk adi" and g.get("durum") == "UYARI"]
        return BASARILI, ("DXF üretildi" + (f" (uyarı: {', '.join(uyari)})" if uyari else "")
                          + (f"; {renk[0]['ayrinti']}" if renk else ""))
    if kalan and all(g["ad"] in ONAY_KAPILARI for g in kalan):
        return ONAY, "Onay gerekli, DXF üretilmedi: " + " | ".join(f"{g['ad']}: {g['ayrinti']}" for g in kalan)
    if kalan:
        return HATALI, "Doğrulama kapısı kaldı, DXF üretilmedi: " + " | ".join(f"{g['ad']}: {g['ayrinti']}" for g in kalan)
    return HATALI, f"Beklenmeyen durum: {rapor.get('durum')}"


def _hata_raporu(rjson, rhtml, tif, mesaj, ayrinti=""):
    rjson.parent.mkdir(parents=True, exist_ok=True)
    rap = dict(durum="HATA", giris=str(tif), hata=mesaj, ayrinti=ayrinti[-4000:])
    rjson.write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
    rhtml.write_text("<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>Hata raporu</title></head>"
                     f"<body style='font-family:sans-serif'><h1>Dönüşüm hatası</h1><p><b>Dosya:</b> {html.escape(str(tif))}</p>"
                     f"<p><b>Hata:</b> {html.escape(mesaj)}</p><pre>{html.escape(ayrinti[-4000:])}</pre></body></html>",
                     encoding="utf-8")


def tek_dosya_isle(tif, dxf, rhtml, rjson, ayar=None, referans=None, zaman_asimi=VARSAYILAN_ZAMAN_ASIMI,
                   surec_al=None):
    """Bir TIFF'i ayri bir surecte donusturur. Hicbir kosulda istisna firlatmaz; DosyaSonucu doner."""
    t0 = time.time()
    tif, dxf, rhtml, rjson = Path(tif), Path(dxf), Path(rhtml), Path(rjson)
    dxf.parent.mkdir(parents=True, exist_ok=True)
    rjson.parent.mkdir(parents=True, exist_ok=True)
    for p in (rjson, rhtml):
        if p.exists():
            p.unlink()
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if not getattr(sys, "frozen", False):            # kaynak koddan calisirken paket her calisma klasorunden bulunsun
        env = os.environ.copy()
        kok = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = kok + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        kw["env"] = env
    try:
        pr = subprocess.Popen(_komut(tif, dxf, rhtml, rjson, ayar, referans), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                              errors="replace", **kw)
        if surec_al:
            surec_al(pr)
        try:
            out, err = pr.communicate(timeout=zaman_asimi)
        except subprocess.TimeoutExpired:
            pr.kill()
            out, err = pr.communicate()
            _hata_raporu(rjson, rhtml, tif, f"Zaman aşımı ({zaman_asimi} sn)", err or "")
        rc = pr.returncode
    except Exception as e:                               # surec baslatilamadi
        rc, err = -1, repr(e)
    sure = time.time() - t0
    if not rjson.exists():                               # cokme: rapor yazilamadi
        _hata_raporu(rjson, rhtml, tif, f"İşlem beklenmedik şekilde sonlandı (çıkış kodu {rc})", err or "")
    try:
        rapor = json.loads(rjson.read_text(encoding="utf-8"))
    except Exception as e:
        _hata_raporu(rjson, rhtml, tif, f"Rapor okunamadı: {e!r}", err or "")
        rapor = json.loads(rjson.read_text(encoding="utf-8"))
    durum, aciklama = siniflandir(rapor)
    uy = [g["ad"] for g in rapor.get("kapilar", []) if g.get("durum") == "UYARI"]
    return DosyaSonucu(dosya=str(tif), goreli=tif.name, durum=durum, aciklama=aciklama, sure_sn=round(sure, 1),
                       dxf=str(dxf) if dxf.exists() and rapor.get("durum") == "URETILDI" else None,
                       rapor_html=str(rhtml) if rhtml.exists() else None, rapor_json=str(rjson), uyarilar=uy)


def toplu_donustur(giris_klasoru, cikis_klasoru=None, ayar=None, alt_klasorler=False, ilerleme=None,
                   durdur=None, surec_al=None, zaman_asimi=VARSAYILAN_ZAMAN_ASIMI, birlestir=False):
    """Klasordeki tum TIFF'leri sirayla, birbirinden bagimsiz donusturur.
    birlestir: TIFF iceren her klasor (alt klasorler dahil) bir siparistir ve tek DXF olur (siparis.py).
    ilerleme(olay, i, n, veri): olay "basla" (veri=dosya yolu) | "bitti" (veri=DosyaSonucu).
    durdur(): True donerse yeni dosyaya gecilmez. Doner: ozet sozlugu (toplu_rapor.json icerigi)."""
    giris = Path(giris_klasoru)
    dosyalar = tiff_bul(giris, alt_klasorler)          # once giris klasoru denetlenir
    cikis = Path(cikis_klasoru) if cikis_klasoru else giris / "DXF_cikti"
    cikis.mkdir(parents=True, exist_ok=True)
    if alt_klasorler:                                  # cikti klasoru giris icindeyse kendi ciktilarini taramasin
        dosyalar = [p for p in dosyalar if cikis.resolve() not in p.resolve().parents]
    if birlestir:
        from .siparis import siparis_klasorleri
        dosyalar = siparis_klasorleri(giris, cikis)
    t0 = time.time()
    sonuclar = []
    for i, tif in enumerate(dosyalar):
        if durdur and durdur():
            break
        if ilerleme:
            ilerleme("basla", i, len(dosyalar), str(tif))
        dxf, rh, rj = _cikis_yollari(tif, giris, cikis)
        s = tek_dosya_isle(tif, dxf, rh, rj, ayar=ayar, zaman_asimi=zaman_asimi, surec_al=surec_al)
        s.goreli = str(tif.relative_to(giris)) if tif != giris else giris.name
        sonuclar.append(s)
        if ilerleme:
            ilerleme("bitti", i, len(dosyalar), s)
    ozet = dict(
        tarih=datetime.now().strftime("%Y-%m-%d %H:%M"), giris_klasoru=str(giris), cikis_klasoru=str(cikis),
        toplam=len(dosyalar), islenen=len(sonuclar),
        basarili=sum(s.durum == BASARILI for s in sonuclar), hatali=sum(s.durum == HATALI for s in sonuclar),
        onay_bekliyor=sum(s.durum == ONAY for s in sonuclar), durduruldu=len(sonuclar) < len(dosyalar),
        sure_sn=round(time.time() - t0, 1), dosyalar=[asdict(s) for s in sonuclar])
    _toplu_rapor_yaz(ozet, cikis)
    return ozet


def _toplu_rapor_yaz(ozet, cikis):
    from . import __version__
    ozet["surum"] = __version__
    (cikis / "toplu_rapor.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    renk = {BASARILI: "#176f2c", HATALI: "#b42318", ONAY: "#9a6700"}
    satirlar = []
    for s in ozet["dosyalar"]:
        link = ""
        if s.get("rapor_html"):
            link = f"<a href='{html.escape(Path(os.path.relpath(s['rapor_html'], cikis)).as_posix())}'>rapor</a>"
        dxf = html.escape(Path(os.path.relpath(s["dxf"], cikis)).as_posix()) if s.get("dxf") else "—"
        satirlar.append(f"<tr><td>{html.escape(s['goreli'])}</td><td style='color:{renk[s['durum']]};font-weight:600'>"
                        f"{DURUM_ADI[s['durum']]}</td><td>{s['sure_sn']}</td><td>{dxf}</td><td>{link}</td>"
                        f"<td>{html.escape(s['aciklama'])}</td></tr>")
    durdu = "<p><b>Not:</b> İşlem kullanıcı tarafından durduruldu.</p>" if ozet["durduruldu"] else ""
    doc = ("<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>Toplu dönüşüm raporu</title><style>"
           "body{font-family:system-ui,sans-serif;margin:24px;color:#222}table{border-collapse:collapse;font-size:13px}"
           "td,th{border:1px solid #ccc;padding:4px 8px;text-align:left;vertical-align:top}th{background:#f3f3f3}"
           ".k{display:inline-block;margin-right:18px;font-size:15px}</style></head><body>"
           f"<h1>Toplu dönüşüm raporu</h1><p>{html.escape(ozet['tarih'])} · sürüm {ozet['surum']} · "
           f"giriş: {html.escape(ozet['giris_klasoru'])} · süre {ozet['sure_sn']} sn</p>"
           f"<p><span class='k'>Toplam: <b>{ozet['toplam']}</b></span><span class='k' style='color:#176f2c'>Başarılı: "
           f"<b>{ozet['basarili']}</b></span><span class='k' style='color:#b42318'>Hatalı: <b>{ozet['hatali']}</b></span>"
           f"<span class='k' style='color:#9a6700'>Onay bekleyen: <b>{ozet['onay_bekliyor']}</b></span></p>{durdu}"
           "<table><thead><tr><th>Dosya</th><th>Durum</th><th>Süre (sn)</th><th>DXF</th><th>Kalite raporu</th>"
           f"<th>Açıklama</th></tr></thead><tbody>{''.join(satirlar)}</tbody></table></body></html>")
    (cikis / "toplu_rapor.html").write_text(doc, encoding="utf-8")
