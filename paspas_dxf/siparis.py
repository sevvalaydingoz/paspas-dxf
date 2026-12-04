"""Siparis klasoru -> tek DXF (kullanici istegi 04.12.2026).

Bir klasordeki her TIFF bir tasarimdir; adet dosya adindan okunur ("2adet", "3ad", "2 adet"; yoksa 1).
Her tasarim tek dosya donusumundeki butun kurallar ve kapilarla ayri ayri donusturulur; biri bile DXF
uretemezse klasorun DXF'i uretilmez. Birlesik sayfa insan orneklerindeki duzendedir:
- Zemin: ayni zemin rengindeki tasarimlar yan yana tek blok ve tek "zemin ..." etiketi; bir tasarimin
  kopyalari alt alta, ortak kenarla bitisik. Farkli zemin rengi ayri blok (bloklar alt alta).
- Renk gruplari: butun tasarim ve kopyalardaki ayni renk tek grup ve tek etiket. Her tasarim kopyasi kendi
  yerlesimiyle (K22/K23 dahil) bir blok olur; bloklar tek sirada, kisa kenarlari boyunca dizilir.
"""
from __future__ import annotations

import dataclasses
import html
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import __version__
from .bezier import exact_bbox
from .layout import Item, Sheet, _overlap, label_text
from .labels import place_label, space_width

ADET_RE = re.compile(r"(?:^|[\s_\-.])(\d{1,3})\s*[_\-]?\s*ad(?:et)?(?=$|[\s_\-.])", re.IGNORECASE)


def adet_oku(ad):
    """Dosya adindan adet: '..._2adet_...', '..._3ad_...', '... 2 adet'. Bulunmazsa 1."""
    m = ADET_RE.search(Path(ad).stem)
    return int(m.group(1)) if m else 1


def siparis_klasorleri(kok, cikis=None):
    """Dogrudan TIFF iceren her klasor (kok dahil) bir siparistir. Cikti klasoru ve icindekiler atlanir."""
    from .batch import tiff_bul
    kok = Path(kok)
    dosyalar = tiff_bul(kok, alt_klasorler=True)
    if cikis is not None:
        c = Path(cikis).resolve()
        dosyalar = [p for p in dosyalar if c not in p.resolve().parents]
    klas = sorted({p.parent for p in dosyalar}, key=lambda d: str(d.relative_to(kok)).lower())
    return klas


def _yerlesik(g, r):
    out = []
    for i, p in enumerate(g.pieces):
        t = np.asarray(r["trans"][i], float)
        out.append((p, [b + t for b in p.outer], [[b + t for b in hs] for hs in p.holes]))
    return out


def build_order_sheet(tasarimlar, cfg):
    """tasarimlar: [SimpleNamespace(ad, adet, model, nested)] dosya sirasinda. Doner: Sheet (borders dolu)."""
    from .colors import rgb2hex
    em, lgap, ggap = cfg["etiket"]["em_mm"], cfg["etiket"]["mesafe_mm"], cfg["yerlesim"]["grup_araligi_mm"]
    so = cfg.get("siparis") or {}
    kgap = float(so.get("kopya_araligi_mm", 20.0))
    tgap = float(so.get("tasarim_araligi_mm", 520.0))
    clear = space_width(em)
    m0 = tasarimlar[0].model
    sh = Sheet((m0.border_w, m0.border_h))
    # ---- zemin bloklari (zemin rengine gore, dosya sirasinda)
    bloklar = {}
    for t in tasarimlar:
        m = t.model
        zt = label_text(m.zemin_name, rgb2hex(m.zemin_match.rgb) if m.zemin_match else "#??????", cfg, True)
        bloklar.setdefault(zt, []).append(t)
    top = 0.0
    sag = 0.0
    ilk_satir_merkez = None
    for zt, ts in bloklar.items():
        H = max(t.adet * t.model.border_h for t in ts)
        W = sum(t.model.border_w for t in ts) + tgap * (len(ts) - 1)
        loops, lb = place_label(zt, em, W / 2, 0.0)
        if sh.group_boxes:                             # onceki blogun altina: etiket + bosluk kadar asagi
            top = min(b[1] for _, b in sh.group_boxes) - ggap - (lb[3] - lb[1]) - lgap
        x = 0.0
        for t in ts:
            bw, bh = t.model.border_w, t.model.border_h
            ust = top - (H - t.adet * bh) / 2
            for k in range(t.adet):
                y0 = ust - (k + 1) * bh
                sh.borders.append((x, y0, x + bw, y0 + bh))
                d = np.array([x, y0])
                sh.items += [Item("zemin", zt, [b + d for b in segs]) for segs in t.model.zemin_contours]
                if ilk_satir_merkez is None:
                    ilk_satir_merkez = y0 + bh / 2
            x += bw + tgap
        loops, lb = place_label(zt, em, W / 2, top + lgap)
        sh.items += [Item("etiket", zt, lp) for lp in loops]
        sh.group_boxes.append((zt, (0.0, top - H, W, top)))
        sh.label_boxes.append((zt, lb))
        sh.label_texts.append(zt)
        sh.order.append(zt)
        sag = max(sag, W, lb[2])
    # ---- renk gruplari: ayni etiket = tek grup; her tasarim kopyasi bir blok
    renkler = {}
    for di, t in enumerate(tasarimlar):
        for g, r in t.nested:
            txt = label_text(g.name, rgb2hex(g.rgb), cfg)
            yer = _yerlesik(g, r)
            bb = exact_bbox([o for _, o, _ in yer])
            for k in range(t.adet):
                renkler.setdefault(txt, []).append((di, k, yer, bb))
    gruplar = list(renkler.items())
    if cfg["yerlesim"].get("siralama", "alan_azalan") == "alan_azalan":
        gruplar.sort(key=lambda kv: -sum(p.area_mm2 for _, _, yer, _ in kv[1] for p, _, _ in yer))
    prev_right = sag
    for txt, bl in gruplar:
        ws = [b[2] - b[0] for *_, b in bl]
        hs = [b[3] - b[1] for *_, b in bl]
        Wr, Hr = sum(ws) + kgap * (len(bl) - 1), max(hs)
        Wc, Hc = max(ws), sum(hs) + kgap * (len(bl) - 1)
        sira = (max(Wr, Hr), Wr * Hr) <= (max(Wc, Hc), Wc * Hc)
        w, h = (Wr, Hr) if sira else (Wc, Hc)
        konum = []                                     # her blogun sol-alt kosesi (grup yerel)
        c = 0.0
        for bw_, bh_ in zip(ws, hs):
            if sira:
                konum.append((c, (h - bh_) / 2))
                c += bw_ + kgap
            else:
                konum.append(((w - bw_) / 2, h - c - bh_))
                c += bh_ + kgap
        y0 = ilk_satir_merkez - h / 2
        x0 = prev_right + ggap
        for _ in range(50):
            gbox = (x0, y0, x0 + w, y0 + h)
            loops, lbox = place_label(txt, em, x0 + w / 2, y0 + h + lgap)
            need = x0
            for _, b in sh.group_boxes + sh.label_boxes:
                for mine, cl in ((gbox, 0.0), (lbox, clear)):
                    if _overlap(mine, b, cl):
                        need = max(need, x0 + (b[2] + cl - mine[0]))
            if need <= x0 + 1e-9:
                break
            x0 = need
        for (di, k, yer, bb), (lx, ly) in zip(bl, konum):
            d = np.array([x0 + lx - bb[0], y0 + ly - bb[1]])
            for p, o, hs_ in yer:
                pid = (di, k, p.id)
                sh.items.append(Item("parca", txt, [b + d for b in o], pid))
                sh.items += [Item("parca", txt, [b + d for b in hseg], pid) for hseg in hs_]
        sh.items += [Item("etiket", txt, lp) for lp in loops]
        sh.group_boxes.append((txt, gbox))
        sh.label_boxes.append((txt, lbox))
        sh.label_texts.append(txt)
        sh.order.append(txt)
        prev_right = x0 + w
    return sh


def _adet_kapisi(tasarimlar, sheet, cfg):
    from .gates import _g
    from .colors import rgb2hex
    beklenen_sinir = sum(t.adet for t in tasarimlar)
    bek = {}
    for t in tasarimlar:
        for g, _ in t.nested:
            k = label_text(g.name, rgb2hex(g.rgb), cfg)
            bek[k] = bek.get(k, 0) + t.adet * len(g.pieces)
    sayilan = {}
    for it in sheet.items:
        if it.role == "parca":
            sayilan.setdefault(it.group, set()).add(it.piece_id)
    sayilan = {k: len(v) for k, v in sayilan.items()}
    ok = len(sheet.borders) == beklenen_sinir and bek == sayilan
    ozet = ", ".join(f"{os.path.basename(t.ad)} x{t.adet}" for t in tasarimlar)
    return _g("Adet", ok, f"{len(sheet.borders)} zemin ({ozet}); renk gruplarinda parca x adet tam",
              f"zemin {len(sheet.borders)} / beklenen {beklenen_sinir}; parca {sayilan} / beklenen {bek}")


def _kapi_sozlugu(g):
    return dict(ad=g.ad, durum=g.durum, ayrinti=g.ayrinti, engelleyici=g.engelleyici)


def birlesik_donustur(klasor, out_dxf, cfg=None, rapor_html=None, rapor_json=None, progress=print):
    """Klasordeki TIFF'leri tek DXF'te birlestirir. Doner: rapor sozlugu (durum: URETILDI | REDDEDILDI | HATA)."""
    from .batch import siniflandir, tiff_bul
    from .gates import blocking_failures, gate_closed, gate_duplicates, gate_file, gate_gap, gate_overlap, gate_transform
    from .io_scale import InputError
    from .pipeline import convert
    from .settings import load_config
    from .topology import DesignError
    from .dxf_writer import write_dxf
    t0 = time.time()
    cfg = cfg or load_config()
    klasor, out_dxf = Path(klasor), Path(out_dxf)
    rj = Path(rapor_json) if rapor_json else Path(str(out_dxf)[:-4] + ".rapor.json")
    rh = Path(rapor_html) if rapor_html else Path(str(rj)[:-5] + ".html")
    tdir = Path(str(rj)[:-len(".rapor.json")]) if str(rj).endswith(".rapor.json") else rj.with_suffix("")
    tifler = tiff_bul(klasor)
    rap = dict(surum=__version__, giris=str(klasor), cikis=str(out_dxf), durum=None, tasarimlar=[], kapilar=[],
               bekleyenler=[], gruplar=[])
    if out_dxf.exists():
        out_dxf.unlink()
    tasarimlar, hata = [], None
    if not tifler:
        hata = "Klasörde TIFF yok"
    tmpd = Path(tempfile.mkdtemp())
    try:
        for tif in tifler:
            adet = adet_oku(tif.name)
            trj, trh = tdir / (tif.stem + ".rapor.json"), tdir / (tif.stem + ".rapor.html")
            tdir.mkdir(parents=True, exist_ok=True)
            kayit = dict(dosya=tif.name, adet=adet, rapor_html=os.path.relpath(trh, rh.parent), durum=None, aciklama="")
            rap["tasarimlar"].append(kayit)
            progress(f"{tif.name} (adet {adet})...")
            if adet < 1:
                kayit.update(durum="hatali", aciklama="Dosya adındaki adet 0")
                hata = hata or f"{tif.name}: dosya adındaki adet 0"
                continue
            try:
                res = convert(tif, tmpd / (tif.stem + ".dxf"), cfg, report_html=trh, report_json=trj,
                              progress=lambda *_: None)
            except (InputError, DesignError, FileNotFoundError) as e:
                from .batch import _hata_raporu
                _hata_raporu(trj, trh, tif, str(e))
                kayit.update(durum="hatali", aciklama=str(e))
                hata = hata or f"{tif.name}: {e}"
                continue
            trap = json.loads(trj.read_text(encoding="utf-8"))
            sinif, ack = siniflandir(trap)
            kayit.update(durum=sinif, aciklama=ack)
            rap["bekleyenler"] += [dict(b, konu=f"{tif.name}: {b.get('konu', '')}") for b in trap.get("bekleyenler") or []]
            tasarimlar.append(SimpleNamespace(ad=tif.name, adet=adet, model=res["model"], nested=res["nested"],
                                              durum=res["durum"], kapilar=res["gates"]))
            del res
        if hata:
            rap.update(durum="HATA", hata=hata)
        elif any(t.durum != "URETILDI" for t in tasarimlar):
            rap["durum"] = "REDDEDILDI"
            for t in tasarimlar:
                rap["kapilar"] += [dict(_kapi_sozlugu(g), ayrinti=f"{t.ad}: {g.ayrinti}") for g in blocking_failures(t.kapilar)]
        else:
            progress("birlestirme...")
            sheet = build_order_sheet(tasarimlar, cfg)
            tmp = tmpd / "birlesik.dxf"
            write_dxf(sheet, tmp, cfg)
            pseudo = SimpleNamespace(groups=[SimpleNamespace(pieces=[dataclasses.replace(p, id=(di, k, p.id))
                                                                     for di, t in enumerate(tasarimlar)
                                                                     for g, _ in t.nested for p in g.pieces
                                                                     for k in range(t.adet)])])
            kap = [_adet_kapisi(tasarimlar, sheet, cfg), gate_transform(pseudo, sheet), gate_gap(sheet, cfg),
                   gate_overlap(sheet), gate_duplicates(sheet), gate_closed(sheet),
                   gate_file(tmp, cfg, n_sinir=len(sheet.borders))]
            uyari = {}                                   # tasarim uyarilari ada gore birlestirilir
            for t in tasarimlar:
                for g in t.kapilar:
                    if g.durum == "UYARI":
                        uyari.setdefault(g.ad, []).append(f"{t.ad}: {g.ayrinti}")
            rap["kapilar"] = [_kapi_sozlugu(g) for g in kap] + [
                dict(ad=a, durum="UYARI", ayrinti=" | ".join(v), engelleyici=False) for a, v in uyari.items()]
            if blocking_failures(kap):
                rap["durum"] = "REDDEDILDI"
            else:
                out_dxf.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), out_dxf)
                rap["durum"] = "URETILDI"
            say = {}
            for it in sheet.items:
                if it.role == "parca":
                    say.setdefault(it.group, set()).add(it.piece_id)
            rap["gruplar"] = [dict(ad=k, parca=len(v)) for k, v in say.items()]
            rap["zemin"] = [dict(ad=n, kutu=[round(v, 1) for v in b]) for n, b in sheet.group_boxes if n.startswith("zemin")]
            rap["sinir_sayisi"] = len(sheet.borders)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    rap["sure_sn"] = round(time.time() - t0, 1)
    rj.parent.mkdir(parents=True, exist_ok=True)
    rj.write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
    _html_yaz(rap, rh)
    return rap


def _html_yaz(rap, rh):
    from .batch import DURUM_ADI
    e = html.escape
    sat = "".join(f"<tr><td>{e(t['dosya'])}</td><td>{t['adet']}</td><td>{e(DURUM_ADI.get(t['durum'], str(t['durum'])))}</td>"
                  f"<td><a href='{e(Path(t['rapor_html']).as_posix())}'>rapor</a></td><td>{e(t['aciklama'])}</td></tr>"
                  for t in rap["tasarimlar"])
    kap = "".join(f"<tr><td>{e(g['ad'])}</td><td>{e(g['durum'])}</td><td>{e(g['ayrinti'])}</td></tr>" for g in rap["kapilar"])
    grp = "".join(f"<tr><td>{e(g['ad'])}</td><td>{g['parca']}</td></tr>" for g in rap.get("gruplar", []))
    durum = {"URETILDI": "DXF üretildi", "REDDEDILDI": "DXF üretilmedi", "HATA": "Hata: DXF üretilmedi"}.get(rap["durum"], rap["durum"])
    doc = ("<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>Sipariş raporu</title><style>"
           "body{font-family:system-ui,sans-serif;margin:24px;color:#222}table{border-collapse:collapse;font-size:13px;margin-bottom:18px}"
           "td,th{border:1px solid #ccc;padding:4px 8px;text-align:left;vertical-align:top}th{background:#f3f3f3}</style></head><body>"
           f"<h1>Sipariş: {e(Path(rap['giris']).name)}</h1><p>sürüm {rap['surum']} · {e(durum)}"
           + (f" · {e(rap['hata'])}" if rap.get("hata") else "") + f" · {rap.get('sinir_sayisi', 0)} zemin · süre {rap['sure_sn']} sn</p>"
           "<h2>Tasarımlar</h2><table><tr><th>Dosya</th><th>Adet</th><th>Durum</th><th>Kalite raporu</th><th>Açıklama</th></tr>"
           f"{sat}</table>"
           + (f"<h2>Renk grupları</h2><table><tr><th>Grup</th><th>Parça (adet dahil)</th></tr>{grp}</table>" if grp else "")
           + (f"<h2>Doğrulama</h2><table><tr><th>Kapı</th><th>Durum</th><th>Ayrıntı</th></tr>{kap}</table>" if kap else "")
           + "</body></html>")
    rh.parent.mkdir(parents=True, exist_ok=True)
    rh.write_text(doc, encoding="utf-8")
