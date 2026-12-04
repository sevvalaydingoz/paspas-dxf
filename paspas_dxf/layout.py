"""Adim 8: sayfa yerlesimi (R26-R29, K8 varsayilanlari).
Tek sira: solda sinir + zemin, sagda renk gruplari (alan azalan), gruplar arasi yatay bosluk grup_araligi_mm,
gruplar zemin merkezine dikey hizali, etiket grubun grup_ustu + mesafe_mm uzerinde ve ortali. Hicbir kutu cakismaz."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bezier import exact_bbox
from .labels import place_label, space_width, tr_lower


@dataclass
class Item:
    role: str          # "zemin" | "parca" | "etiket"
    group: str         # zemin icin model.zemin_name, parca/etiket icin grup adi
    segs: list         # kapali halka: kubik Bezier segmentleri (mm)
    piece_id: int | None = None


@dataclass
class Sheet:
    border: tuple                       # (w, h): sinir dikdortgeni (0,0)-(w,h)
    items: list = field(default_factory=list)
    group_boxes: list = field(default_factory=list)   # (ad, (x0,y0,x1,y1)) zemin dahil (ilk eleman = sinir)
    label_boxes: list = field(default_factory=list)   # (ad, (x0,y0,x1,y1))
    label_texts: list = field(default_factory=list)
    order: list = field(default_factory=list)         # grup adlari soldan saga
    borders: list = field(default_factory=list)       # (x0,y0,x1,y1) siparis (birlesik) sayfasinda; bossa tek sinir


def label_text(name, rgb_hex, cfg, zemin=False):
    """Katalog adi; ad yoksa (Belirsiz, K6) adi uydurmak yerine renk kodu yazilir ve dogrulamada isaretlenir."""
    t = name if name else (("zemin " if zemin else "") + rgb_hex.lower())
    return tr_lower(t) if cfg["etiket"].get("kucuk_harf", True) else t


def _overlap(a, b, c=0.0):
    return a[0] < b[2] + c and b[0] < a[2] + c and a[1] < b[3] + c and b[1] < a[3] + c


def build_sheet(model, nested, cfg):
    """model: topology.Model; nested: [(Group, nest_group sonucu)] model.groups sirasinda."""
    from .colors import rgb2hex
    em = cfg["etiket"]["em_mm"]
    lgap = cfg["etiket"]["mesafe_mm"]
    ggap = cfg["yerlesim"]["grup_araligi_mm"]
    clear = space_width(em)            # etiketler arasi en az bir bosluk karakteri
    bw, bh = model.border_w, model.border_h
    sh = Sheet((bw, bh))
    zc = bh / 2
    for segs in model.zemin_contours:
        sh.items.append(Item("zemin", model.zemin_name or "zemin", segs))
    zt = label_text(model.zemin_name, rgb2hex(model.zemin_match.rgb) if model.zemin_match else "#??????", cfg, True)
    loops, lb = place_label(zt, em, bw / 2, bh + lgap)
    sh.items += [Item("etiket", zt, lp) for lp in loops]
    sh.group_boxes.append(("zemin", (0.0, 0.0, bw, bh)))
    sh.label_boxes.append((zt, lb))
    sh.label_texts.append(zt)
    sh.order.append("zemin")
    groups = list(nested)
    if cfg["yerlesim"].get("siralama", "alan_azalan") == "alan_azalan":
        groups.sort(key=lambda gr: -sum(p.area_mm2 for p in gr[0].pieces))
    prev_right = bw
    for g, res in groups:
        # nest otelemesi uygulanmis parcalar; tam Bezier kutusu (yaklasik cokgen kutusu yerine)
        placed = []
        for i, p in enumerate(g.pieces):
            t = np.asarray(res["trans"][i], float)
            placed.append((p, [b + t for b in p.outer], [[b + t for b in hs] for hs in p.holes]))
        ex0, ey0, ex1, ey1 = exact_bbox([o for _, o, _ in placed])
        w, h = ex1 - ex0, ey1 - ey0
        txt = label_text(g.name, rgb2hex(g.rgb), cfg)
        y0 = zc - h / 2
        x0 = prev_right + ggap
        # etiketler dahil cakisma kalmayana kadar saga kaydir
        for _ in range(50):
            gbox = (x0, y0, x0 + w, y0 + h)
            loops, lbox = place_label(txt, em, x0 + w / 2, y0 + h + lgap)
            need = x0
            for _, b in sh.group_boxes + sh.label_boxes:
                for mine, c in ((gbox, 0.0), (lbox, clear)):
                    if _overlap(mine, b, c):
                        need = max(need, x0 + (b[2] + c - mine[0]))
            if need <= x0 + 1e-9:
                break
            x0 = need
        d = np.array([x0 - ex0, y0 - ey0])
        for p, o, hs in placed:
            sh.items.append(Item("parca", g.name or txt, [b + d for b in o], p.id))
            sh.items += [Item("parca", g.name or txt, [b + d for b in hseg], p.id) for hseg in hs]
        sh.items += [Item("etiket", txt, lp) for lp in loops]
        sh.group_boxes.append((txt, gbox))
        sh.label_boxes.append((txt, lbox))
        sh.label_texts.append(txt)
        sh.order.append(txt)
        prev_right = x0 + w
    return sh
