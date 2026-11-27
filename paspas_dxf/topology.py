"""Adim 6: parcalar, zemin grubu ve renk gruplari (R13-R15, K4, K9)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bezier import flatten
from .colors import match_catalog, rgb2hex
from .vectorize import loop_segments


class DesignError(Exception):
    """Tasarim referanslarda gorulmeyen bir durum iceriyor; sistem durur ve raporlar."""


@dataclass
class Piece:
    id: int
    color: int
    region: int
    outer: list                # Bezier segmentleri, mm, y yukari, CCW
    holes: list                # her delik icin segment listesi (CW)
    area_mm2: float
    bbox: tuple                # mm
    pending: str | None = None # karar bekliyorsa aciklama


@dataclass
class Group:
    color: int
    rgb: tuple
    name: str | None
    match: object
    pieces: list = field(default_factory=list)


@dataclass
class Warnings:
    specks: list = field(default_factory=list)       # cok kucuk parcalar / adalar
    narrow_gaps: list = field(default_factory=list)  # ayni renkli parcalar arasi dar ara
    thin_pieces: list = field(default_factory=list)  # en kalin yeri ince_parca_mm'den ince parcalar


@dataclass
class Model:
    border_w: float
    border_h: float
    zemin_name: str | None
    zemin_match: object
    zemin_contours: list       # her biri segment listesi (mm)
    groups: list
    pending_pieces: list
    background: int
    warnings: Warnings = None


def _to_mm(segs, sc):
    return [sc.px_to_mm(b) for b in segs]


def _area_bbox(segs):
    P = flatten(segs, 0.05)
    x, y = P[:, 0], P[:, 1]
    a = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return a, (x.min(), y.min(), x.max(), y.max())


def _pending_for(info, pending):
    return [p for p in pending if p.get("tiff_sha256") == info.sha256]


def build_model(vec, sep, sc, info, catalog, cfg, pending=()) -> Model:
    bg = sep.background
    frame_chains = {ci for ci, c in enumerate(vec.chains) if vec.outside in (c.left, c.right)}
    # cerceveye degen (zemin disi) bolge: referanslarda yok -> dur
    for r in vec.regions:
        if r.touches_frame and r.label != bg:
            raise DesignError(f"Tasarim paspas kenarina degiyor (renk {rgb2hex(sep.colors[r.label].rgb)}, "
                              f"bolge px {r.bbox}); referanslarda boyle bir ornek yok (K7)")
    # bekleyen kararlar (K9): orn. 10'daki DES harfleri
    pend = _pending_for(info, pending)
    groups = {}
    pending_pieces = []
    pid = 0
    for r in vec.regions:
        if r.label == bg:
            continue
        outs = [vec.loops[i] for i in r.loops if vec.loops[i].is_outer]
        holes = [vec.loops[i] for i in r.loops if not vec.loops[i].is_outer]
        outer = _to_mm(loop_segments(vec, outs[0]), sc)
        hs = [_to_mm(loop_segments(vec, h), sc) for h in holes]
        a, bb = _area_bbox(outer)
        for h in hs:
            a += _area_bbox(h)[0]          # delik alanlari negatif
        p = Piece(pid, r.label, r.id, outer, hs, a, bb)
        pid += 1
        rx0, ry0, rw, rh = r.bbox
        for pd in pend:
            x0, y0, x1, y1 = pd["bolge_px"]
            inside = rx0 >= x0 and ry0 >= y0 and rx0 + rw <= x1 and ry0 + rh <= y1
            if inside and pd.get("renk") in (None, rgb2hex(sep.colors[r.label].rgb)):
                p.pending = pd["konu"]
        if p.pending:
            pending_pieces.append(p)
            continue
        if r.label not in groups:
            m = match_catalog(sep.colors[r.label].rgb, catalog, cfg)
            groups[r.label] = Group(r.label, sep.colors[r.label].rgb, m.name, m)
        groups[r.label].pieces.append(p)
    # zemin: zemin rengindeki tum bolgelerin donguleri (cerceve dongusu haric) -> K4.
    # K9: bekleyen parcalar (orn. DES) uretilmez; cevrelerindeki yuvalar referans 10'daki gibi korunur.
    zemin = []
    for r in vec.regions:
        if r.label != bg:
            continue
        for li in r.loops:
            lp = vec.loops[li]
            if any(ci in frame_chains for ci, _ in lp.items):
                continue
            zemin.append(_to_mm(loop_segments(vec, lp), sc))
    zm = match_catalog(sep.colors[bg].rgb, catalog, cfg)
    zname = f"zemin {zm.name}" if zm.name else None
    model = Model(sc.border_w, sc.border_h, zname, zm, zemin, list(groups.values()), pending_pieces, bg)
    model.warnings = _warnings(model, vec, sep, sc, cfg)
    return model


def piece_max_thickness(p):
    """Parcanin en kalin yeri (en buyuk ic teget daire capi), cikti mm."""
    import shapely
    from shapely.geometry import Polygon
    ext = flatten(p.outer, 0.05)
    holes = [flatten(h, 0.05) for h in p.holes]
    pg = Polygon(ext, holes)
    if not pg.is_valid:
        pg = pg.buffer(0)
    if pg.is_empty:
        return 0.0
    return 2 * shapely.maximum_inscribed_circle(pg, 0.01).length


def _poly(segs):
    from shapely.geometry import Polygon
    P = flatten(segs, 0.05)
    pg = Polygon(P)
    return pg if pg.is_valid else pg.buffer(0)


def _warnings(model, vec, sep, sc, cfg):
    from shapely.strtree import STRtree
    w = Warnings()
    lim = cfg["uyari"]["kucuk_leke_mm2"]
    mm2 = (sc.px_mm * sc.s) ** 2
    for r in vec.regions:
        if r.touches_frame:
            continue
        a = r.area_px * mm2
        if a < lim:
            w.specks.append(dict(color=rgb2hex(sep.colors[r.label].rgb), zemin=r.label == model.background,
                                 bbox_px=r.bbox, area_mm2=round(a, 2)))
    tl = cfg["uyari"]["ince_parca_mm"] * sc.s
    for g in model.groups:
        for p in g.pieces:
            if p.area_mm2 < lim:
                continue                      # leke olarak zaten listelendi
            t = piece_max_thickness(p)
            if t < tl:
                w.thin_pieces.append(dict(group=g.name, piece=p.id, thickness_mm=round(t, 2), area_mm2=round(p.area_mm2, 1)))
    gap = cfg["uyari"]["dar_ara_mm"]
    for g in model.groups:
        polys = [_poly(p.outer) for p in g.pieces]
        if len(polys) < 2:
            continue
        tree = STRtree(polys)
        seen = set()
        for i, pg in enumerate(polys):
            for j in tree.query(pg.buffer(gap)):
                if j <= i or (i, j) in seen:
                    continue
                d = pg.distance(polys[j])
                if d < gap:
                    seen.add((i, j))
                    w.narrow_gaps.append(dict(group=g.name, a=g.pieces[i].id, b=g.pieces[j].id, gap_mm=round(d, 3)))
    return w
