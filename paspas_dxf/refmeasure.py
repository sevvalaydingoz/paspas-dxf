"""Referans DXF olcum araci.

Rapordaki (Bolum 2-8, 13) tum referans olcumlerini dosyalardan yeniden uretir.
Referans degerleri hicbir yerde elle girilmez; testler ve karsilastirma raporu
degerlerini bu modulden okur.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import ezdxf
import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree


@dataclass
class Contour:
    kind: str            # SPLINE | LWPOLYLINE
    color: int
    lineweight: int
    pts: np.ndarray
    bb: tuple
    closed: bool
    poly: Polygon = field(repr=False, default=None)


def _flatten(e, tol=0.05):
    if e.dxftype() == "SPLINE":
        return np.array([(p.x, p.y) for p in e.construction_tool().flattening(tol)])
    return np.array(list(e.get_points("xy")))


def load_contours(path, tol=0.05):
    doc = ezdxf.readfile(path)
    out = []
    for e in doc.modelspace():
        if e.dxftype() not in ("SPLINE", "LWPOLYLINE"):
            continue
        pts = _flatten(e, tol)
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        bb = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        closed = bool(np.hypot(*(pts[0] - pts[-1])) < 1e-3)
        out.append(Contour(e.dxftype(), e.dxf.get("color", 256), e.dxf.get("lineweight", -1), pts, bb, closed, poly))
    return doc, out


def _cluster(boxes, pad):
    n = len(boxes)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(n):
        a = boxes[i]
        for j in range(i + 1, n):
            b = boxes[j]
            if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                par[f(i)] = f(j)
    g = collections.defaultdict(list)
    for i in range(n):
        g[f(i)].append(i)
    return list(g.values())


def ubb(bbs):
    a = np.array(bbs)
    return (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())


def build_pieces(contours):
    """Kapali konturlardan parca (dis kontur + delikler) hiyerarsisi."""
    polys = [c.poly for c in contours]
    n = len(polys)
    depth = [0] * n
    parent = [None] * n
    for i in range(n):
        if polys[i].is_empty:            # dejenere (sifir alanli) kontur: kutu merkezi
            b = contours[i].bb
            rp = Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        else:
            rp = polys[i].representative_point()
        cont = [j for j in range(n) if j != i and polys[j].area > polys[i].area and polys[j].contains(rp)]
        depth[i] = len(cont)
        if cont:
            parent[i] = min(cont, key=lambda j: polys[j].area)
    pieces = []
    for i in range(n):
        if depth[i] % 2 == 0:
            holes = [j for j in range(n) if parent[j] == i and depth[j] == depth[i] + 1]
            p = polys[i]
            for j in holes:
                p = p.difference(polys[j])
            pieces.append(dict(outer=i, holes=holes, poly=p, opoly=polys[i], depth=depth[i]))
    return depth, pieces


def split_groups(contours):
    border = [c for c in contours if c.kind == "LWPOLYLINE"][0]
    bx = box(*border.bb)
    # referanslarda etiket: ACI 250; bizim ciktida (K5: hepsi siyah) etiket: lineweight -1 (ByLayer), geometri 9
    labels = [c for c in contours if c.kind == "SPLINE" and (c.color == 250 or c.lineweight == -1)]
    lid = {id(c) for c in labels}
    geo = [c for c in contours if c.kind == "SPLINE" and id(c) not in lid]
    zem = [g for g in geo if bx.contains(box(*g.bb))]
    rest = [g for g in geo if not bx.contains(box(*g.bb))]
    cl = _cluster([g.bb for g in rest], 40)
    cl = sorted(cl, key=lambda c: ubb([rest[i].bb for i in c])[0])
    groups = [[rest[i] for i in c] for c in cl]
    return border, zem, groups, labels


def _feat(c):
    p = c.poly
    b = c.bb
    if p is None or p.is_empty:          # dejenere kirinti konturu
        return dict(area=1e-12, per=max(2 * ((b[2] - b[0]) + (b[3] - b[1])), 1e-9), w=b[2] - b[0], h=b[3] - b[1], cx=(b[0] + b[2]) / 2, cy=(b[1] + b[3]) / 2)
    return dict(area=p.area, per=p.length, w=b[2] - b[0], h=b[3] - b[1], cx=p.centroid.x, cy=p.centroid.y)


def measure_reference(path):
    """Tek bir referans DXF icin olcum sozlugu."""
    doc, cs = load_contours(path)
    msp = doc.modelspace()
    hdr = doc.header
    border, zem, groups, labels = split_groups(cs)
    types = collections.Counter(e.dxftype() for e in msp)
    res = dict(
        version=doc.dxfversion,
        insunits=hdr.get("$INSUNITS"),
        codepage=hdr.get("$DWGCODEPAGE"),
        layers_used=sorted({e.dxf.layer for e in msp}),
        entity_types=dict(types),
        n_image=types.get("IMAGE", 0),
        n_group=len(list(doc.groups)),
        border_w=border.bb[2] - border.bb[0],
        border_h=border.bb[3] - border.bb[1],
        border_lineweight=border.lineweight,
        all_closed=all(c.closed for c in cs),
        n_spline=types.get("SPLINE", 0),
        n_label_splines=len(labels),
        n_zemin_contours=len(zem),
        groups=[],
    )
    # gruplar ve parcalar
    Zf = [_feat(c) for c in zem]
    allg = [("Z", zem)] + [(f"G{i+1}", g) for i, g in enumerate(groups)]
    F = {name: [_feat(c) for c in g] for name, g in allg}
    total_matched = 0
    zero_offset = 0
    for gi, g in enumerate(groups):
        depth, pieces = build_pieces(g)
        gb = ubb([c.bb for c in g])
        # komsu bosluklari
        allp = [p["poly"] for p in pieces]
        tree = STRtree(allp)
        dists = []
        for i, p in enumerate(allp):
            best = 1e9
            for j in tree.query(p.buffer(30)):
                if j != i:
                    best = min(best, p.distance(allp[j]))
            if best < 1e9:
                dists.append(best)
        # yuva eslesmesi (oteleme + ofset)
        matched = 0
        offsets = []
        rotated = 0
        name = f"G{gi+1}"
        for p in pieces:
            f = F[name][p["outer"]]
            best = None
            for oname, _ in allg:
                if oname == name:
                    continue
                for h in F[oname]:
                    if abs(h["area"] - f["area"]) / f["area"] < 0.03 and abs(h["w"] - f["w"]) < 1.5 and abs(h["h"] - f["h"]) < 1.5:
                        sc = abs(h["area"] - f["area"]) / f["area"] + abs(h["w"] - f["w"]) / 50
                        if best is None or sc < best[0]:
                            best = (sc, h)
            if best:
                matched += 1
                offsets.append((best[1]["area"] - f["area"]) / f["per"])
            else:
                for oname, _ in allg:
                    if oname == name:
                        continue
                    if any(abs(h["area"] - f["area"]) / f["area"] < 0.03 and abs(h["w"] - f["h"]) < 1.5
                           and abs(h["h"] - f["w"]) < 1.5 and abs(f["w"] - f["h"]) > 3 for h in F[oname]):
                        rotated += 1
                        break
        total_matched += matched
        zero_offset += sum(1 for o in offsets if abs(o) < 5e-4)
        area = sum(p["poly"].area for p in pieces)
        res["groups"].append(dict(
            name=name, n_contours=len(g), n_pieces=len(pieces), bbox=gb,
            w=gb[2] - gb[0], h=gb[3] - gb[1], area_pieces=area,
            gap_min=float(min(dists)) if dists else None,
            gap_median=float(np.median(dists)) if dists else None,
            matched=matched, rotated=rotated,
        ))
    res["matched_total"] = total_matched
    res["zero_offset_total"] = zero_offset
    # zemin icindeki cift konturlar
    dup = 0
    for i in range(len(Zf)):
        for j in range(i + 1, len(Zf)):
            a, b = Zf[i], Zf[j]
            if abs(a["cx"] - b["cx"]) < 0.3 and abs(a["cy"] - b["cy"]) < 0.3 and abs(a["area"] - b["area"]) / a["area"] < 0.005:
                dup += 1
    res["zemin_duplicates"] = dup
    # gruplar arasi mesafe
    gbs = [border.bb] + [g["bbox"] for g in res["groups"]]
    res["group_gaps"] = [gbs[i + 1][0] - gbs[i][2] for i in range(len(gbs) - 1)]
    res["group_vcenter_rel"] = [((b[1] + b[3]) / 2 - (border.bb[1] + border.bb[3]) / 2) / (border.bb[3] - border.bb[1])
                                for b in gbs[1:]]
    areas = [g["area_pieces"] for g in res["groups"]]
    res["area_descending"] = all(areas[i] >= areas[i + 1] for i in range(len(areas) - 1))
    return res


def original_extent(path, group_index):
    """Grup parcalarinin zemindeki orijinal konumlarina gore kaplama kutusu (yalniz tum parcalar zeminde eslesirse)."""
    doc, cs = load_contours(path)
    border, zem, groups, labels = split_groups(cs)
    Z = [_feat(c) for c in zem]
    g = groups[group_index]
    ob = []
    for c in g:
        f = _feat(c)
        hit = None
        for z in Z:
            if abs(z["area"] - f["area"]) / f["area"] < 0.01 and abs(z["w"] - f["w"]) < 0.5 and abs(z["h"] - f["h"]) < 0.5:
                hit = z
                break
        if hit is None:
            return None
        dx, dy = hit["cx"] - f["cx"], hit["cy"] - f["cy"]
        b = c.bb
        ob.append((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy))
    return ubb(ob)
