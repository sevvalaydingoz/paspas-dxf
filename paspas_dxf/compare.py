"""Referans DXF ile karsilastirma (Adim 6 ve 9).

Yeni sistem orantili olcek kullandigi icin (K1) koordinatlar referansla ortusmez.
Karsilastirma, her iki tarafi TIFF olcegine geri cevirerek yapilir:
  referans: x / sx_ref, y / sy_ref   (sx_ref = sinir_g / goruntu_g, sy_ref = sinir_y / goruntu_y)
  yeni:     x / s, y / s
"""
from __future__ import annotations

import numpy as np

from .refmeasure import build_pieces, load_contours, split_groups


def ref_scale(ref_res_border, info):
    bw, bh = ref_res_border
    return bw / info.w_mm_exact, bh / info.h_mm_exact


def ref_groups(path):
    doc, cs = load_contours(path)
    border, zem, groups, labels = split_groups(cs)
    out = []
    for g in groups:
        depth, pieces = build_pieces(g)
        items = []
        for p in pieces:
            b = p["poly"].bounds
            items.append(dict(area=p["poly"].area, w=b[2] - b[0], h=b[3] - b[1], bbox=b, holes=len(p["holes"])))
        out.append(items)
    return (border.bb[2] - border.bb[0], border.bb[3] - border.bb[1]), out


def _match(ours, refs, rel_area=0.15, dim_mm=2.0, dim_rel=0.12):
    """En iyi atama (Macar yontemi) ile eslestirme (TIFF olcegindeki mm).
    Delik sayisi farkli ciftler eslesmez. Doner: ciftler, eslesmeyen bizimkiler, eslesmeyen referanslar."""
    from scipy.optimize import linear_sum_assignment
    n, m = len(ours), len(refs)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    BIG = 1e6
    C = np.full((n, m), BIG)
    for i, o in enumerate(ours):
        for j, r in enumerate(refs):
            if o.get("holes") is not None and r.get("holes") is not None and o["holes"] != r["holes"]:
                continue
            da = abs(o["area"] - r["area"]) / max(r["area"], 1e-9)
            # kucuk parcalarda %'lik tolerans yetmez: konturun ~0,5 mm kaymasi alan farki = (w+h)
            da_ok = da <= rel_area or abs(o["area"] - r["area"]) <= (r["w"] + r["h"])
            dw, dh = abs(o["w"] - r["w"]), abs(o["h"] - r["h"])
            if da_ok and dw <= max(dim_mm, dim_rel * r["w"]) and dh <= max(dim_mm, dim_rel * r["h"]):
                C[i, j] = da + (dw + dh) / max(r["w"] + r["h"], 1e-9)
    ri, ci = linear_sum_assignment(C)
    pairs = [(i, j) for i, j in zip(ri, ci) if C[i, j] < BIG]
    mi = {i for i, _ in pairs}
    mj = {j for _, j in pairs}
    return pairs, [i for i in range(n) if i not in mi], [j for j in range(m) if j not in mj]


def compare_pieces(model, sc, info, ref_path):
    """Grup grup parca eslestirmesi. Doner: liste[dict(grup, bizim, referans, eslesen, fazla, eksik)]."""
    (rbw, rbh), rgs = ref_groups(ref_path)
    sxr, syr = ref_scale((rbw, rbh), info)
    # TIFF olcegine (mm, s=1) cevir
    ref_t = [[dict(area=it["area"] / (sxr * syr), w=it["w"] / sxr, h=it["h"] / syr, holes=it["holes"]) for it in g] for g in rgs]
    res = []
    used_ref = set()
    for g in model.groups:
        ours = [dict(area=p.area_mm2 / sc.s ** 2, w=(p.bbox[2] - p.bbox[0]) / sc.s, h=(p.bbox[3] - p.bbox[1]) / sc.s,
                     holes=len(p.holes), piece=p) for p in g.pieces]
        best = None
        for j, rg in enumerate(ref_t):
            if j in used_ref:
                continue
            pairs, uo, ur = _match(ours, rg)
            if best is None or len(pairs) > len(best[1]):
                best = (j, pairs, uo, ur)
        if best is None:
            res.append(dict(group=g.name, ours=len(ours), ref=None, matched=0, extra=[o["piece"] for o in ours], missing=[]))
            continue
        j, pairs, uo, ur = best
        used_ref.add(j)
        res.append(dict(group=g.name, ref_index=j, ours=len(ours), ref=len(ref_t[j]), matched=len(pairs),
                        extra=[ours[i]["piece"] for i in uo],
                        missing=[ref_t[j][k] for k in ur]))
    return res


def explain(model, sc, info, ref_path, cfg):
    """Referansla parca farklarini gerekcelendirir. Doner: (gruplar, aciklanan farklar, aciklanamayanlar)."""
    speck = cfg["uyari"]["kucuk_leke_mm2"] / sc.s ** 2          # TIFF olcegine cevir
    res = compare_pieces(model, sc, info, ref_path)
    (rbw, rbh), rgs = ref_groups(ref_path)
    sxr, syr = ref_scale((rbw, rbh), info)
    ref_t = [[dict(area=it["area"] / (sxr * syr), w=it["w"] / sxr, h=it["h"] / syr, holes=it["holes"]) for it in g]
             for g in rgs]
    explained, unexplained = [], []

    def tiff_piece(p, ignore_speck_holes=False):
        holes = len(p.holes)
        if ignore_speck_holes:
            from .topology import _area_bbox
            holes = sum(1 for h in p.holes if abs(_area_bbox(h)[0]) / sc.s ** 2 >= speck)
        return dict(area=p.area_mm2 / sc.s ** 2, w=(p.bbox[2] - p.bbox[0]) / sc.s, h=(p.bbox[3] - p.bbox[1]) / sc.s,
                    holes=holes, piece=p)
    # referansta baska gruba konmus parcalar icin: tum referans eslesmeyenleri havuzu
    all_missing = []
    for r in res:
        for mref in r["missing"]:
            all_missing.append((r["group"], mref))
    for r in res:
        extras = [tiff_piece(p) for p in r["extra"]]
        missing = list(r["missing"])
        # 1) leke: referansta en kucuk parcadan belirgin kucuk
        rest = []
        for e in extras:
            if e["area"] < speck:
                explained.append((r["group"], "kucuk leke (referansta uretilmemis)", round(e["area"], 2)))
            else:
                rest.append(e)
        extras = rest
        # 1b) ince parca: en kalin yeri referanslardaki en ince parcadan (2,1 mm) ince
        from .topology import piece_max_thickness
        lim = cfg["uyari"]["ince_parca_mm"]
        rest = []
        for e in extras:
            t = piece_max_thickness(e["piece"]) / sc.s
            if t < lim:
                explained.append((r["group"], f"ince parca (en kalin yeri {t:.1f} mm < {lim} mm), referansta uretilmemis",
                                  round(e["area"], 1)))
            else:
                rest.append(e)
        extras = rest
        # 2) yalniz leke delikleri farkli
        rest = []
        for e in extras:
            e2 = tiff_piece(e["piece"], ignore_speck_holes=True)
            pairs, uo, ur = _match([e2], missing)
            if pairs:
                explained.append((r["group"], "ayni parca; farki yalniz icindeki kucuk leke delikleri", round(e["area"], 1)))
                missing.pop(pairs[0][1])
            else:
                rest.append(e)
        extras = rest
        # 3) referansta 90 derece dondurulmus (5'teki istisna, K3)
        rest = []
        for e in extras:
            rot = dict(e, w=e["h"], h=e["w"])
            pairs, uo, ur = _match([rot], missing)
            if pairs:
                explained.append((r["group"], "referansta 90 derece dondurulmus (K3: yeni sistemde dondurme yok)", round(e["area"], 1)))
                missing.pop(pairs[0][1])
            else:
                rest.append(e)
        extras = rest
        # 4) referansta birlestirilmis: iki parcamizin toplami bir referans parcasina esit
        rest = list(extras)
        for k, mref in enumerate(list(missing)):
            done = False
            for i in range(len(rest)):
                for j in range(i + 1, len(rest)):
                    a, b = rest[i], rest[j]
                    p1, p2 = a["piece"].bbox, b["piece"].bbox
                    uw = (max(p1[2], p2[2]) - min(p1[0], p2[0])) / sc.s
                    uh = (max(p1[3], p2[3]) - min(p1[1], p2[1])) / sc.s
                    comb = dict(area=a["area"] + b["area"], w=uw, h=uh, holes=None)
                    pr, _, _ = _match([comb], [mref], rel_area=0.12)
                    if pr:
                        explained.append((r["group"], "referansta iki parca birlestirilmis (TIFF'te aralarinda bosluk var)",
                                          round(comb["area"], 1)))
                        rest = [x for t, x in enumerate(rest) if t not in (i, j)]
                        missing.remove(mref)
                        done = True
                        break
                if done:
                    break
        extras = rest
        # 5) referansta baska renk grubuna konmus
        rest = []
        for e in extras:
            hit = None
            for gname, mref in all_missing:
                if gname == r["group"]:
                    continue
                pr, _, _ = _match([e], [mref])
                if pr:
                    hit = (gname, mref)
                    break
            if hit:
                explained.append((r["group"], f"referansta '{hit[0]}' grubuna konmus; TIFF'te bu parcanin rengi '{r['group']}'",
                                  round(e["area"], 1)))
                all_missing.remove(hit)
                for rr in res:
                    if rr["group"] == hit[0] and hit[1] in rr["missing"]:
                        rr["missing"].remove(hit[1])
            else:
                rest.append(e)
        for e in rest:
            unexplained.append((r["group"], "fazla parca", round(e["area"], 1)))
        r["_missing_left"] = missing
    for r in res:
        for mref in r.get("_missing_left", []):
            if any(x is mref for _, x in all_missing):
                unexplained.append((r["group"], "eksik parca", round(mref["area"], 1)))
    return res, explained, unexplained
