"""Adim 7: yerlesim (R16-R20, K13-K19).
Varsayilan mod "sirali": okuma sirasi korunur, kucuk parcalar harfiyle, halka ici ve sus kumeleri tasarimdaki gibi.
Eski serbest NFP motoru ("serbest" mod) da test edilir. Her iki modda: gercek kontur, yalniz oteleme, bosluk >= 1 mm,
cakisma 0."""
import json

import numpy as np
import pyclipper
import pytest
from shapely.geometry import Polygon
from shapely import affinity

from conftest import REF_IDS, ROOT, dxf, model_of, nested_groups, pipeline_upto_vector
from paspas_dxf import nesting as N
from paspas_dxf.bezier import straight
from paspas_dxf.compare import compare_pieces, ref_groups, ref_scale
from paspas_dxf.settings import load_config
from paspas_dxf.topology import Piece

CFG = load_config(overrides={"nesting": {"sure_siniri_sn": 10, "mod": "serbest"}})   # serbest NFP motoru
CFG_S = load_config()                                                                   # varsayilan: sirali
GAP = CFG["nesting"]["parca_boslugu_mm"]
# Bolum 5: orijinal ve referans yerlesimi olculebilen cok parcali 14 grup (dosya, referans grup indeksi)
SECTION5 = [(5, 0), (6, 0), (7, 0), (7, 1), (7, 3), (8, 0), (8, 1), (10, 0), (11, 0), (11, 1), (11, 2),
            (13, 0), (13, 1), (13, 2)]


def mk(pid, outer, holes=()):
    def segs(pts):
        return [straight(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    if not Polygon(outer).exterior.is_ccw:
        outer = outer[::-1]
    hs = [segs(h if not Polygon(h).exterior.is_ccw else h[::-1]) for h in holes]
    pg = Polygon(outer, holes)
    return Piece(pid, 1, 0, segs(outer), hs, pg.area, pg.bounds)


def star(rng, cx, cy, r0, r1, k):
    a = np.sort(rng.uniform(0, 2 * np.pi, k))
    r = rng.uniform(r0, r1, k)
    return [(cx + ri * np.cos(ai), cy + ri * np.sin(ai)) for ai, ri in zip(a, r)]


def _check(pieces, res):
    mind, ov, _ = N.validate(pieces, res["trans"], GAP)
    assert ov == 0 and res["overlaps"] == 0
    assert mind >= GAP and res["min_gap"] >= GAP
    for i, p in enumerate(pieces):          # yalniz oteleme: cikti parca basina (dx, dy)
        t = np.asarray(res["trans"][i], float)
        assert t.shape == (2,) and np.all(np.isfinite(t))
        a = N.true_polygon(p, 0.01, *t)
        b = affinity.translate(N.true_polygon(p, 0.01), *t)
        assert abs(a.area - p.area_mm2) / p.area_mm2 < 1e-3 and a.symmetric_difference(b).area < 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_polygons_property(seed):
    rng = np.random.default_rng(seed)
    pieces = [mk(i, star(rng, (i % 4) * 120, (i // 4) * 120, 15, 50, int(rng.integers(5, 12)))) for i in range(8)]
    res = N.nest_group(pieces, CFG, seed=seed)
    _check(pieces, res)
    b0 = N._bbox(pieces, {i: (0.0, 0.0) for i in range(8)})
    assert res["area"] <= (b0[2] - b0[0]) * (b0[3] - b0[1])


def _inside(paths, pt):
    w = 0
    for p in paths:
        if pyclipper.PointInPolygon(pt, p) != 0:
            w += 1 if pyclipper.Area(p) > 0 else -1
    return w > 0


def test_nfp_matches_bruteforce():
    rng = np.random.default_rng(7)
    a = mk(0, star(rng, 0, 0, 10, 30, 9))
    b = mk(1, star(rng, 0, 0, 8, 20, 7))
    nst = N.Nester([a, b], CFG)
    D, _, _ = nst.cache.nfp(0, 1)
    A = Polygon(np.array(nst.geoms[0].safe_outer) / N.SCALE)
    B = Polygon(np.array(nst.geoms[1].safe_outer) / N.SCALE)
    bd = Polygon(np.array(D[0]) / N.SCALE).exterior
    agree = total = 0
    for tx in np.linspace(-70, 90, 41):
        for ty in np.linspace(-70, 90, 41):
            if bd.distance(affinity.translate(Polygon([(0, 0), (0, 0.001), (0.001, 0)]), tx, ty)) < 0.05:
                continue
            over = A.intersection(affinity.translate(B, tx, ty)).area > 1e-6
            ins = _inside(D, (int(tx * N.SCALE), int(ty * N.SCALE)))
            agree += (over == ins)
            total += 1
    assert total > 1000 and agree == total


@pytest.mark.parametrize("order", ["halka_once", "kare_once"])
def test_hole_fill(order):
    ring = mk(0, [(0, 0), (100, 0), (100, 100), (0, 100)], [[(10, 10), (90, 10), (90, 90), (10, 90)]])
    small = mk(1, [(150, 0), (180, 0), (180, 30), (150, 30)])
    pieces = [ring, small] if order == "halka_once" else [small, ring]
    res = N.nest_group(pieces, CFG)
    _check(pieces, res)
    assert res["area"] <= 100 * 100 + 1e-3        # kare deligin icinde


def test_concavity_used():
    u = mk(0, [(0, 0), (100, 0), (100, 100), (70, 100), (70, 30), (30, 30), (30, 100), (0, 100)])
    blk = mk(1, [(200, 0), (230, 0), (230, 50), (200, 50)])
    res = N.nest_group([u, blk], CFG)
    _check([u, blk], res)
    assert res["area"] <= 100 * 100 + 1e-3        # blok centikte


def test_gap_tight_one_mm():
    s1 = mk(0, [(0, 0), (20, 0), (20, 20), (0, 20)])
    s2 = mk(1, [(50, 0), (70, 0), (70, 20), (50, 20)])
    res = N.nest_group([s1, s2], CFG)
    _check([s1, s2], res)
    assert GAP <= res["min_gap"] <= GAP + 0.02


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_groups(n):
    cfg = pipeline_upto_vector(n)[0]
    limit = cfg["nesting"]["sure_siniri_sn"]
    rows = []
    for g, r, sec in nested_groups(n):
        assert r["overlaps"] == 0, g.name
        assert r["min_gap"] >= GAP, (g.name, r["min_gap"])
        assert r["over"] == 0, (g.name, r["w"], r["h"])          # grup kutusu sinir kutusunu asmaz
        assert sec <= limit, (g.name, sec)
        rows.append(dict(grup=g.name, parca=len(g.pieces), w=round(r["w"], 1), h=round(r["h"], 1),
                         alan=round(r["area"]), min_bosluk=round(r["min_gap"], 4), mod=r["mode"], sure_sn=round(sec, 1)))
    f = ROOT / "tests" / "fixtures" / "nesting_results.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[str(n)] = rows
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))


# K19: alan referansa esit/kucuk tercih edilir; sira kurallari (K13-K17) bozulmadan saglanamayan gruplar raporlanir.
# Asan gruplar ve nedenleri (olculdu, PROGRESS.md'de belgelendi):
REF_USTU = {
    (8, 0): "K13: okuma sirasi; referans harfleri serbest yerlestirmis (sira korunarak ulasilabilen en kucuk 1,08)",
    (8, 1): "K13: tek satir; referans serbest yerlestirmis ve turuncu ucgeni beyaz gruba koymus (en kucuk 1,21)",
    (11, 2): "K16: sus cicekleri tam kaliyor (referans yapraklari dagitmisti)",
    (13, 1): "K13/K16: tasarimdaki kumeler birlikte; referans serbest yerlestirmis (olculen 1,23)",
    (10, 0): "K13 + grup sinir yuksekligi (950 mm): sira korunarak sinir icinde en kucuk 1,04",
}


@pytest.mark.parametrize("n,j", SECTION5)
def test_section5_area_vs_reference(n, j):
    cfg, info, sc, *_ = pipeline_upto_vector(n)
    m = model_of(n)
    res = compare_pieces(m, sc, info, str(dxf(n)))
    k = [i for i, r in enumerate(res) if r.get("ref_index") == j]
    assert len(k) == 1
    (rbw, rbh), rgs = ref_groups(str(dxf(n)))
    sx, sy = ref_scale((rbw, rbh), info)
    rb = np.array([it["bbox"] for it in rgs[j]])
    ref_area = (rb[:, 2].max() - rb[:, 0].min()) * (rb[:, 3].max() - rb[:, 1].min()) * sc.s ** 2 / (sx * sy)
    ours = nested_groups(n)[k[0]][1]["area"]
    ratio = ours / ref_area
    f = ROOT / "tests" / "fixtures" / "alan_oranlari.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[f"{n},{j}"] = round(ratio, 4)
    f.write_text(json.dumps(d, indent=1))
    if (n, j) in REF_USTU:
        assert ratio <= 1.25, (n, j, ratio)                 # belgelenmis asim, sinirli
    else:
        assert ratio <= 1.0, (n, j, ratio)


# --- sirali mod (K13-K19) ---
def rect(pid, x, y, w, h):
    return mk(pid, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def _centers(pieces, res):
    return [np.array(N.true_polygon(p, 0.05, *res["trans"][i]).centroid.coords[0]) for i, p in enumerate(pieces)]


def _reading_sequence(pieces, res, idx):
    """Cikti konumlarindan okuma sirasi: satirlar (y) yukaridan asagi, satir icinde soldan saga."""
    c = _centers(pieces, res)
    rows = []
    for i in sorted(idx, key=lambda i: -c[i][1]):
        h = pieces[i].bbox[3] - pieces[i].bbox[1]
        for r in rows:
            if abs(c[r[0]][1] - c[i][1]) < 0.5 * h:
                r.append(i)
                break
        else:
            rows.append([i])
    return [i for r in rows for i in sorted(r, key=lambda i: c[i][0])]


def test_sirali_reading_order_kept():
    # iki satir: 6'sar harf (dikdortgen), satir ici 3 mm, satirlar arasi 20 mm
    pieces = [rect(i, i * 23, 100, 20, 30) for i in range(6)] + [rect(6 + i, i * 23, 50, 20, 30) for i in range(6)]
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
    assert res["mode"] == "sirali"
    assert _reading_sequence(pieces, res, range(12)) == list(range(12))


def test_sirali_dot_stays_with_letter():
    # "i": govde + 4 mm ustte nokta; yaninda iki harf
    pieces = [rect(0, 0, 0, 20, 30), rect(1, 25, 0, 6, 22), rect(2, 25, 26, 6, 6), rect(3, 36, 0, 20, 30)]
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
    c = _centers(pieces, res)
    rel0 = np.array([28, 29]) - np.array([28, 11])
    assert np.allclose(c[2] - c[1], rel0, atol=1.5)        # nokta harfinin ustunde (gerekirse <= 1,5 mm itilir)


def test_sirali_ring_contents_kept():
    ring = mk(0, [(0, 0), (100, 0), (100, 100), (0, 100)], [[(10, 10), (90, 10), (90, 90), (10, 90)]])
    inner = rect(1, 40, 40, 20, 20)
    letters = [rect(2 + i, 150 + i * 25, 0, 20, 30) for i in range(3)]
    pieces = [ring, inner] + letters
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
    assert np.allclose(res["trans"][1], res["trans"][0])     # halka ici tasarimdaki yerinde


def test_sirali_vertical_text_side_by_side():
    # dikey yazi: dondurulmus harfler ust uste (30x20), aralar 3 mm -> okuma sirasiyla yan yana
    pieces = [rect(i, 0, 100 - i * 23, 30, 20) for i in range(5)]
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
    assert _reading_sequence(pieces, res, range(5)) == list(range(5))   # yukaridan asagi -> soldan saga, satir satir
    c = _centers(pieces, res)
    assert c[1][0] > c[0][0] and abs(c[1][1] - c[0][1]) < 10      # ilk iki harf yan yana


def test_sirali_decor_flower_not_scattered():
    # cicek: 4 yaprak (2-4 mm araliklarla) + iki uzun cizgi; yapraklar birbirine gore yerinde kalir, cizgiler ayri
    pet = [mk(0, [(10, 19), (14, 27), (10, 35), (6, 27)]), mk(1, [(10, 15), (14, 7), (10, -1), (6, 7)]),
           mk(2, [(8, 17), (0, 21), (-8, 17), (0, 13)]), mk(3, [(12, 17), (20, 21), (28, 17), (20, 13)])]
    bars = [rect(4, -230, 17, 200, 4), rect(5, 50, 17, 200, 4)]
    pieces = pet + bars
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
    for i in range(1, 4):
        assert np.allclose(res["trans"][i], res["trans"][0])


def test_sirali_random_polygons_property():
    rng = np.random.default_rng(5)
    pieces = [mk(i, star(rng, (i % 4) * 120, (i // 4) * 120, 15, 50, int(rng.integers(5, 12)))) for i in range(8)]
    res = N.nest_group(pieces, CFG_S)
    _check(pieces, res)
