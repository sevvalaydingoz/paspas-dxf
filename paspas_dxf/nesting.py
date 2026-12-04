"""Adim 7: dondurmesiz, gercek sekilli 2D nesting (R16-R20).

- Parcalar yalniz otelenir (dondurme 0, olcek 1).
- Bosluk guvencesi: her parca "guvenli poligona" cevrilir: sadelestirme (tau) + disa ofset
  (bosluk/2 + tau + eps). Iki guvenli poligon degmiyorsa gercek egriler arasi >= bosluk.
- Cakisma: No-Fit Polygon (NFP = A (+) -B, Minkowski toplami, Clipper).
- Delik doldurma: parcanin delikleri (bosluk kadar daraltilmis) icindeki uygun konumlar.
- Arama: yerlesim sirasi x serit genisligi x yerlesim birimi (tek parca / kelime blogu),
  genetik iyilestirme, sikistirma. Amac: en kucuk kaplama kutusu alani; esitlikte kareye yakin.
- Sonuc gercek egrilerle dogrulanir; >= bosluk saglanmazsa reddedilir.
"""
from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pyclipper
import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon
from shapely.strtree import STRtree

from .bezier import flatten

SCALE = 1000          # 1 birim = 1 mikrometre


def _to_int(pts):
    return [(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in pts]


def _area_i(path):
    return pyclipper.Area(path)


def _pos(path):
    """Halkayi pozitif (CCW) yone cevirir; Clipper ofseti ancak boyle '+d = buyut, -d = daralt' olur."""
    return path if pyclipper.Area(path) >= 0 else path[::-1]


def true_polygon(piece, tol=0.02, dx=0.0, dy=0.0):
    ext = flatten(piece.outer, tol) + (dx, dy)
    holes = [flatten(h, tol) + (dx, dy) for h in piece.holes]
    pg = Polygon(ext, holes)
    if not pg.is_valid:
        pg = pg.buffer(0)
    if pg.is_empty or pg.area <= 0:          # dejenere kirinti: noktalarin kutusu (guvenli taraf)
        from shapely.geometry import box
        x0, y0 = ext.min(axis=0)
        x1, y1 = ext.max(axis=0)
        pg = box(x0, y0, max(x1, x0 + 1e-3), max(y1, y0 + 1e-3))
    return pg


@dataclass
class PieceGeom:
    idx: int
    piece: object
    bmin: np.ndarray            # gercek kutunun sol-alt kosesi (mm, orijinal konum)
    size: np.ndarray            # gercek kutu boyutu (mm)
    safe_outer: list            # tamsayi yol (yerel koordinat: bmin orijin)
    safe_holes: list            # daraltilmis delik yollari (yerel), coklu olabilir
    area: float


def _safe_geometry(piece, gap, tau):
    ftol = 0.005                      # bezier duzlestirme hatasi
    arc = 0.02                        # yuvarlak birlesim kiris hatasi (kirisler yayin icinde kalir)
    eps = ftol + arc + 0.005          # + pay
    d = gap / 2 + tau + eps
    pg = true_polygon(piece, tol=ftol)
    bx0, by0, bx1, by1 = pg.bounds
    simp = pg.simplify(tau, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon" or simp.area <= 0:
        simp = pg if pg.geom_type == "Polygon" else pg.convex_hull   # dis bukey kabuk: guvenli taraf
    ext = np.array(simp.exterior.coords)[:-1] - (bx0, by0)
    co = pyclipper.PyclipperOffset(arc_tolerance=arc * SCALE)
    co.AddPath(_pos(_to_int(ext)), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = co.Execute(d * SCALE)
    if not out:      # cok kucuk parca: kutusunu ofsetle (guvenli taraf)
        co = pyclipper.PyclipperOffset(arc_tolerance=arc * SCALE)
        co.AddPath(_to_int([(0, 0), (bx1 - bx0, 0), (bx1 - bx0, by1 - by0), (0, by1 - by0)]),
                   pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        out = co.Execute(d * SCALE)
    out = max(out, key=lambda p: abs(_area_i(p)))
    # NFP maliyeti ~ kose sayisi carpimi: uyarlamali sadelestir (delta) + delta geri buyut -> guvenli taraf.
    # Fazladan pay, sonradan gercek egrilerle yapilan sikistirmada (squeeze) geri kazanilir.
    safe_outer = _reduce(np.array(out) / SCALE, +1)
    holes = []
    for h in simp.interiors:
        hp = np.array(h.coords)[:-1] - (bx0, by0)
        co3 = pyclipper.PyclipperOffset(arc_tolerance=arc * SCALE)
        co3.AddPath(_pos(_to_int(hp)), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        sh = co3.Execute(-d * SCALE)
        for q in sh:
            if abs(_area_i(q)) > 0:
                r = _reduce(np.array(q) / SCALE, -1)
                if r is not None:
                    holes.append(r)
    return np.array([bx0, by0]), np.array([bx1 - bx0, by1 - by0]), safe_outer, holes, pg.area


MAX_VERTS = 32
MIN_REGION = 10_000        # um^2 = 0,01 mm^2: daha kucuk serbest/uyum bolgesi dejenere sayilir


def _reduce(pts, sign):
    """Kose sayisini MAX_VERTS altina indirir. sign=+1: sonuc girdiyi kapsar (dis kontur);
    sign=-1: sonuc girdinin icinde kalir (delik). None: delik yok olur."""
    P = Polygon(pts)
    if not P.is_valid:
        P = P.buffer(0)
        if P.geom_type != "Polygon":
            P = P.convex_hull if sign > 0 else max(P.geoms, key=lambda g: g.area)
    sp, delta = P, 0.0
    for delta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        sp = P.simplify(delta, preserve_topology=True)
        if sp.geom_type == "Polygon" and not sp.is_empty and len(sp.exterior.coords) - 1 <= MAX_VERTS:
            break
    if sp.geom_type != "Polygon" or sp.is_empty:
        sp, delta = (P.convex_hull, 0.0) if sign > 0 else (P, 0.0)
    co = pyclipper.PyclipperOffset(miter_limit=4.0)
    co.AddPath(_pos(_to_int(np.array(sp.exterior.coords)[:-1])), pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
    out = co.Execute(sign * (delta + 0.001) * SCALE)
    if not out:
        return None
    return max(out, key=lambda p: abs(_area_i(p)))


def _neg(path):
    return [(-x, -y) for x, y in path]


def _translate(paths, dx, dy):
    return [[(x + dx, y + dy) for x, y in p] for p in paths]


class NFPCache:
    """NFP(a,b): b'nin yerel orijininin, a orijindeyken b'nin a ile cakistigi (ya da bosluk ihlal ettigi)
    konumlar. Dis kisim A (+) -B; a'nin deliklerine b'nin, b'nin deliklerine a'nin sigdigi konumlar cikarilir."""

    def __init__(self, geoms):
        self.g = geoms
        self.cache = {}
        self._outer = {}
        self._hf = {}

    def outer(self, a, b):
        if (a, b) in self._outer:
            return self._outer[(a, b)]
        if (b, a) in self._outer:
            o = _neg(self._outer[(b, a)])          # NFP(b,a) = -NFP(a,b)
        else:
            res = pyclipper.MinkowskiSum(_neg(self.g[b].safe_outer), self.g[a].safe_outer, True)
            o = max(res, key=lambda p: abs(_area_i(p)))
        if _area_i(o) < 0:
            o = o[::-1]
        self._outer[(a, b)] = o
        return o

    def hole_fit(self, a, b):
        if (a, b) not in self._hf:
            self._hf[(a, b)] = self._hole_fit(a, b)
        return self._hf[(a, b)]

    def nfp(self, a, b):
        key = (a, b)
        if key in self.cache:
            return self.cache[key]
        outer = self.outer(a, b)
        # -t ile b'nin deligine a'nin sigmasi: 180 derece nokta yansimasi (yon korunur)
        fits = list(self.hole_fit(a, b)) + [_neg(p) for p in self.hole_fit(b, a)]
        if fits:
            pc = pyclipper.Pyclipper()
            pc.AddPath(outer, pyclipper.PT_SUBJECT, True)
            pc.AddPaths(fits, pyclipper.PT_CLIP, True)
            D = pc.Execute(pyclipper.CT_DIFFERENCE, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
        else:
            D = [outer]
        self.cache[key] = (D, outer, fits or None)
        return self.cache[key]

    def _hole_fit(self, a, b):
        """b'nin a'nin (daraltilmis) deliklerinden birine tamamen sigdigi konumlar."""
        holes = self.g[a].safe_holes
        if not holes:
            return []
        B = self.g[b].safe_outer
        bx = [p[0] for p in B]
        by = [p[1] for p in B]
        bw, bh = max(bx) - min(bx), max(by) - min(by)
        out = []
        for H in holes:
            hx = [p[0] for p in H]
            hy = [p[1] for p in H]
            if max(hx) - min(hx) <= bw or max(hy) - min(hy) <= bh:
                continue
            band = pyclipper.MinkowskiSum(_neg(B), H, True)     # dH (+) -B : sinira degen konumlar
            ref = B[0]
            cand = [(x - ref[0], y - ref[1]) for x, y in H]     # B[0] delik icinde
            pc = pyclipper.Pyclipper()
            pc.AddPath(cand, pyclipper.PT_SUBJECT, True)
            pc.AddPaths(band, pyclipper.PT_CLIP, True)
            r = pc.Execute(pyclipper.CT_DIFFERENCE, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
            # sifir/cok kucuk alanli parcalar atilir (dejenere uyum bolgesi yanlis aday uretir; atmak guvenli taraftir)
            out += [p for p in r if _area_i(p) > MIN_REGION]
        return out


@dataclass
class Unit:
    members: list               # parca indeksleri
    offs: dict                  # parca -> yerel orijin ofseti (birim cercevesinde, tamsayi)
    size: np.ndarray            # gercek kutu boyutu (mm)
    sbounds: tuple              # guvenli kutu (tamsayi, birim cercevesinde)
    area: float


def _make_units(geoms, blocks):
    units = []
    for mem in blocks:
        mins = np.min([geoms[i].bmin for i in mem], axis=0)
        maxs = np.max([geoms[i].bmin + geoms[i].size for i in mem], axis=0)
        offs = {}
        sx0 = sy0 = 10 ** 18
        sx1 = sy1 = -10 ** 18
        for i in mem:
            o = geoms[i].bmin - mins
            oi = (int(round(o[0] * SCALE)), int(round(o[1] * SCALE)))
            offs[i] = oi
            for x, y in geoms[i].safe_outer:
                sx0, sy0 = min(sx0, x + oi[0]), min(sy0, y + oi[1])
                sx1, sy1 = max(sx1, x + oi[0]), max(sy1, y + oi[1])
        units.append(Unit(list(mem), offs, maxs - mins, (sx0, sy0, sx1, sy1), sum(geoms[i].area for i in mem)))
    return units


def word_blocks(geoms, gap):
    """Mod B: ayni satirda, harf boyuna gore yakin parcalar bir blok (kelime) olur.
    Blok ici bosluk < gap olan ciftler bloga alinmaz (ayri birim)."""
    n = len(geoms)
    polys = [true_polygon(g.piece, 0.05) for g in geoms]
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    tree = STRtree(polys)
    for i in range(n):
        hi = geoms[i].size[1]
        for j in tree.query(polys[i].buffer(0.35 * hi)):
            if j <= i:
                continue
            hj = geoms[j].size[1]
            y0 = max(geoms[i].bmin[1], geoms[j].bmin[1])
            y1 = min(geoms[i].bmin[1] + hi, geoms[j].bmin[1] + hj)
            if y1 - y0 < 0.5 * min(hi, hj):
                continue
            d = polys[i].distance(polys[j])
            if gap + 0.05 <= d <= 0.35 * min(hi, hj):
                par[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    return list(groups.values())


@dataclass
class Layout:
    t: dict                     # birim -> (tx, ty) tamsayi
    area: float
    w: float
    h: float
    order: list
    width: int
    heuristic: str


class Nester:
    def __init__(self, pieces, cfg, rng_seed=1, max_w=None, max_h=None):
        nc = cfg["nesting"]
        self.max_w = max_w if max_w else float("inf")
        self.max_h = max_h if max_h else float("inf")
        self.gap = nc["parca_boslugu_mm"]
        self.tau = nc["sadelestirme_mm"]
        self.time_limit = nc["sure_siniri_sn"]
        self.n_widths = nc["serit_sayisi"]
        self.geoms = []
        for i, p in enumerate(pieces):
            bmin, size, so, sh, area = _safe_geometry(p, self.gap, self.tau)
            self.geoms.append(PieceGeom(i, p, bmin, size, so, sh, area))
        self.cache = NFPCache(self.geoms)
        self.rng = random.Random(rng_seed)
        self.stats = dict(layouts=0, nfp=0)

    # --- yerlestirme
    def _forbidden(self, placed, u, units):
        U = units[u]
        polys = []
        for v, (tx, ty) in placed.items():
            V = units[v]
            for pv in V.members:
                for pu in U.members:
                    D, outer, hf = self.cache.nfp(pv, pu)
                    dx = tx + V.offs[pv][0] - U.offs[pu][0]
                    dy = ty + V.offs[pv][1] - U.offs[pu][1]
                    polys += _translate(D, dx, dy)
        return polys

    def _place_one(self, placed, u, units, width, cur_bbox, heuristic):
        U = units[u]
        sx0, sy0, sx1, sy1 = U.sbounds
        x_lo, x_hi = -sx0, width - sx1
        if x_hi < x_lo + 2:
            x_hi = x_lo + 2          # serit tam birim genisligindeyse dejenere olmasin (2 um)
        y_lo = -sy0
        y_hi = y_lo + 10 ** 10
        ifp = [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]
        forb = self._forbidden(placed, u, units)
        if forb:
            pc = pyclipper.Pyclipper()
            pc.AddPath(ifp, pyclipper.PT_SUBJECT, True)
            pc.AddPaths(forb, pyclipper.PT_CLIP, True)
            F = pc.Execute(pyclipper.CT_DIFFERENCE, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
        else:
            F = [ifp]
        # dejenere (sifir alanli) serbest bolgeleri at; negatif (yasak ada) halkalar korunur
        F = [p for p in F if _area_i(p) < 0 or _area_i(p) > MIN_REGION]
        if not any(_area_i(p) > 0 for p in F):
            return None
        cand = np.array([pt for path in F for pt in path], dtype=np.int64)
        cand = cand[(cand[:, 1] < y_hi - 1)]
        if len(cand) == 0:
            return None
        w = int(round(U.size[0] * SCALE))
        h = int(round(U.size[1] * SCALE))
        if cur_bbox is None:
            area = (w * h) * np.ones(len(cand))
            nx0, ny0 = cand[:, 0], cand[:, 1]
            nx1, ny1 = cand[:, 0] + w, cand[:, 1] + h
        else:
            bx0, by0, bx1, by1 = cur_bbox
            nx0 = np.minimum(bx0, cand[:, 0])
            ny0 = np.minimum(by0, cand[:, 1])
            nx1 = np.maximum(bx1, cand[:, 0] + w)
            ny1 = np.maximum(by1, cand[:, 1] + h)
            area = (nx1 - nx0).astype(float) * (ny1 - ny0).astype(float)
        if heuristic == "alan":
            key = np.lexsort((cand[:, 0], cand[:, 1], np.round(area / 1e6, 3)))
        else:   # "alt-sol"
            key = np.lexsort((cand[:, 0], cand[:, 1]))
        k = key[0]
        t = (int(cand[k, 0]), int(cand[k, 1]))
        nb = (int(nx0[k]), int(ny0[k]), int(nx1[k]), int(ny1[k]))
        return t, nb

    def layout(self, units, order, width, heuristic):
        placed = {}
        bbox = None
        for u in order:
            r = self._place_one(placed, u, units, width, bbox, heuristic)
            if r is None:
                return None
            placed[u], bbox = r
        self.stats["layouts"] += 1
        w = (bbox[2] - bbox[0]) / SCALE
        h = (bbox[3] - bbox[1]) / SCALE
        return Layout(placed, w * h, w, h, list(order), width, heuristic)

    def _compact(self, units, lay):
        """Her birimi, digerleri sabitken daha iyi (alan, y, x) konuma tasimayi dener."""
        placed = dict(lay.t)
        improved = True
        passes = 0
        while improved and passes < 2:
            improved = False
            passes += 1
            for u in sorted(placed, key=lambda q: (placed[q][1], placed[q][0]), reverse=True):
                others = {k: v for k, v in placed.items() if k != u}
                if not others:
                    continue
                bb = self._bbox_of(units, others)
                r = self._place_one(others, u, units, lay.width, bb, "alan")
                if r is None:
                    continue
                t, nb = r
                cur_bb = self._bbox_of(units, placed)
                cur_a = (cur_bb[2] - cur_bb[0]) * (cur_bb[3] - cur_bb[1])
                new_a = (nb[2] - nb[0]) * (nb[3] - nb[1])
                if new_a < cur_a - 1 or (new_a <= cur_a + 1 and (t[1], t[0]) < (placed[u][1], placed[u][0])):
                    placed[u] = t
                    improved = True
        bb = self._bbox_of(units, placed)
        w = (bb[2] - bb[0]) / SCALE
        h = (bb[3] - bb[1]) / SCALE
        return Layout(placed, w * h, w, h, lay.order, lay.width, lay.heuristic + "+sikistirma")

    def _bbox_of(self, units, placed):
        xs0, ys0, xs1, ys1 = [], [], [], []
        for u, (tx, ty) in placed.items():
            w = int(round(units[u].size[0] * SCALE))
            h = int(round(units[u].size[1] * SCALE))
            xs0.append(tx); ys0.append(ty); xs1.append(tx + w); ys1.append(ty + h)
        return (min(xs0), min(ys0), max(xs1), max(ys1))

    def _widths(self, units):
        ws = [u.sbounds[2] - u.sbounds[0] for u in units]
        wmax = max(ws)
        wsum = sum(ws)
        tot = sum((u.sbounds[2] - u.sbounds[0]) * (u.sbounds[3] - u.sbounds[1]) for u in units)
        sq = int(math.sqrt(tot * 1.6))
        lo, hi = wmax, max(wmax, min(wsum, max(sq * 3, wmax)))
        vals = {wmax, min(max(sq, wmax), hi), hi}
        for k in range(self.n_widths):
            vals.add(int(lo * (hi / lo) ** (k / max(self.n_widths - 1, 1))))
        return sorted(vals)

    def _orders(self, units):
        n = len(units)
        idx = list(range(n))
        by_area = sorted(idx, key=lambda i: -units[i].area)
        by_h = sorted(idx, key=lambda i: -units[i].size[1])
        by_w = sorted(idx, key=lambda i: -units[i].size[0])
        orig = sorted(idx, key=lambda i: (-(self.geoms[units[i].members[0]].bmin[1]), self.geoms[units[i].members[0]].bmin[0]))
        out = []
        for o in (by_area, by_h, by_w, orig):
            if o not in out:
                out.append(o)
        return out

    def run(self, mode_blocks=True):
        """Coklu kombinasyon aramasi. Doner: (mod, birimler, en iyi yerlesim)."""
        t0 = time.time()
        n = len(self.geoms)
        # toplam sure (arama + gercek egri sikistirma + dogrulama) grup basina sure_siniri_sn altinda kalsin
        budget = max(0.5 * self.time_limit, self.time_limit - 0.15 * n - 4.0)
        modes = [("tek_parca", [[i] for i in range(n)])]
        if mode_blocks:
            blocks = word_blocks(self.geoms, self.gap)
            if len(blocks) < n:
                modes.append(("kelime_blogu", blocks))
        best = None
        tried = 0

        def consider(cand):
            nonlocal best
            if cand is not None and (best is None or self._score(cand[2]) < self._score(best[2])):
                best = cand
                return True
            return False
        # 1) baslangic taramasi: siralama x serit genisligi x sezgisel, her mod icin
        mode_units = []
        for mname, blocks in modes:
            units = _make_units(self.geoms, blocks)
            mode_units.append((mname, units))
            mode_units[-1] += (self._widths(units),)
        # once "alan" sezgiseli tum siralama x genislik, sonra "alt-sol" (sure kisitliysa en verimli kombinasyonlar once)
        for heur in ("alan", "alt-sol"):
            for mname, units, widths in mode_units:
                for order in self._orders(units):
                    for wd in widths:
                        if time.time() - t0 > budget * 0.5 and best is not None:
                            break
                        lay = self.layout(units, order, wd, heur)
                        tried += 1
                        if lay is not None:
                            consider((mname, units, lay))
        # 2) kucuk gruplar: tum siralamalar; buyuk gruplar: takasli yerel arama (durgunlukta dur)
        mname, units, lay = best
        wmin = max(u.sbounds[2] - u.sbounds[0] for u in units)
        if len(units) <= 6:
            for perm in itertools.permutations(range(len(units))):
                if time.time() - t0 > budget * 0.85:
                    break
                for wd in self._widths(units):
                    l2 = self.layout(units, list(perm), wd, "alan")
                    tried += 1
                    if l2 is not None:
                        consider((mname, units, l2))
        else:
            order = list(lay.order)
            stall, stall_max = 0, max(150, 8 * len(order))
            while time.time() - t0 < budget * 0.85 and stall < stall_max:
                o2 = list(order)
                for _ in range(self.rng.randint(1, 3)):
                    i, j = self.rng.sample(range(len(o2)), 2)
                    o2[i], o2[j] = o2[j], o2[i]
                improved = False
                cur = best[2]
                for wd in (cur.width, int(cur.width * 0.95), int(cur.width * 1.05)):
                    l2 = self.layout(units, o2, max(wd, wmin), cur.heuristic)
                    tried += 1
                    if l2 is not None and consider((mname, units, l2)):
                        order, improved = o2, True
                stall = 0 if improved else stall + 1
        # 3) sikistirma
        mname, units, lay = best
        lc = self._compact(units, lay)
        if self._score(lc) <= self._score(lay):
            best = (mname, units, lc)
        self.stats["tried"] = tried
        self.stats["seconds"] = time.time() - t0
        self.stats["nfp"] = len(self.cache._outer)
        return best

    def _score(self, lay):
        over = max(0.0, lay.w - self.max_w) + max(0.0, lay.h - self.max_h)
        sq = max(lay.w, lay.h) / max(min(lay.w, lay.h), 1e-9)
        return (round(over, 1), round(lay.area, 0), sq)

    def translations(self, best):
        """Parca basina (dx, dy) mm: orijinal konumdan grup cercevesine (kutu min = 0,0)."""
        mname, units, lay = best
        bb = self._bbox_of(units, lay.t)
        out = {}
        for u, (tx, ty) in lay.t.items():
            U = units[u]
            for p in U.members:
                ox, oy = U.offs[p]
                loc = np.array([(tx + ox - bb[0]) / SCALE, (ty + oy - bb[1]) / SCALE])
                out[p] = loc - self.geoms[p].bmin
        return out


def validate(pieces, trans, gap, tol=0.002):
    """Gercek egrilerle denetim. Egriler tol hatasiyla cokgene acilir; kirislerin egriye uzakligi en fazla tol
    oldugundan gercek mesafe >= olculen - 2*tol. Doner: (min_mesafe_alt_sinir, cakisma_sayisi, medyan_komsu)."""
    polys = [true_polygon(p, tol, *trans[i]) for i, p in enumerate(pieces)]
    if len(polys) < 2:
        return float("inf"), 0, float("nan")
    tree = STRtree(polys)
    mind = float("inf")
    overlaps = 0
    nn = []
    for i, pg in enumerate(polys):
        best = float("inf")
        for j in tree.query(pg.buffer(gap * 20)):
            if j == i:
                continue
            d = pg.distance(polys[j])
            if d == 0 and j > i and pg.intersection(polys[j]).area > 1e-9:
                overlaps += 1
            best = min(best, d)
            if j > i:
                mind = min(mind, d)
        if best < float("inf"):
            nn.append(best - 2 * tol)
    return mind - 2 * tol, overlaps, float(np.median(nn)) if nn else float("nan")


def squeeze(pieces, trans, gap, passes=3, tol=0.004, deadline=None):
    """Gercek egrilerle son sikistirma: her parca kaplama kutusunu buyutmeden asagi/sola,
    tum komsulara >= gap (+2*tol guvence) kalacak en uzak konuma tasinir (ikili arama)."""
    need = gap + 2 * tol + 0.002
    base = [true_polygon(p, tol) for p in pieces]
    t = {i: np.array(v, float) for i, v in trans.items()}
    n = len(pieces)

    def poly(i, d=(0.0, 0.0)):
        return shapely.affinity.translate(base[i], t[i][0] + d[0], t[i][1] + d[1])

    def bounds_all():
        b = np.array([poly(i).bounds for i in range(n)])
        return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()

    def ok(i, d, others):
        q = poly(i, d)
        for j in others.query(q.buffer(need)):
            if j != i and q.distance(cur[j]) < need:
                return False
        return True
    for _ in range(passes):
        moved = False
        x0, y0, x1, y1 = bounds_all()
        cur = [poly(i) for i in range(n)]
        tree = STRtree(cur)
        order = sorted(range(n), key=lambda i: (cur[i].bounds[1], cur[i].bounds[0]))
        for i in order:
            if deadline is not None and time.time() > deadline:
                break                        # yalniz iyilestirme: erken durmak guvenli
            for axis in (1, 0):
                b = poly(i).bounds
                smax = b[axis] - (y0 if axis == 1 else x0)
                if smax <= 0.01:
                    continue
                lo, hi = 0.0, smax
                d = np.zeros(2)
                d[axis] = -hi
                if ok(i, d, tree):
                    lo = hi
                else:
                    for _ in range(12):
                        mid = (lo + hi) / 2
                        d = np.zeros(2)
                        d[axis] = -mid
                        if ok(i, d, tree):
                            lo = mid
                        else:
                            hi = mid
                if lo > 0.01:
                    t[i][axis] -= lo
                    cur[i] = poly(i)
                    tree = STRtree(cur)
                    moved = True
        if not moved:
            break
    x0, y0, x1, y1 = bounds_all()
    return {i: v - (x0, y0) for i, v in t.items()}


def _bbox(pieces, trans, tol=0.02):
    b = np.array([true_polygon(p, tol, *trans[i]).bounds for i, p in enumerate(pieces)])
    return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()


def _nest_ordered(pieces, cfg, gap, max_w, max_h, links=None):
    """K13-K19 sirali yerlesim (varsayilan). Gercek egrilerle dogrulanir; olmazsa pay buyutulup yeniden denenir."""
    from .ordered import arrange
    t0 = time.time()
    for extra in (0.0, 0.05, 0.2):
        a = arrange(pieces, cfg, max_w, max_h, extra, links)
        mind, ov, med = validate(pieces, a["trans"], gap)
        if not ov and mind >= gap:
            break
    else:
        raise RuntimeError(f"Sirali yerlesim bosluk kosulunu saglamadi (min {mind:.3f} mm, cakisma {ov})")
    tr = {i: np.asarray(v, float) for i, v in a["trans"].items()}
    b = _bbox(pieces, tr)
    w, h = b[2] - b[0], b[3] - b[1]
    tr = {i: v - (b[0], b[1]) for i, v in tr.items()}
    over = max(0.0, w - (max_w or float("inf"))) + max(0.0, h - (max_h or float("inf")))
    st = {k: a[k] for k in ("rows", "words", "units", "ring_blocks", "decor_blocks", "candidates", "W", "decor_relaxed",
                            "marks_settled", "cluster_moves", "drawing_pieces") if k in a}
    st["seconds"] = time.time() - t0
    return dict(trans=tr, w=w, h=h, area=w * h, min_gap=mind, overlaps=ov, median_gap=med, mode="sirali",
                over=over, stats=st)


def nest_group(pieces, cfg, seed=1, max_w=None, max_h=None, links=None):
    """Grubu yerlestirir (yalniz oteleme). Doner: dict(trans, w, h, area, min_gap, overlaps, median_gap, mode, stats).
    Adaylar: NFP aramasi (+ gercek egri sikistirmasi) ve gecerliyse parcalarin orijinal dizilimi; en kucuk alan secilir."""
    gap = cfg["nesting"]["parca_boslugu_mm"]
    if len(pieces) == 1:
        b = _bbox(pieces, {0: (0.0, 0.0)})
        w, h = b[2] - b[0], b[3] - b[1]
        return dict(trans={0: np.array([-b[0], -b[1]])}, w=w, h=h, area=w * h, min_gap=float("inf"), overlaps=0,
                    median_gap=float("nan"), mode="tek_parca", stats={},
                    over=max(0.0, w - (max_w or float("inf"))) + max(0.0, h - (max_h or float("inf"))))
    if cfg["nesting"].get("mod", "sirali") == "sirali":
        return _nest_ordered(pieces, cfg, gap, max_w, max_h, links)
    cands = []
    t_start = time.time()
    T = cfg["nesting"]["sure_siniri_sn"]
    nst = Nester(pieces, cfg, rng_seed=seed, max_w=max_w, max_h=max_h)
    best = nst.run()
    if best is not None:
        tr = nst.translations(best)
        tr = squeeze(pieces, tr, gap, deadline=t_start + 0.9 * T - 0.1 * len(pieces))
        cands.append((best[0], tr))
    b0 = _bbox(pieces, {i: (0.0, 0.0) for i in range(len(pieces))})
    tr0 = {i: np.array([-b0[0], -b0[1]]) for i in range(len(pieces))}
    cands.append(("orijinal_dizilim", tr0))
    out = None
    for mode, tr in cands:
        mind, ov, med = validate(pieces, tr, gap)
        if ov or mind < gap:
            continue
        b = _bbox(pieces, tr)
        r = dict(trans=tr, w=b[2] - b[0], h=b[3] - b[1], area=(b[2] - b[0]) * (b[3] - b[1]),
                 min_gap=mind, overlaps=ov, median_gap=med, mode=mode, stats=dict(nst.stats))
        r["over"] = max(0.0, r["w"] - (max_w or float("inf"))) + max(0.0, r["h"] - (max_h or float("inf")))
        if out is None or (r["over"], r["area"]) < (out["over"], out["area"] - 1e-6):
            out = r
    if out is None:
        raise RuntimeError("Nesting: bosluk kosulunu saglayan yerlesim bulunamadi")
    return out
