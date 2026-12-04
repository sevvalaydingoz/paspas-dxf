"""Adim 4: renkler arasi ortak sinir agi ve Bezier oturtma (R05-R07).

Her sinir zinciri (iki bolgeyi ayiran kenar) bir kez cikarilir ve bir kez
Bezier'e oturtulur; iki komsu bolge ayni egriyi paylasir -> yuva/parca ofseti 0.
Koordinatlar TIFF piksel uzayindadir (x saga, y asagi); olcek sonra uygulanir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .bezier import end_tangents, fit_cubic, flatten, straight
from .regular import fit_regular


@dataclass
class Chain:
    left: int                  # zincir yonunde soldaki bolge
    right: int
    v0: int                    # baslangic kafes noktasi kimligi
    v1: int
    pts: np.ndarray            # iyilestirilmis noktalar (px)
    segs: list = field(default_factory=list)   # (4,2) Bezier'ler
    closed: bool = False
    width: float = 0.0         # kaynak gecis bandi genisligi (px)
    cracks: np.ndarray = None  # zinciri olusturan catlak kimlikleri
    regular: bool = False      # kenar duzeltme uygulandi mi
    smoothed: bool = False     # keskin kaynakta merdiven yumusatmasi (regular ile birlikte)


@dataclass
class Loop:
    region: int
    items: list                # [(chain_id, reversed)]
    signed_area: float = 0.0   # y-asagi piksel uzayinda; dis kontur < 0
    is_outer: bool = False


@dataclass
class Region:
    id: int
    label: int
    area_px: int
    bbox: tuple
    touches_frame: bool
    loops: list = field(default_factory=list)


@dataclass
class Vectorization:
    H: int
    W: int
    regions: list
    chains: list
    loops: list
    outside: int
    region_map: np.ndarray = None
    source_width: float = 0.0  # kaynak gecis bandi (px, uzunluk agirlikli medyan)


def _regions(label):
    H, W = label.shape
    rmap = np.full((H, W), -1, np.int32)
    regions = []
    nid = 0
    for k in np.unique(label):
        m = (label == k).astype(np.uint8)
        nl, L, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        sel = L > 0
        rmap[sel] = L[sel] - 1 + nid
        for i in range(1, nl):
            x, y, w, h, a = st[i]
            touches = x == 0 or y == 0 or x + w == W or y + h == H
            regions.append(Region(nid + i - 1, int(k), int(a), (int(x), int(y), int(w), int(h)), bool(touches)))
        nid += nl - 1
    return rmap, regions


def _corners(pts, k, ang_deg):
    n = len(pts)
    if n < 2 * k + 1:
        return []
    a = pts[: n - 2 * k]
    b = pts[k: n - k]
    c = pts[2 * k:]
    v1 = b - a
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = (n1 > 1e-9) & (n2 > 1e-9)
    cosv = np.where(ok, np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-12), 1.0)
    ang = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    idx = np.arange(k, n - k)
    cand = idx[ang > ang_deg]
    if len(cand) == 0:
        return []
    angs = ang[cand - k]
    out = []
    for i in np.argsort(-angs):
        c0 = cand[i]
        if all(abs(c0 - o) > k for o in out):
            out.append(int(c0))
    return sorted(out)


def _sharpen(pts, corners, k):
    """Kose noktasini, iki yandaki duzgun kenarlarin kesisimine tasir (en fazla 1,5 px)."""
    out = pts.copy()
    n = len(pts)
    for c in corners:
        a = pts[max(0, c - k - 2): c]
        b = pts[c + 1: min(n, c + k + 3)]
        if len(a) < 2 or len(b) < 2:
            continue
        da = a[-1] - a[0]
        db = b[-1] - b[0]
        if np.linalg.norm(da) < 1e-9 or np.linalg.norm(db) < 1e-9:
            continue
        # kenarlar yeterince duz mu
        def resid(seg, d):
            dn = d / np.linalg.norm(d)
            r = (seg - seg[0]) @ np.array([-dn[1], dn[0]])
            return np.abs(r).max()
        if resid(a, da) > 0.35 or resid(b, db) > 0.35:
            continue
        M = np.array([da, -db]).T
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        t = np.linalg.solve(M, b[0] - a[0])
        X = a[0] + t[0] * da
        if np.linalg.norm(X - pts[c]) <= 1.5:
            out[c] = X
    return out


SMOOTH_PASSES = 3


def _smooth(pts, keep):
    """[1,2,1]/4 suzgeci; kose ve dugum noktalari sabit kalir."""
    if len(pts) < 5:
        return pts
    s = pts.copy()
    for _ in range(SMOOTH_PASSES):
        t = s.copy()
        t[1:-1] = 0.25 * s[:-2] + 0.5 * s[1:-1] + 0.25 * s[2:]
        for i in keep:
            t[i] = pts[i]
        s = t
    return s


def _fit_open(pts, err, k, ang):
    cs = _corners(pts, k, ang)
    inner = [c for c in cs if 0 < c < len(pts) - 1]
    br = [0] + inner + [len(pts) - 1]
    pts = _sharpen(pts, inner, k)
    sm = _smooth(pts, br)
    segs = []
    for a, b in zip(br[:-1], br[1:]):
        sub = sm[a:b + 1]
        if len(sub) < 2:
            continue
        tl, tr = end_tangents(sub, k=min(k, len(sub) - 1))
        segs += fit_cubic(sub, tl, tr, err)
    return segs


def _fit_closed(pts, err, k, ang):
    """Kapali zincir (dugumsuz dongu). pts[0] == pts[-1] degil."""
    n = len(pts)
    ext = np.vstack([pts[-k:], pts, pts[:k]])
    cs = [c - k for c in _corners(ext, k, ang) if k <= c < n + k]
    if cs:
        s = cs[0]
        rot = np.vstack([pts[s:], pts[:s], pts[s:s + 1]])
        br_local = sorted({0, len(rot) - 1} | {(c - s) % n for c in cs})
        ext_r = np.vstack([rot[-k - 3:-1], rot, rot[1:k + 3]])
        shp = _sharpen(ext_r, [i + k + 2 for i in br_local[:-1]], k)[k + 2: k + 2 + len(rot)]
        shp[-1] = shp[0]
        rot = shp
        sm = _smooth(rot, br_local)
        segs = []
        for a, b in zip(br_local[:-1], br_local[1:]):
            sub = sm[a:b + 1]
            if len(sub) < 2:
                continue
            tl, tr = end_tangents(sub, k=min(k, len(sub) - 1))
            segs += fit_cubic(sub, tl, tr, err)
        return segs
    # kosesiz: iki yariya bol, birlesimlerde ortak teget
    sm = pts.copy()
    for _ in range(SMOOTH_PASSES):
        ext2 = np.vstack([sm[-1:], sm, sm[:1]])
        sm = 0.25 * ext2[:-2] + 0.5 * ext2[1:-1] + 0.25 * ext2[2:]
    h = n // 2
    def tan(i):
        v = sm[(i + 2) % n] - sm[(i - 2) % n]
        return v / max(np.linalg.norm(v), 1e-12)
    t0, th = tan(0), tan(h)
    a = np.vstack([sm[:h + 1]])
    b = np.vstack([sm[h:], sm[:1]])
    return fit_cubic(a, t0, -th, err) + fit_cubic(b, th, -t0, err)


RAMPA_TABAN = 0.05


def chain_widths(chains, regions, label, cov, crack_px, rgb=None, palette=None, maxd=20.0):
    """Zincir basina kaynak gecis bandi (rampa) genisligi (px).
    rgb ve palet verilirse: zincire en yakin her piksel, iki yandaki renk arasindaki konumu t ile olculur;
    dogrusal rampada toplam(max(0, min(t, 1-t) - taban)) = genislik * 0.2025. Tek pikselli kenar yumusatmada ~1,
    bulanik buyutulmus kaynakta buyutme oranina yakin. Aksi halde kaplama (cov) kullanilir."""
    H, W = label.shape
    owner = np.zeros((H, W), np.int32)
    for ci, c in enumerate(chains):
        if c.cracks is None or not len(c.cracks):
            continue
        for (yy, xx) in crack_px:
            y, x = yy[c.cracks], xx[c.cracks]
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            owner[y[ok], x[ok]] = ci + 1
    src = np.where(owner > 0, 0, 255).astype(np.uint8)
    dist, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(owner > 0)            # sifir pikseller tarama sirasinda 1..N etiketlenir
    zown = np.r_[0, owner[zy, zx]]
    near = zown[lab]
    sel = (dist <= maxd) & (near > 0)
    ys, xs = np.nonzero(sel)
    nr = near[ys, xs]
    if rgb is not None and palette is not None:
        pal = np.asarray(palette, np.float32)
        nreg = len(regions)
        rl = np.array([r.label for r in regions] + [0])
        ca = np.zeros((len(chains) + 1, 3), np.float32)
        cb = np.zeros((len(chains) + 1, 3), np.float32)
        for ci, c in enumerate(chains):
            la = rl[c.left] if c.left < nreg else rl[c.right]
            lb = rl[c.right] if c.right < nreg else rl[c.left]
            ca[ci + 1], cb[ci + 1] = pal[la], pal[lb]
        A, B = ca[nr], cb[nr]
        v = A - B
        vv = np.maximum((v * v).sum(1), 1e-6)
        q = rgb[ys, xs].astype(np.float32) - B
        t = (q * v).sum(1) / vv
        perp = np.sqrt(np.maximum((q * q).sum(1) - t * t * vv, 0)) / np.sqrt(vv)
        t = np.clip(t, 0, 1)
        m = np.maximum(0.0, np.minimum(t, 1 - t) - RAMPA_TABAN) / 0.2025
        m = np.where(perp <= 0.25, m, 0.0)      # ucuncu bir renge ait pikseller sayilmaz
    else:
        c_ = cov[ys, xs]
        m = 4.0 * np.minimum(c_, 1.0 - c_)
    cnt = np.bincount(nr, weights=m, minlength=len(chains) + 1)
    out = np.zeros(len(chains))
    for ci, c in enumerate(chains):
        p = c.pts
        if len(p) < 3:
            continue
        q = p if not c.closed else np.vstack([p, p[:1]])
        k = np.ones(5) / 5.0
        if len(q) > 6:
            q = np.c_[np.convolve(q[:, 0], k, "valid"), np.convolve(q[:, 1], k, "valid")]
        Lc = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        out[ci] = cnt[ci + 1] / max(Lc, 1.0)
    return out


def vectorize(label, cov, other, cfg, rgb=None, palette=None) -> Vectorization:
    vc = cfg["vektor"]
    err, k, ang = vc["bezier_hata_px"], vc["kose_pencere_px"], vc["kose_aci_derece"]
    H, W = label.shape
    rmap, regions = _regions(label)
    OUT = len(regions)
    Rp = np.full((H + 2, W + 2), OUT, np.int32)
    Rp[1:-1, 1:-1] = rmap
    W3 = W + 3
    # yatay catlaklar: kafes satiri i, (i,j)->(i,j+1); sol(dogu yonunde)=ust piksel
    hd = Rp[:-1, :] != Rp[1:, :]
    hi, hj = np.nonzero(hd)
    hi = hi + 1
    # dikey catlaklar: kafes sutunu j, (i,j)->(i+1,j); sol(guney yonunde)=dogu pikseli
    vd = Rp[:, :-1] != Rp[:, 1:]
    vi, vj = np.nonzero(vd)
    vj = vj + 1
    nh, nv = len(hi), len(vi)
    E = nh + nv
    ea = np.r_[hi * W3 + hj, vi * W3 + vj]
    eb = np.r_[hi * W3 + hj + 1, (vi + 1) * W3 + vj]
    eleft = np.r_[Rp[hi - 1, hj], Rp[vi, vj]]
    eright = np.r_[Rp[hi, hj], Rp[vi, vj - 1]]
    # piksel (dolgusuz koordinat) ve orta nokta (px)
    lp_y = np.r_[hi - 2, vi - 1]; lp_x = np.r_[hj - 1, vj - 1]
    rp_y = np.r_[hi - 1, vi - 1]; rp_x = np.r_[hj - 1, vj - 2]
    mid = np.c_[np.r_[hj - 0.5, vj - 1.0], np.r_[hi - 1.0, vi - 0.5]]
    nrm = np.r_[np.tile([0.0, 1.0], (nh, 1)), np.tile([-1.0, 0.0], (nv, 1))] if E else np.zeros((0, 2))
    # piksel alti iyilestirme: d = kaplama_sol(p) + kaplama_sol(q) - 1
    labf = label
    def safe(yy, xx):
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        return ok, np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)
    okp, py, px = safe(lp_y, lp_x)
    okq, qy, qx = safe(rp_y, rp_x)
    Llab = np.where(okp, labf[py, px].astype(np.int32), -1)
    cAp = np.where(okp, cov[py, px], 0.0)
    cAq = np.where(okq & (other[qy, qx].astype(np.int32) == Llab), 1.0 - cov[qy, qx], 0.0)
    d = np.clip(cAp + cAq - 1.0, -0.5, 0.5)
    d = np.where(okp & okq, d, 0.0)
    rpt = mid + nrm * d[:, None]
    # kafes noktasi -> catlaklar (CSR)
    ends = np.r_[ea, eb]
    eids = np.r_[np.arange(E), np.arange(E)]
    order = np.argsort(ends, kind="stable")
    ends_s, eids_s = ends[order], eids[order]
    uv, start, cnt = np.unique(ends_s, return_index=True, return_counts=True)
    deg = dict(zip(uv.tolist(), cnt.tolist()))
    inc = {}
    for v, s, c in zip(uv.tolist(), start.tolist(), cnt.tolist()):
        inc[v] = eids_s[s:s + c].tolist()
    ea_l, eb_l = ea.tolist(), eb.tolist()
    el_l, er_l = eleft.tolist(), eright.tolist()
    used = bytearray(E)
    chains = []

    def vxy(v):
        return np.array([v % W3 - 1.0, v // W3 - 1.0])

    def trace(v_start, e0):
        seq = []
        v = v_start
        e = e0
        while True:
            fwd = ea_l[e] == v
            used[e] = 1
            seq.append((e, fwd))
            w = eb_l[e] if fwd else ea_l[e]
            if w == v_start and deg[w] == 2:
                return seq, w, True
            if deg[w] != 2:
                return seq, w, False
            a, b = inc[w]
            e = b if a == e else a
            v = w

    nodes = [v for v, c in deg.items() if c >= 3]
    for v in nodes:
        for e in inc[v]:
            if used[e]:
                continue
            seq, w, _ = trace(v, e)
            e0, f0 = seq[0]
            left, right = (el_l[e0], er_l[e0]) if f0 else (er_l[e0], el_l[e0])
            pts = [vxy(v)] + [rpt[ei] for ei, _ in seq] + [vxy(w)]
            chains.append(Chain(left, right, v, w, np.array(pts), cracks=np.array([ei for ei, _ in seq])))
    for e in range(E):
        if used[e]:
            continue
        v = ea_l[e]
        seq, w, closed = trace(v, e)
        e0, f0 = seq[0]
        left, right = (el_l[e0], er_l[e0]) if f0 else (er_l[e0], el_l[e0])
        pts = np.array([rpt[ei] for ei, _ in seq])
        chains.append(Chain(left, right, v, v, pts, closed=True, cracks=np.array([ei for ei, _ in seq])))
    # Bezier oturtma (dis cerceve zincirleri haric)
    mode = vc.get("kenar_duzeltme", "otomatik")
    snap = float(vc.get("duzeltme_eksen_derece", 1.0))
    ws = (chain_widths(chains, regions, label, cov, [(lp_y, lp_x), (rp_y, rp_x)], rgb, palette)
          if mode != "kapali" else None)
    thr = float(vc.get("duzeltme_esik_px", 3.5))
    img_w = 0.0
    if ws is not None:
        inner = [(ws[i], len(c.pts)) for i, c in enumerate(chains) if c.left != OUT and c.right != OUT and len(c.pts) > 2]
        if inner:
            a = np.array(inner)
            o = np.argsort(a[:, 0])
            cw = np.cumsum(a[o, 1])
            img_w = float(a[o, 0][np.searchsorted(cw, cw[-1] / 2.0)])   # uzunluk agirlikli medyan
        if img_w >= float(vc.get("duzeltme_goruntu_esik_px", 3.0)):
            thr = float(vc.get("duzeltme_alt_esik_px", 2.0))         # kaynak genel olarak bulanik
    # keskin (kenar yumusatmasiz) kaynakta sinir piksel merdivenini izler: 72 DPI'da 1 px ~0,35 mm'lik basamaklar
    # cizgide dalga olarak gorunur. Bu zincirler de duzeltilir; merdiven, en az keskin_kenar_px genisliginde bir
    # belirsizlik bandi sayilir (once/sonra sapma siniri daha siki).
    sharp_w = float(vc.get("keskin_kenar_px", 0.0)) if mode != "kapali" else 0.0
    for ci, c in enumerate(chains):
        if c.left == OUT or c.right == OUT:
            c.segs = [straight(c.pts[i], c.pts[i + 1]) for i in range(len(c.pts) - 1)] if not c.closed else []
            continue
        if ws is not None:
            c.width = float(ws[ci])
            if c.width >= thr:
                wf, sharp = c.width, False
            else:                                             # kucuk sekil (goz, nokta) az yumusatilir
                ext = float(np.ptp(c.pts, axis=0).max()) if len(c.pts) > 1 else 0.0
                wf, sharp = max(c.width, min(sharp_w, float(vc.get("keskin_boyut_kat", 0.12)) * ext)), True
            if c.width >= thr or sharp_w > 0:
                # keskin kaynakta guvenlik denetimini gecemeyen zincir daha az yumusatmayla yeniden denenir
                tries = [wf] if not sharp else [v for v in (wf, 0.75 * wf, 0.5 * wf) if v >= min(wf, 1.5)]
                done = False
                for wt in tries:
                    try:
                        segs = fit_regular(c.pts, c.closed, wt, snap, straight_runs=sharp, curve_tol=err if sharp else None)
                    except Exception:
                        segs = None
                    if segs and _regular_ok(c, segs, wt if sharp else None, vc if sharp else None):
                        c.segs = segs
                        c.regular = True
                        c.smoothed = sharp
                        done = True
                        break
                if done:
                    continue
        _std_fit(c, err, k, ang)
    vec = Vectorization(H, W, regions, chains, [], OUT, rmap)
    vec.source_width = img_w
    _build_loops(vec)
    _check_regular_regions(vec, err, k, ang)
    return vec


def _std_fit(c, err, k, ang):
    c.segs = _fit_closed(c.pts, err, k, ang) if c.closed else _fit_open(c.pts, err, k, ang)
    c.regular = False
    c.smoothed = False


def _regular_ok(c, segs, w_sharp=None, vc=None):
    """Duzeltilmis egri ham sinirdan kopmamali: her ham nokta egriye en fazla max(2, 1.5 w) px, egri de
    ham sinira en fazla max(3, 5.5 w) px uzak olabilir (kose sivriltme payi). (ham->egri 1,5 w: kaynaktaki
    hafif siskinlik duz cizgiye cekilebilir; dar yarik gibi gercek kayiplar bunun cok ustundedir.) Aksi halde dar bir girinti
    kapanmis ya da bicim bozulmus olabilir; zincir standart oturtmaya doner."""
    from scipy.spatial import cKDTree
    P = flatten(segs, 0.1)
    if len(P) < 2:
        return False
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    m = np.maximum(np.ceil(L / 0.5).astype(int), 1)
    dense = np.vstack([P[i] + np.outer(np.arange(m[i]) / m[i], d[i]) for i in range(len(d))] + [P[-1:]])
    d1, _ = cKDTree(dense).query(c.pts)
    d2, _ = cKDTree(c.pts).query(dense)
    if w_sharp is not None:                                   # keskin kaynak: merdiven basamagi kadar sapma
        if not (d1.max() <= max(1.2, float(vc.get("keskin_sapma_kat", 0.75)) * w_sharp)
                and d2.max() <= max(2.5, float(vc.get("keskin_kose_kat", 1.5)) * w_sharp)):
            return False
        if c.closed and len(c.pts) > 2:                       # kapali sekil alanini korumali (goz, delik)
            def area(Q):
                return 0.5 * abs(float(np.dot(Q[:, 0], np.roll(Q[:, 1], 1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], 1))))
            a0 = area(np.asarray(c.pts, float))
            if a0 > 0 and abs(area(P) - a0) > float(vc.get("keskin_alan_payi", 0.06)) * a0:
                return False
        return True
    if d1.max() > max(2.0, 1.5 * c.width):
        return False
    return bool(d2.max() <= max(3.0, 5.5 * c.width))


def _check_regular_regions(vec, err, k, ang):
    """Duzeltme sonrasi bir halka kendini keserse, ayni bolgenin iki deligi (komsu harfler) cakisirsa ya da
    bir delik dis konturdan tasarsa, ilgili halkalarin duzeltilmis zincirleri standart oturtmaya doner."""
    from shapely.geometry import LinearRing, Polygon, box
    from shapely.strtree import STRtree
    frame = box(-2, -2, vec.W + 2, vec.H + 2)
    for _ in range(3):
        bad = set()
        for reg in vec.regions:
            lps = [vec.loops[i] for i in reg.loops]
            if not any(vec.chains[ci].regular for lp in lps for ci, _ in lp.items):
                continue
            outs = [lp for lp in lps if lp.is_outer]
            holes = [lp for lp in lps if not lp.is_outer]
            shell = None
            if len(outs) == 1 and not reg.touches_frame:
                r = flatten(loop_segments(vec, outs[0]), 0.1)
                if len(r) >= 4:
                    if LinearRing(r).is_simple:
                        shell = Polygon(r)
                    else:
                        bad.add(id(outs[0]))
            if shell is None:
                shell = frame
            hp, hl = [], []
            for lp in holes:
                r = flatten(loop_segments(vec, lp), 0.1)
                if len(r) < 4 or not LinearRing(r).is_simple:
                    bad.add(id(lp))
                    continue
                hp.append(Polygon(r))
                hl.append(lp)
            for g, lp in zip(hp, hl):
                if g.difference(shell).area > 0.05:
                    bad.add(id(lp))
                    if outs:
                        bad.add(id(outs[0]))
            if len(hp) > 1:
                tree = STRtree(hp)
                for i, g in enumerate(hp):
                    for j in tree.query(g):
                        if j > i and g.intersection(hp[j]).area > 0.05:
                            bad.add(id(hl[i]))
                            bad.add(id(hl[j]))
        if not bad:
            return
        chains = {ci for lp in vec.loops if id(lp) in bad for ci, _ in lp.items if vec.chains[ci].regular}
        if not chains:
            return
        for ci in chains:
            _std_fit(vec.chains[ci], err, k, ang)


def _dir_at(c: Chain, at_start: bool, rev: bool):
    """Zincirin bir ucundaki cikis yonu (kafes adimi)."""
    p = c.pts
    if not rev:
        a, b = (p[0], p[1]) if at_start else (p[-1], p[-2])
    else:
        a, b = (p[-1], p[-2]) if at_start else (p[0], p[1])
    return b - a


def _build_loops(vec: Vectorization):
    """Her bolge icin, bolge solda kalacak sekilde zincirleri dongulere bagla."""
    OUT = vec.outside
    halves = []   # (chain, rev, region_on_left, v_from, v_to)
    for ci, c in enumerate(vec.chains):
        if c.closed:
            if c.left != OUT:
                halves.append((ci, False, c.left, None, None))
            if c.right != OUT:
                halves.append((ci, True, c.right, None, None))
            continue
        halves.append((ci, False, c.left, c.v0, c.v1))
        halves.append((ci, True, c.right, c.v1, c.v0))
    by_start = {}
    for h in halves:
        if h[3] is not None:
            by_start.setdefault((h[2], h[3]), []).append(h)
    used = set()
    loops = []
    for h in halves:
        key = (h[0], h[1])
        if key in used or h[2] == OUT:
            continue
        region = h[2]
        if h[3] is None:
            used.add(key)
            loops.append(Loop(region, [(h[0], h[1])]))
            continue
        items = []
        cur = h
        ok = True
        while True:
            used.add((cur[0], cur[1]))
            items.append((cur[0], cur[1]))
            v = cur[4]
            cands = [x for x in by_start.get((region, v), []) if (x[0], x[1]) not in used or (x[0], x[1]) == (h[0], h[1])]
            if not cands:
                ok = False
                break
            if len(cands) > 1:
                din = -_dir_at(vec.chains[cur[0]], at_start=False, rev=cur[1])   # gelen yon
                def turn(x):
                    dout = _dir_at(vec.chains[x[0]], at_start=True, rev=x[1])
                    # y-asagi uzayda bolge solda -> en cok sola donus (ekranda saat yonu tersi)
                    cr = din[0] * dout[1] - din[1] * dout[0]
                    dt = din[0] * dout[0] + din[1] * dout[1]
                    return np.arctan2(cr, dt)
                cands.sort(key=turn)
            nxt = cands[0]
            if (nxt[0], nxt[1]) == (h[0], h[1]):
                break
            cur = nxt
        if ok:
            loops.append(Loop(region, items))
    for li, lp in enumerate(loops):
        P = loop_points(vec, lp)
        x, y = P[:, 0], P[:, 1]
        lp.signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        lp.is_outer = lp.signed_area < 0
        vec.regions[lp.region].loops.append(li)
    vec.loops = loops


def loop_segments(vec: Vectorization, lp: Loop):
    segs = []
    for ci, rev in lp.items:
        s = vec.chains[ci].segs
        if rev:
            segs += [b[::-1].copy() for b in s[::-1]]
        else:
            segs += [b.copy() for b in s]
    return segs


def loop_points(vec: Vectorization, lp: Loop):
    pts = []
    for ci, rev in lp.items:
        p = vec.chains[ci].pts
        pts.append(p[::-1] if rev else p)
    return np.vstack(pts)
