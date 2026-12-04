"""Kenar duzeltme: bulanik / dusuk cozunurluklu kaynaktan buyutulmus TIFF'lerde dalgali kenarlari
duz cizgi, keskin kose ve puruzsuz egriye cevirir (CorelDRAW'da elle cizilmis gibi).

Olcek, kaynagin gecis bandi genisligi w'dir (px): bulaniklik ne kadar genisse duzeltme o kadar genis
olcekte yapilir. Temiz kaynaklarda (w kucuk) bu modul kullanilmaz; vectorize mevcut oturtmayi kullanir.
Iki bolge ayni zinciri paylastigi icin sonuc yine sifir ofsetlidir (K4); dugum noktalari sabit kalir.
"""
from __future__ import annotations

import numpy as np

from .bezier import fit_cubic, straight

# katsayilar (w cinsinden)
ON_YUMUSATMA = 0.35     # kose arama oncesi yumusatma sigma'si
KOSE_OLCEK = 1.5        # kose arama penceresi (her yan)
KOSE_ACI = 30.0         # derece (genis acili gercek koseler de bulunsun; tumsekleri alttaki suzgecler eler)
KOSE_ORAN = 1.5         # aci(2L) / aci(L) bu degerden kucukse kose (yay degil)
KOSE_SUREKLILIK = 0.6   # aci(2L) / aci(L) bundan kucukse tumsek (donus genis olcekte sonuyor), kose degil
KOSE_EGRI_ACI = 60.0    # iki yani da egri olan kose ancak bu kadar keskinse kalir (yaprak ucu); O/G'deki kirik silinir
KOSE_KARMA_ACI = 45.0   # bir yani duz bir yani egri olan kose ancak bu kadar keskinse kalir (O'daki duzlugun ucu silinir)
YUVARLAMA = 1.2         # kosedeki yuvarlanmis bolge (oturtmada dislanir)
CIZGI_TOL = 0.75        # duz cizgi toleransi (ham noktalar; basamak/tumsek genligi)
CIZGI_TOL_YUM = 0.25    # duz cizgi toleransi (yumusatilmis noktalar; yay ile duz kenari ayirir)
CIZGI_GORELI = 0.015    # uzun kenarda yumusatilmis tolerans en fazla uzunlugun %1,5i (fark edilmeyen sehim)
CIZGI_MIN = 2.0         # duz cizgi en az bu uzunlukta
KISA_ARALIK = 2.0       # komsu araligi bundan kisa olan zayif koseler (basamak) silinir
EGRI_TOL = 0.35         # Bezier toleransi
EGRI_YUMUSATMA = 0.8    # egri yumusatma sigma'si
KESISIM_KAT = 1.2       # duz-duz kosede tasima siniri = KESISIM_KAT * w / sin(ic aci / 2)
KESISIM_MAKS = 5.0


def _resample(P, closed, ds=1.0):
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = s[-1]
    if L <= 1e-9:
        return P.copy()
    n = max(int(round(L / ds)), 8 if closed else 2)
    t = np.linspace(0, L, n, endpoint=False) if closed else np.linspace(0, L, n + 1)
    return np.c_[np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])]


def _gauss(P, sigma, closed):
    n = len(P)
    if sigma < 0.3 or n < 4:
        return P.copy()
    r = int(np.ceil(3 * sigma))
    r = min(r, n // 2 - 1) if closed else min(r, n - 2)
    if r < 1:
        return P.copy()
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    if closed:
        ext = np.vstack([P[-r:], P, P[:r]])
    else:
        ext = np.vstack([2 * P[0] - P[1:r + 1][::-1], P, 2 * P[-1] - P[-r - 1:-1][::-1]])
    out = np.c_[np.convolve(ext[:, 0], k, "valid"), np.convolve(ext[:, 1], k, "valid")]
    if not closed:
        out[0], out[-1] = P[0], P[-1]
    return out


def _turn(G, L, closed):
    """Her noktada, L ornek oncesi ve sonrasi kirislerin arasindaki aci (derece)."""
    n = len(G)
    ang = np.zeros(n)
    if closed:
        if n < 4 * L + 4:
            return ang
        a = G - np.roll(G, L, axis=0)
        b = np.roll(G, -L, axis=0) - G
        idx = np.arange(n)
    else:
        if n < 2 * L + 1:
            return ang
        idx = np.arange(L, n - L)
        a = G[idx] - G[idx - L]
        b = G[idx + L] - G[idx]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    c = np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-12)
    ang[idx] = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return ang


def _corners(G, w, closed):
    n = len(G)
    L = max(2, int(round(KOSE_OLCEK * w)))
    t1 = _turn(G, L, closed)
    t2 = _turn(G, 2 * L, closed)
    ok = (t1 >= KOSE_ACI) & (t2 <= KOSE_ORAN * t1) & (t2 >= KOSE_SUREKLILIK * t1)
    cand = np.nonzero(ok)[0]
    out = []
    for i in cand[np.argsort(-t1[cand])]:
        far = True
        for o in out:
            d = abs(int(i) - o)
            if closed:
                d = min(d, n - d)
            if d <= L:
                far = False
                break
        if far:
            out.append(int(i))
    if not closed:
        out = [c for c in out if L <= c <= n - 1 - L]
    out = sorted(out)
    # basamak / kucuk girinti: komsu araligi kisa olan en zayif koseyi sil, tekrarla
    smin = KISA_ARALIK * w
    while out:
        if closed:
            if len(out) == 1:
                break
            gaps = [((out[(i + 1) % len(out)] - out[i]) % n) for i in range(len(out))]
            short = [min(gaps[i - 1], gaps[i]) for i in range(len(out))]
        else:
            b = [0] + out + [n - 1]
            short = [min(b[i + 1] - b[i], b[i + 2] - b[i + 1]) for i in range(len(out))]
        bad = [i for i in range(len(out)) if short[i] < smin]
        if not bad:
            break
        j = min(bad, key=lambda i: t1[out[i]])
        out.pop(j)
    return out


def _line_fit(P):
    c = P.mean(axis=0)
    if len(P) < 2:
        return c, np.array([1.0, 0.0]), 0.0
    u, s, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0]
    r = (P - c) @ np.array([-d[1], d[0]])
    return c, d, float(np.abs(r).max())


def _snap(d, deg):
    if deg <= 0:
        return d
    a = np.degrees(np.arctan2(d[1], d[0])) % 180.0
    for ax in (0.0, 90.0, 180.0):
        if abs(a - ax) <= deg:
            t = np.radians(ax)
            v = np.array([np.cos(t), np.sin(t)])
            return v if v @ d >= 0 else -v
    return d


def _intersect(c1, d1, c2, d2):
    M = np.array([d1, -d2]).T
    if abs(np.linalg.det(M)) < 1e-9:
        return None
    t = np.linalg.solve(M, c2 - c1)
    return c1 + t[0] * d1


def _turn_signed(d1, d2, info, j, k2):
    """Kosedeki donus acisi (derece, 0-180): aralik yonleri gidis yonune cevrilerek."""
    a = info[j]["S"][-1] - info[j]["S"][0]
    b = info[k2]["S"][-1] - info[k2]["S"][0]
    u = d1 if d1 @ a >= 0 else -d1
    v = d2 if d2 @ b >= 0 else -d2
    return np.degrees(np.arccos(np.clip(float(u @ v), -1, 1)))


def _angle(d1, d2):
    c = abs(float(d1 @ d2)) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _span_line(S, w, ea, eb, sig, tol_line):
    """Aralik duz bir kenar mi? Ham noktalar tol_line icinde ve yumusatilmis noktalar (yay ile ayirmak icin)
    dar tolerans icinde olmali. Doner: (duz_mu, merkez, yon)."""
    c, d = S.mean(axis=0), S[-1] - S[0]
    if len(S) < 6 * w:
        # kisa aralik (pah, cubuk ucu): kose yuvarlamasi icin daha dar dislama; yumusatma uclari bozdugu icin
        # yalniz ham noktalar, daha siki esikle
        if len(S) < 8:
            return False, c, d
        k = max(1, len(S) // 5)
        inner = S[min(ea, k): len(S) - min(eb, k)]
        c, d, res = _line_fit(inner)
        return bool(res <= max(0.6, 0.35 * w)), c, d
    if len(S) - ea - eb < 3 or len(S) < CIZGI_MIN * w:
        return False, c, d
    inner = S[ea: len(S) - eb]
    c, d, res = _line_fit(inner)
    Sm = _gauss(S, sig, False)[ea: len(S) - eb]
    res_s = np.abs((Sm - c) @ np.array([-d[1], d[0]])).max()
    # duz kenar ileri gider: kiris ~ yay uzunlugu (geri donen / sac tokasi bicimli aralik duz degildir)
    arc = float(np.linalg.norm(np.diff(Sm, axis=0), axis=1).sum())
    chord = float(np.linalg.norm(Sm[-1] - Sm[0]))
    if arc <= 1e-9 or chord < 0.97 * arc:
        return False, c, d
    tol_s = max(0.5, CIZGI_TOL_YUM * w, CIZGI_GORELI * chord)
    return bool(res <= max(tol_line, tol_s) and res_s <= tol_s), c, d


def _merge_collinear(R, cs, closed, w, e, sig, tol_line, max_run=3):
    """Kaldirildiginda iki yani birlikte duz bir kenar olusturan koseleri (basamak) kaldirir.
    Once tek kose, olmazsa art arda 2-3 kose birlikte denenir."""
    n = len(R)
    cs = list(cs)
    changed = True
    while changed and cs:
        changed = False
        for r in range(1, max_run + 1):
            best = None
            m = len(cs)
            for i in range(m):
                if closed:
                    if m - r < 2:
                        break
                    a, b = cs[i - 1], cs[(i + r) % m]
                    idx = np.arange(a, a + (b - a) % n + 1) % n
                    ea = eb = e
                else:
                    if i + r > m:
                        break
                    a = cs[i - 1] if i > 0 else 0
                    b = cs[i + r] if i + r < m else n - 1
                    idx = np.arange(a, b + 1)
                    ea = 0 if a == 0 else e
                    eb = 0 if b == n - 1 else e
                ok, c, d = _span_line(R[idx], w, ea, eb, sig, tol_line)
                if ok:
                    inner = R[idx][ea: len(idx) - eb]
                    res = np.abs((inner - c) @ np.array([-d[1], d[0]])).max()
                    if best is None or res < best[0]:
                        best = (res, i)
            if best is not None:
                i = best[1]
                drop = {(i + k) % len(cs) for k in range(r)}
                cs = [c for j, c in enumerate(cs) if j not in drop]
                changed = True
                break
    return cs


def _drop_soft_curve_corners(R, G, cs, closed, w, e, sig, tol_line):
    """Kaynaktaki tumsek/duzlukten gelen yumusak koseleri siler (en zayifindan baslayarak): iki yani egri ve donusu
    KOSE_EGRI_ACI'dan yumusak, ya da bir yani duz bir yani egri ve donusu KOSE_KARMA_ACI'dan yumusak koseler
    (O, G, D'deki kirik). Iki yani duz koseler (A, M, E) ve keskin uclar kalir."""
    n = len(R)
    L = max(2, int(round(KOSE_OLCEK * w)))
    t1 = _turn(G, L, closed)
    cs = list(cs)

    def span_is_line(a, b):
        if closed:
            idx = np.arange(a, a + (b - a) % n + 1) % n
            ea = eb = e
        else:
            idx = np.arange(a, b + 1)
            ea = 0 if a == 0 else e
            eb = 0 if b == n - 1 else e
        return _span_line(R[idx], w, ea, eb, sig, tol_line)[0]
    while cs:
        m = len(cs)
        weak = []
        for i in range(m):
            if closed:
                if m < 2:
                    a, b = cs[i], cs[i]
                    left = right = span_is_line(a, a + n - 1) if m == 1 else False
                else:
                    left = span_is_line(cs[i - 1], cs[i])
                    right = span_is_line(cs[i], cs[(i + 1) % m])
            else:
                a = cs[i - 1] if i > 0 else 0
                b = cs[i + 1] if i + 1 < m else n - 1
                left, right = span_is_line(a, cs[i]), span_is_line(cs[i], b)
            nl = int(bool(left)) + int(bool(right))
            if (nl == 0 and t1[cs[i]] < KOSE_EGRI_ACI) or (nl == 1 and t1[cs[i]] < KOSE_KARMA_ACI):
                weak.append(i)
        if not weak:
            break
        cs.pop(min(weak, key=lambda i: t1[cs[i]]))
    return cs


DUZ_PARCA_MIN = 10.0     # egri araligi icindeki duz bolum en az max(20 px, 10 w) uzunlukta
DUZ_PARCA_TOL = 0.08     # duz bolum toleransi (yumusatilmis noktalar): max(0,3 px, 0,08 w)
DUZ_BIRLESTIR_DERECE = 1.5   # ayni dogrultudaki ardisik duz bolumler (kaynakta 1 px kayma) tek cizgi olur...
DUZ_BIRLESTIR_TOL = 2.5      # ...birlesik bolum toleransi bu kat ile sinirli
PURUZ_KAT = 3.0          # keskin kaynakta egri toleransi: puruz (ham ile yumusatilmis sinir farkinin %90'i) x bu kat


def _straight_runs(P, w):
    """Egri araligi icinde uzun duz bolumler (harf govdesi gibi): (bas, son) indeksleri. Yumusatma, duz govde ile
    omuz egrisini tek egriye cevirip govdeyi bukmesin diye bu bolumler duz cizgi olarak oturtulur."""
    n = len(P)
    Lmin = int(max(20, DUZ_PARCA_MIN * w))
    tol = max(0.3, DUZ_PARCA_TOL * w)

    def res(Q):
        c, d, _ = _line_fit(Q)
        q = Q - c
        return float(np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]).max())
    runs, i = [], 0
    while i + Lmin <= n:
        if res(P[i:i + Lmin]) > tol:
            i += max(1, Lmin // 6)
            continue
        j = i + Lmin
        while j < n and res(P[i:j + 1]) <= tol:
            j += 1
        runs.append((i, j - 1))
        i = j
    # ayni dogrultuda ardisik bolumler arasina basamak girmesin (kaynaktaki 1 px'lik kayma): birlestirilir.
    # Egride ardisik bolumlerin dogrultusu doner, birlesmez.
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= Lmin:
            a0, b0 = merged[-1]
            d0, d1 = _line_fit(P[a0:b0 + 1])[1], _line_fit(P[a:b + 1])[1]
            if abs(float(d0 @ d1)) >= np.cos(np.radians(DUZ_BIRLESTIR_DERECE)) and res(P[a0:b + 1]) <= DUZ_BIRLESTIR_TOL * tol:
                merged[-1] = (a0, b)
                continue
        merged.append((a, b))
    return merged


def _curve_with_lines(P, tl, tr, w, tol_curve, snap_deg):
    """P (yumusatilmis, uclari sabit) egrisini, icindeki uzun duz bolumleri duz cizgi yaparak oturtur;
    duz bolum ile egri birlesimleri teget surekli."""
    runs = _straight_runs(P, w)
    if not runs:
        return fit_cubic(P, tl, tr, tol_curve, allow_straight=False)
    pieces, last, last_t = [], 0, tl
    for a, b in runs:
        Q = P[a:b + 1]
        c, d, _ = _line_fit(Q)
        if np.dot(d, Q[-1] - Q[0]) < 0:
            d = -d
        if snap_deg > 0:
            ext = float(np.ptp((Q - c) @ d))
            d2 = _snap(d, max(snap_deg, min(4.0, np.degrees(np.arctan2(0.3 * w, max(ext, 1e-6))))))
            if np.dot(d2, d) < 0:
                d2 = -d2
            d = d2
        A = c + ((Q[0] - c) @ d) * d if a > 0 else P[0]
        B = c + ((Q[-1] - c) @ d) * d if b < len(P) - 1 else P[-1]
        if a > 0:
            C = np.vstack([P[last:a], A]) if a - last >= 1 else np.vstack([P[last], A])
            C[0] = P[last] if last == 0 else C[0]
            pieces.append(("c", C, last_t, -d))
        pieces.append(("l", A, B))
        last, last_t = b, d
        P = P.copy()
        P[b] = B
    if last < len(P) - 1:
        pieces.append(("c", P[last:], last_t, tr))
    segs = []
    for pc in pieces:
        if pc[0] == "l":
            segs.append(straight(pc[1], pc[2]))
        else:
            C = pc[1]
            if len(C) < 3:
                segs.append(straight(C[0], C[-1]))
            else:
                segs += fit_cubic(C, pc[2], pc[3], tol_curve, allow_straight=False)
    for i in range(len(segs) - 1):
        segs[i + 1][0] = segs[i][3]
    return segs


def fit_regular(pts, closed, w, snap_deg=1.0, straight_runs=False, curve_tol=None):
    """pts: ham sinir noktalari (px). Acik zincirde ilk ve son nokta sabit dugumdur. Doner: Bezier listesi.
    curve_tol: verilirse (keskin kaynak) egri toleransi sinirdaki olculen puruze gore secilir: temiz kenarda
    bu deger (standart Bezier toleransi; daire yuvarlak kalir), merdivenli / puruzlu kenarda PURUZ_KAT x puruz,
    en fazla belirsizlik genisligine bagli tolerans (dalga izlenmez)."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return [straight(pts[0], pts[-1])] if not closed and len(pts) >= 2 else []
    R = _resample(_gauss(pts, 0.7, closed), closed)
    if not closed:
        R[0], R[-1] = pts[0], pts[-1]
    n = len(R)
    G = _gauss(R, ON_YUMUSATMA * w, closed)
    cs = _corners(G, w, closed)
    e = max(1, int(np.ceil(YUVARLAMA * w)))
    tol_line = max(0.6, CIZGI_TOL * w)
    tol_curve = max(0.6, EGRI_TOL * w)
    if curve_tol is not None:
        puruz = float(np.percentile(np.linalg.norm(R - _gauss(R, EGRI_YUMUSATMA * w, closed), axis=1), 90))
        tol_curve = min(max(curve_tol, PURUZ_KAT * puruz), tol_curve)
    sig = EGRI_YUMUSATMA * w
    cs = _merge_collinear(R, cs, closed, w, e, sig, tol_line)
    cs = _drop_soft_curve_corners(R, G, cs, closed, w, e, sig, tol_line)

    if closed and not cs:
        sm = _gauss(R, sig, True)
        c, d, res = _line_fit(sm)
        h = len(sm) // 2

        def tan(i):
            v = sm[(i + 2) % len(sm)] - sm[(i - 2) % len(sm)]
            return v / max(np.linalg.norm(v), 1e-12)
        t0, th = tan(0), tan(h)
        return (fit_cubic(sm[:h + 1], t0, -th, tol_curve, allow_straight=False) +
                fit_cubic(np.vstack([sm[h:], sm[:1]]), th, -t0, tol_curve, allow_straight=False))

    # kirilma noktalari: koseler (+ acik zincirde iki dugum)
    if closed:
        brk = cs
        spans = [(brk[i], brk[(i + 1) % len(brk)] + (n if i == len(brk) - 1 else 0)) for i in range(len(brk))]
    else:
        brk = [0] + cs + [n - 1]
        spans = list(zip(brk[:-1], brk[1:]))

    def sub(a, b):
        idx = np.arange(a, b + 1) % n if closed else np.arange(a, b + 1)
        return R[idx]

    # 1) her aralik duz mu?
    info = []
    for a, b in spans:
        S = sub(a, b)
        ea = 0 if (not closed and a == 0) else e
        eb = 0 if (not closed and b == n - 1) else e
        is_line, c, d = _span_line(S, w, ea, eb, sig, tol_line)
        if is_line:
            # kisa kenarin yonu daha belirsiz: yakalama acisi uzunlukla kuculur (en fazla 4 derece)
            inner = S[ea: len(S) - eb]
            ext = float(np.ptp((inner - c) @ d)) if len(inner) > 1 else 0.0
            d = _snap(d, max(snap_deg, min(4.0, np.degrees(np.arctan2(0.3 * w, max(ext, 1e-6))))) if snap_deg > 0 else 0)
        info.append(dict(a=a, b=b, S=S, line=is_line, c=c, d=d))

    # 2) yan cizgiler (kose kesisimi icin): duz aralikta kendi dogrusu, egride kose yakinindaki teget
    def side(k, at_start):
        it = info[k]
        if it["line"]:
            return it["c"], it["d"]
        S = _gauss(it["S"], max(0.5, 0.5 * w), False)
        m = len(S)
        i0, i1 = (min(e, m - 1), min(2 * e + 1, m - 1)) if at_start else (max(m - 1 - e, 0), max(m - 2 - 2 * e, 0))
        v = S[i1] - S[i0] if at_start else S[i0] - S[i1]
        if np.linalg.norm(v) < 1e-9:
            v = S[-1] - S[0]
        return S[i0], v / max(np.linalg.norm(v), 1e-12)

    nb = len(info)
    corner_pt = {}
    for j in range(nb):
        # kose: aralik j'nin sonu = aralik j+1'in basi
        if not closed and j == nb - 1:
            break
        k2 = (j + 1) % nb
        idx = info[j]["b"] % n
        P0 = G[idx]
        X = None
        if info[j]["line"] and info[k2]["line"]:
            c1, d1 = info[j]["c"], info[j]["d"]
            c2, d2 = info[k2]["c"], info[k2]["d"]
            turn = _angle(d1, d2)
            if turn >= 15.0:
                X = _intersect(c1, d1, c2, d2)
                ic = np.radians(180.0 - _turn_signed(d1, d2, info, j, k2))
                lim = min(KESISIM_MAKS, KESISIM_KAT / max(np.sin(ic / 2.0), 1e-3)) * w
                if X is not None and np.linalg.norm(X - P0) > lim:
                    X = None
        if X is None:
            X = P0
            if info[j]["line"]:
                c1, d1 = info[j]["c"], info[j]["d"]
                X = c1 + ((P0 - c1) @ d1) * d1
            elif info[k2]["line"]:
                c2, d2 = info[k2]["c"], info[k2]["d"]
                X = c2 + ((P0 - c2) @ d2) * d2
        corner_pt[j] = X
    if closed:
        start = [corner_pt[(j - 1) % nb] for j in range(nb)]
        end = [corner_pt[j] for j in range(nb)]
    else:
        start = [pts[0]] + [corner_pt[j] for j in range(nb - 1)]
        end = [corner_pt[j] for j in range(nb - 1)] + [pts[-1]]

    segs = []
    for j, it in enumerate(info):
        A, B = np.asarray(start[j], float), np.asarray(end[j], float)
        if it["line"] or len(it["S"]) < 4:
            segs.append(straight(A, B))
            continue
        S = it["S"]
        ea = 0 if (not closed and it["a"] == 0) else e
        eb = 0 if (not closed and it["b"] == n - 1) else e
        inner = S[ea: len(S) - eb] if len(S) - ea - eb >= 2 else S[1:-1]
        P = np.vstack([A, inner, B])
        P = _gauss(P, sig, False)
        tl = side(j, at_start=True)[1]
        tr = -side(j, at_start=False)[1]
        if straight_runs:
            segs += _curve_with_lines(P, tl, tr, w, tol_curve, snap_deg)
        else:
            segs += fit_cubic(P, tl, tr, tol_curve, allow_straight=False)
    # ucuca eklemleri tam esitle
    for i in range(len(segs) - 1):
        segs[i + 1][0] = segs[i][3]
    if closed and segs:
        segs[-1][3] = segs[0][0]
    return segs
