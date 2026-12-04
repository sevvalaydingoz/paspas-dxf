"""Adim 7 (K13-K19): okuma sirasini koruyan grup yerlesimi (varsayilan nesting modu "sirali").

Parcalar uretimde elle, puzzle gibi birlestirildigi icin harfler karistirilmaz (referanslardaki gibi):
- K13 okuma sirasi: satir satir, soldan saga; satir dolunca alt satir; once kelime arasindan, sigmazsa kelime
  icinden bolunur (her parca en az 3 harf: ALA / NYA, PROP / ERTY gibi).
- K14 kucuk parcalar (nokta, Ö noktalari, S/C cengeli) tam altindaki/ustundeki harfle birlikte kalir
  (uzaklik en fazla parcanin 4 kati ve harf boyunun yarisi; yoksa en yakin harf).
- K15 halka/cerceve deligindeki parcalar tasarimdaki goreli konumlariyla tek blok.
- K16 sus ve yaprak kumeleri (birbirine cok yakin, metin olmayan parcalar) tasarimdaki haliyle tek blok.
- K17 dikey yazi: dondurme yok; harfler kendi yonunde, okuma sirasiyla yan yana.
- K18 kelime arasi ekstra bosluk yok (>= 1 mm, harf arasi gibi).
- K19 secim: once en kucuk alan; alani en kucukten en fazla %2 buyuk adaylar icinden en kareye yakin.
- K20 harfin ustundeki nokta/sapka ve altindaki cengel harfe dik yonde 1 mm'ye yaklasir (yatay konum ayni).
- K21 tasarimda ayni satirdaki kelimeler yan yana dusunce ortak taban cizgilerini korur (cengel kelimeyi kaldirmaz).
- K22 sus kumeleri (yaprak, sepet, kuyruk; "4K" gibi buyuk harf ikilileri) merkezlerine dogru eksen boyunca
  1 mm'ye sikistirilir; duzen ve sira korunur, parca digerinin ustunden atlamaz. Halka ici (K15) degismez.
Degismeyenler: bosluk >= 1 mm (gercek kontur), cakisma 0, dondurme 0, grup sinir kutusunu asmaz.
Hicbir parca onceki parcanin ortasini gecemez (sira bozulmaz)."""
from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

TOL = 0.01                         # yerlesim icin cokgen tolerans (mm)
VY_EN_BOY = 3.0                    # dikey yazi zincirinin ortanca en/boy orani en fazla (harf benzeri)


class _G:
    def __init__(self, pieces, need):
        from .nesting import true_polygon
        self.pieces = pieces
        self.base = [true_polygon(p, TOL) for p in pieces]
        self.n = len(pieces)
        self.need = need

    def geo(self, items):
        return unary_union([affinity.translate(self.base[i], *t) for i, t in items])


def _bb(g):
    return np.array(g.bounds)


def _runs(B, idx, wratio=0.0):
    """Benzer boyutlu, ayni satirdaki parcalarin zincirleri. wratio: genislik orani alt siniri
    (metin tespitinde 0,12: ayractaki uzun cizgi ile cicek yapragi ayni 'satir' sayilmasin)."""
    par = {i: i for i in idx}

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    h = B[:, 3] - B[:, 1]
    w = B[:, 2] - B[:, 0]
    for ia, a in enumerate(idx):
        for b in idx[ia + 1:]:
            m = min(h[a], h[b])
            if m < 0.5 * max(h[a], h[b]):
                continue
            if wratio and min(w[a], w[b]) < wratio * max(w[a], w[b]):
                continue
            ov = min(B[a, 3], B[b, 3]) - max(B[a, 1], B[b, 1])
            gap = max(B[a, 0], B[b, 0]) - min(B[a, 2], B[b, 2])
            if ov >= 0.5 * m and gap <= 1.2 * m:
                par[f(a)] = f(b)
    out = {}
    for i in idx:
        out.setdefault(f(i), []).append(i)
    return list(out.values())


def _min_push(g, others, need, dirs=24):
    """g'yi diger parcalara >= need olacak en kisa otelemeyle iter."""
    best = None
    for smax in (5.0, 25.0):
        for k in range(dirs):
            a = 2 * np.pi * k / dirs
            d = np.array([np.cos(a), np.sin(a)])
            if affinity.translate(g, *(d * smax)).distance(others) < need:
                continue
            lo, hi = 0.0, smax
            for _ in range(14):
                mid = (lo + hi) / 2
                if affinity.translate(g, *(d * mid)).distance(others) >= need:
                    hi = mid
                else:
                    lo = mid
            if best is None or hi < np.linalg.norm(best):
                best = d * hi
        if best is not None:
            return best
    return np.zeros(2)


def _exterior(g):
    """Deliksiz bicim (ilerletmede parca baska parcanin deligine girmesin)."""
    if g.is_empty:
        return g
    if g.geom_type == "Polygon":
        return Polygon(g.exterior)
    return unary_union([Polygon(p.exterior) for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"])


def _advance(g, obst, d, need, max_move):
    """g'yi d yonunde, obst'a uzaklik need olana kadar (en fazla max_move) ilerletir. Her adim mevcut
    uzaklik - need kadardir; boylece uzaklik hicbir zaman need'in altina inmez ve parca engelin icinden gecemez."""
    if obst is None or obst.is_empty or max_move <= 0:
        return 0.0
    moved, cur = 0.0, g
    for _ in range(100):
        step = min(cur.distance(obst) - need, max_move - moved)
        if step <= 0.002:
            break
        cur = affinity.translate(cur, *(d * step))
        moved += step
    return moved


def _tracked_text(G, B, exclude):
    """Harf araligi genis yazi ("I S T A N B U L"): ayni boy ve taban cizgisinde, araliklari duzenli,
    aralarinda baska parca olmayan en az 4 parca. Doner: soldan saga parca zincirleri."""
    idx = [i for i in range(G.n) if i not in exclude]
    h = B[:, 3] - B[:, 1]
    used, chains = set(), []
    for s in sorted(idx, key=lambda i: B[i, 0]):
        if s in used:
            continue
        ch = [s]
        while True:
            a = ch[-1]
            best = None
            for b in idx:
                if b in used or b in ch or B[b, 0] <= B[a, 2]:
                    continue
                m = min(h[a], h[b])
                if m <= 0 or m < 0.7 * max(h[a], h[b]):
                    continue
                if min(B[a, 3], B[b, 3]) - max(B[a, 1], B[b, 1]) < 0.7 * m or abs(B[a, 1] - B[b, 1]) > 0.2 * m:
                    continue
                gap = B[b, 0] - B[a, 2]
                if gap > 12 * m:
                    continue
                if best is None or gap < best[0]:
                    best = (gap, b)
            if best is None:
                break
            gap, b = best
            y0, y1 = min(B[a, 1], B[b, 1]), max(B[a, 3], B[b, 3])
            between = [k for k in range(G.n) if k not in (a, b) and B[k, 0] < B[b, 0] and B[k, 2] > B[a, 2]
                       and min(B[k, 3], y1) - max(B[k, 1], y0) > 0]
            if between:
                break
            ch.append(b)
        if len(ch) >= 4:
            gaps = np.array([B[ch[k + 1], 0] - B[ch[k], 2] for k in range(len(ch) - 1)])
            if gaps.max() <= 2.5 * max(np.median(gaps), 1e-6) and np.median(gaps) > 1.2 * np.median(h[ch]):
                chains.append(ch)
                used.update(ch)
    return chains


def _text_pieces(G):
    B = np.array([_bb(g) for g in G.base])
    size = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    runs = [r for r in _runs(B, list(range(G.n)), wratio=0.12) if len(r) >= 3]
    # olcek, satir adaylarinin en buyuklerinden: grupta cok buyuk bir simge parcasi (halka, cember yayi) varsa
    # kucuk yazi satiri ("Kebap Salonu") yazi sayilmaya devam eder; kucuk sus dizileri yine elenir
    rs = size[sorted({i for r in runs for i in r})] if runs else size
    L = float(np.median(rs[rs >= 0.5 * rs.max()]))
    in_text = set()
    for r in runs:
        if np.median(size[r]) >= 0.15 * L:
            in_text.update(r)
    tracked = _tracked_text(G, B, in_text)
    for ch in tracked:
        in_text.update(ch)
    G.tracked = tracked
    return B, size, in_text


def _text_dots(G, B, size, in_text):
    """Metin harfinin tam ustunde/altinda duran kucuk parcalar (i noktasi, Ö noktalari, S/C cengeli)."""
    out = set()
    for i in range(G.n):
        if i in in_text:
            continue
        cx, cy = G.base[i].centroid.x, G.base[i].centroid.y
        vline = LineString([(cx, cy - 1e4), (cx, cy + 1e4)])
        for j in in_text:
            if size[i] >= 0.45 * size[j]:
                continue
            inter = G.base[j].intersection(vline)
            if not inter.is_empty and inter.distance(Point(cx, cy)) <= min(0.5 * (B[j, 3] - B[j, 1]), 4 * size[i]):
                out.add(i)
                break
    return out


def _units(G, B, size, in_text, decor):
    """K14: kucuk parcalar ev sahibi harfe/sus kumesine baglanir. Doner: birimler, ofsetler."""
    cluster_of = {i: k for k, c in enumerate(decor) for i in c}
    host = {}
    for i in range(G.n):
        if i in in_text or i in cluster_of:
            continue
        cx, cy = G.base[i].centroid.x, G.base[i].centroid.y
        vline = LineString([(cx, cy - 1e4), (cx, cy + 1e4)])
        best, bd = None, None
        for j in range(G.n):                  # once tam alttaki/ustteki harf
            if j == i or size[i] >= 0.45 * size[j]:
                continue
            inter = G.base[j].intersection(vline)
            if inter.is_empty:
                continue
            vd = inter.distance(Point(cx, cy))
            if vd <= min(0.5 * (B[j, 3] - B[j, 1]), 4 * size[i]) and (bd is None or vd < bd):
                best, bd = j, vd
        if best is None:                      # yoksa en yakin buyuk parca (yatik harfte nokta yaninda olabilir)
            for j in range(G.n):
                if j == i or size[i] >= 0.45 * size[j]:
                    continue
                d = G.base[i].distance(G.base[j])
                if d <= min(0.5 * size[j], 4 * size[i]) and (bd is None or d < bd):
                    best, bd = j, d
        if best is not None:
            host[i] = best
    for i in list(host):
        j = host[i]
        while j in host:
            j = host[j]
        host[i] = j
    off = {i: np.zeros(2) for i in range(G.n)}
    units = {("p", j): [j] for j in range(G.n) if j not in host and j not in cluster_of}
    for k, c in enumerate(decor):
        units[("c", k)] = sorted(c)
    for i, j in host.items():
        units[("c", cluster_of[j]) if j in cluster_of else ("p", j)].append(i)
    for i in host:                            # baglanan parca ile digerleri arasi >= 1 mm: en kisa itme
        others = G.geo([(k, off[k]) for k in range(G.n) if k != i])
        if G.base[i].distance(others) < G.need:
            off[i] = _min_push(G.base[i], others, G.need)
    return list(units.values()), off, host


def _settle_marks(G, units, off, host, marks=None):
    """K20: harfin tam ustundeki nokta/sapka asagi, tam altindaki cengel yukari, harfine 1 mm kalana kadar
    yaklastirilir; yatay konum degismez. Yalniz metin harfinin isaretleri (marks) icin ve aradaki bosluk parcanin
    kendi yuksekligini gecmiyorsa. Sus parcalari burada degil, kume buzulmesinde (K22) komsularıyla birlikte hareket eder.
    Harfin yaninda duran parca (T'nin kolu altindaki nokta) yerinde kalir."""
    unit_of = {i: mem for mem in units for i in mem}
    n = 0
    for i, j in host.items():
        if marks is not None and i not in marks:
            continue
        gi = affinity.translate(G.base[i], *off[i])
        gj = affinity.translate(G.base[j], *off[j])
        bi, bj = _bb(gi), _bb(gj)
        hi = bi[3] - bi[1]
        if min(bi[2], bj[2]) - max(bi[0], bj[0]) <= 0:
            continue
        if bi[1] >= bj[3] - 0.25 * hi:
            d, gap = np.array([0.0, -1.0]), bi[1] - bj[3]
        elif bi[3] <= bj[1] + 0.25 * hi:
            d, gap = np.array([0.0, 1.0]), bj[1] - bi[3]
        else:
            continue
        if gap > hi:
            continue
        others = [k for k in unit_of.get(i, [i, j]) if k != i]
        obst = _exterior(G.geo([(k, off[k]) for k in others]))
        m = _advance(gi, obst, d, G.need, max(gap, 0.0) + 0.5 * (bj[3] - bj[1]))
        if m > 0:
            off[i] = off[i] + d * m
            n += 1
    return n


def _compact_cluster(G, mem, off, host, ring_top=None, marks=frozenset(), max_iter=150):
    """K22: kademeli buzulme. Kume uyeleri ayni anda kumenin agirlik merkezine dogru, merkeze olan uzakliklariyla
    orantili yaklasir (tasarimin kucultulmus hali gibi: duzen korunur). Iki grup 1 mm'ye geldiginde birbirine
    yapisir ve sonra birlikte hareket eder (sepet + hiz cizgileri gibi). Her adim, en yakin cift icin guvenli adim
    kadardir; uzaklik hicbir zaman 1 mm'nin altina inmez, parca digerinin ustunden gecemez.
    Sabit gruplar: halka + deligindeki parcalar (K15); harf + isaretleri; ev sahibine zaten dokunan (<= 2 mm) parca."""
    mset = set(mem)
    ring_top = ring_top or {}
    root = {}
    for i in mem:
        r = ring_top.get(i, i)
        j = host.get(i)
        if j is not None and j in mset:
            gi = affinity.translate(G.base[i], *off[i])
            gj = affinity.translate(G.base[j], *off[j])
            if i in marks or gi.distance(gj) <= 2 * G.need:
                r = ring_top.get(j, j)          # isaret / dokunan bagli parca ev sahibiyle birlikte
        root[i] = r if r in mset else i
    # kok zincirlerini coz
    for i in mem:
        r = root[i]
        seen = {i}
        while root.get(r, r) != r and r not in seen:
            seen.add(r)
            r = root[r]
        root[i] = r
    groups = {}
    for i in mem:
        groups.setdefault(root[i], []).append(i)
    keys = list(groups)
    if len(keys) < 2:
        return 0
    shift = {k: np.zeros(2) for k in keys}
    base = {k: G.geo([(i, off[i]) for i in groups[k]]) for k in keys}
    simp = {k: base[k].simplify(0.05) for k in keys}
    area = {k: base[k].area for k in keys}
    cen = sum(np.array(base[k].centroid.coords[0]) * area[k] for k in keys) / max(sum(area.values()), 1e-9)
    comp = {k: k for k in keys}                # yapisan gruplar (birlesik bilesen)

    def cf(k):
        while comp[k] != k:
            comp[k] = comp[comp[k]]
            k = comp[k]
        return k

    def cur(k):
        return affinity.translate(simp[k], *shift[k])
    # tasarimda buyuk bir komsuya cok yakin duran kucuk grup (sepetin hiz cizgileri gibi) bastan ona yapisik
    sz = {k: float(max(_bb(base[k])[2] - _bb(base[k])[0], _bb(base[k])[3] - _bb(base[k])[1])) for k in keys}
    anchor = max(keys, key=lambda k: area[k])
    for ka in keys:
        if ka == anchor:
            continue
        cands = sorted((simp[ka].distance(simp[kb]), kb) for kb in keys
                       if kb not in (ka, anchor) and area[ka] < 0.25 * area[kb])
        if cands and cands[0][0] <= 0.5 * sz[ka]:
            comp[cf(ka)] = cf(cands[0][1])
    need = G.need + 0.06                       # sadelestirme (0,05 mm) payi: gercek konturda >= G.need
    moved_any = False
    for _ in range(max_iter):
        roots = sorted({cf(k) for k in keys})
        if len(roots) < 2:
            break
        members = {r: [k for k in keys if cf(k) == r] for r in roots}
        geos = {k: cur(k) for k in keys}
        rb = {r: np.array([min(_bb(geos[k])[0] for k in members[r]), min(_bb(geos[k])[1] for k in members[r]),
                           max(_bb(geos[k])[2] for k in members[r]), max(_bb(geos[k])[3] for k in members[r])])
              for r in roots}
        vel = {}
        for r in roots:
            A = sum(area[k] for k in members[r])
            c = sum((np.array(base[k].centroid.coords[0]) + shift[k]) * area[k] for k in members[r]) / max(A, 1e-9)
            v = cen - c                         # kalan yolun tamami: dt = 1 merkeze varmak
            # bir eksende kumenin geri kalaninin icinde kalan grup o eksende kaymaz (kutuyu kucultmez, duzeni bozar)
            others = [rb[q] for q in roots if q != r]
            ob = np.array([min(b[0] for b in others), min(b[1] for b in others),
                           max(b[2] for b in others), max(b[3] for b in others)])
            b = rb[r]
            inside = [b[ax] >= ob[ax] - 0.25 * (b[ax + 2] - b[ax]) and b[ax + 2] <= ob[ax + 2] + 0.25 * (b[ax + 2] - b[ax])
                      for ax in (0, 1)]
            if not all(inside):
                for ax in (0, 1):
                    if inside[ax]:
                        v[ax] = 0.0
            else:                               # tamamen icerde: yalniz en yakin komsuya dogru tek eksende
                mine = unary_union([geos[k] for k in members[r]])
                rest = unary_union([geos[k] for q in roots if q != r for k in members[q]])
                pa, pb = nearest_points(mine, rest)
                w = np.array([pb.x - pa.x, pb.y - pa.y])
                ax = int(np.argmax(np.abs(w)))
                keep = v[ax] if v[ax] * w[ax] > 0 else 0.0
                v = np.zeros(2)
                v[ax] = keep
            vel[r] = v
        dt, touch = 1.0, []
        for ia, ra in enumerate(roots):
            for rb in roots[ia + 1:]:
                rate = np.linalg.norm(vel[ra] - vel[rb])
                if rate < 1e-9:
                    continue
                d = min(geos[ka].distance(geos[kb]) for ka in members[ra] for kb in members[rb])
                gap = d - need
                if gap <= 0.03:
                    touch.append((ra, rb))
                    continue
                dt = min(dt, gap / rate)
        for ra, rb in touch:
            comp[cf(ra)] = cf(rb)
        if touch:
            continue
        if dt < 1e-4:
            break
        for r in roots:
            for k in members[r]:
                shift[k] = shift[k] + vel[r] * dt
        moved_any = True
    if not moved_any:
        return 0
    # dogrulama (gercek konturla); bir cift 1 mm'nin altindaysa buzulme iptal
    exact = {k: affinity.translate(base[k], *shift[k]) for k in keys}
    for ia, ka in enumerate(keys):
        for kb in keys[ia + 1:]:
            if exact[ka].distance(exact[kb]) < G.need:
                return 0
    for k in keys:
        for i in groups[k]:
            off[i] = off[i] + shift[k]
    return sum(1 for k in keys if np.linalg.norm(shift[k]) > 0.01)


def _merge_units(units, groups_of_pieces):
    """Verilen parca kumelerine dokunan birimleri tek birimde toplar."""
    block_of = {}
    for k, s in enumerate(groups_of_pieces):
        for i in s:
            block_of[i] = k
    out, blocks = [], {}
    for mem in units:
        ks = {block_of[i] for i in mem if i in block_of}
        if ks:
            blocks.setdefault(min(ks), []).extend(mem)
        else:
            out.append(mem)
    return out + [sorted(set(m), key=m.index) for m in blocks.values()]


def _ring_blocks(G, units):
    """K15: deligi olan parcanin deligindeki parcalar (ic ice dahil) tasarimdaki konumlariyla tek blok."""
    holes = {}
    for i, p in enumerate(G.pieces):
        tp = G.base[i]
        hs = [Polygon(list(h.coords)) for h in (tp.interiors if tp.geom_type == "Polygon" else [])]
        hs = [h for h in hs if h.area > 0]
        if hs:
            holes[i] = hs
    owner = {}
    for c, hs in holes.items():
        for j in range(G.n):
            if j == c:
                continue
            if any(h.buffer(0.01).contains(G.base[j]) for h in hs):
                if j not in owner or G.base[c].area > G.base[owner[j]].area:
                    owner[j] = c
    if not owner:
        return units, 0, {}
    top = {}
    for j, c in owner.items():
        while c in owner:
            c = owner[c]
        top[j] = c
    blocks = {}
    for j, c in top.items():
        blocks.setdefault(c, {c}).add(j)
    merged = _merge_units(units, list(blocks.values()))
    # ev sahibi (halka) blogun ilk elemani olsun
    out = []
    for mem in merged:
        cs = [c for c in blocks if c in mem]
        out.append([cs[0]] + [i for i in mem if i != cs[0]] if cs else mem)
    return out, len(blocks), dict(top)


def _vertical_text(B):
    """Dikey yazi harfleri: benzer genislikte, ust uste, araliklari kisa >= 3 parcalik zincirler."""
    n = len(B)
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a in range(n):
        for b in range(a + 1, n):
            wa, wb = B[a][2] - B[a][0], B[b][2] - B[b][0]
            m = min(wa, wb)
            if m < 0.5 * max(wa, wb):
                continue
            ov = min(B[a][2], B[b][2]) - max(B[a][0], B[b][0])
            gap = max(B[a][1], B[b][1]) - min(B[a][3], B[b][3])
            if ov >= 0.5 * m and gap <= 0.35 * m:
                par[f(a)] = f(b)
    comp = {}
    for a in range(n):
        comp.setdefault(f(a), []).append(a)
    asp = [max(b[2] - b[0], b[3] - b[1]) / max(min(b[2] - b[0], b[3] - b[1]), 1e-9) for b in B]
    # harf benzeri olmali: ust uste duran uzun cubuklar (hiz cizgileri) dikey yazi degildir
    return {a for c in comp.values() if len(c) >= 3 and np.median([asp[k] for k in c]) <= VY_EN_BOY for a in c}


def cross_color_links(groups, cfg):
    """K23: renkler arasi baglanti. Farkli renkteki parcalara degen ya da cok yakin duran (en fazla
    min(sirali_renkler_arasi_mm, kucuk parcanin yarisi)) parcalar ayni cizimin parcasidir: asci figurunun beyaz
    cizgileri, kirmizi cember yaylari, fular, havlu ve dugmeler. Yazi sanilan parcalar (harf, noktasi) kopru
    olmaz: bant uzerindeki harfler bandi yakindaki baska bir sekle baglamaz; harf yalniz en yakin cizime eklenir.
    Cizimin icinde yazi sanilan parcalar (asci govdesinin yan yana cizgileri; ayni cizimde ayni renkten yazi
    olmayan parca da var ve cizim en az sirali_cizim_min_parca parcali) yazi sayilmaz ve ikinci turda kopru olur.
    Doner: her grup icin, ayni cizime ait (en az iki parcali) parca indeks kumeleri. Zemin dahil edilmez."""
    from shapely.strtree import STRtree
    nc = cfg["nesting"]
    cap = nc.get("sirali_renkler_arasi_mm", 10.0)
    min_parts = nc.get("sirali_cizim_min_parca", 3)
    items, textlike, nontext_core = [], [], []
    for gi, g in enumerate(groups):
        if not g.pieces:
            continue
        G = _G(g.pieces, 1.0)
        B, size, in_text = _text_pieces(G)
        dots = _text_dots(G, B, size, in_text)
        for pi in range(G.n):
            items.append((gi, pi, G.base[pi], float(size[pi])))
            textlike.append(pi in in_text or pi in dots)
            nontext_core.append(pi not in in_text and pi not in dots)
    out = [[] for _ in groups]
    if len(items) < 2:
        return out
    tree = STRtree([it[2] for it in items])
    near = []                                  # renkler arasi yakin ciftler (bir kez hesaplanir)
    for a, (ga, _, P, sa) in enumerate(items):
        for b in tree.query(P.buffer(cap, 4)):
            b = int(b)
            if b <= a or items[b][0] == ga:
                continue
            d = P.distance(items[b][2])
            if d <= min(cap, 0.5 * min(sa, items[b][3])):
                near.append((d, a, b))

    def build(tl):
        par = list(range(len(items)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        attach = {}
        for d, a, b in near:
            if not tl[a] and not tl[b]:
                par[f(a)] = f(b)
            elif tl[a] != tl[b]:
                t, o = (a, b) if tl[a] else (b, a)
                if t not in attach or d < attach[t][0]:
                    attach[t] = (d, o)
        comp = {}
        for k, (gi, pi, _, _) in enumerate(items):
            if tl[k]:
                if k not in attach:
                    continue
                root = f(attach[k][1])            # yazi parcasi cizime eklenir ama kopru olmaz
            else:
                root = f(k)
            comp.setdefault((gi, root), []).append(k)
        return [m for m in comp.values() if len(m) >= 2]

    tl = list(textlike)
    for _ in range(3):
        sets = build(tl)
        demote = [k for m in sets if len(m) >= min_parts and any(nontext_core[k] for k in m)
                  for k in m if tl[k]]
        if not demote:
            break
        for k in demote:
            tl[k] = False
    for m in sets:
        out[items[m[0]][0]].append(sorted(items[k][1] for k in m))
    return out


def _decor_clusters(G, B, size, in_text):
    """K16: metin olmayan, birbirine cok yakin parcalar (ayrac: cizgi + cicek + cizgi, cicek yapraklari,
    yaprak dali) tasarimdaki haliyle tek blok. Iki kume, aralarindaki bosluk ince olanin kalinliginin yarisini
    gecmiyorsa ve olcekleri benzerse (kucuk/buyuk >= 0,25) birlesir (yapraklar -> cicek; uzun cizgi ayri); birlesik kutu, uyelerin kutu alanlari toplaminin 20 katini asamaz."""
    vtext = _vertical_text(B)
    cand = [i for i in range(G.n) if i not in in_text and i not in vtext]
    if len(cand) < 2:
        return []
    par = {k: k for k in cand}
    cbb = {k: B[k].copy() for k in cand}
    csum = {k: (B[k][2] - B[k][0]) * (B[k][3] - B[k][1]) for k in cand}
    cnt = {k: 1 for k in cand}

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    pairs = []
    for ia, a in enumerate(cand):
        for b in cand[ia + 1:]:
            lim = 0.5 * max(size[a], size[b])
            if max(B[a][0], B[b][0]) - min(B[a][2], B[b][2]) > lim or max(B[a][1], B[b][1]) - min(B[a][3], B[b][3]) > lim:
                continue
            d = G.base[a].distance(G.base[b])
            if d <= lim:
                pairs.append((d, a, b))
    pairs.sort()

    def csz(r):
        return max(cbb[r][2] - cbb[r][0], cbb[r][3] - cbb[r][1])

    def cthick(r):                              # ince uzun cizgiler icin esik kalinliga gore
        return min(cbb[r][2] - cbb[r][0], cbb[r][3] - cbb[r][1])
    for _ in range(6):                          # kumeler buyudukce esik buyur (yapraklar -> cicek -> ayrac)
        changed = False
        for d, a, b in pairs:
            ra, rb = f(a), f(b)
            if ra == rb or d > 0.5 * min(cthick(ra), cthick(rb)):
                continue
            if min(csz(ra), csz(rb)) < 0.25 * max(csz(ra), csz(rb)):   # olcek farki: cizgi + cicek ayri kalir
                continue
            A, Bb = cbb[ra], cbb[rb]
            M = np.array([min(A[0], Bb[0]), min(A[1], Bb[1]), max(A[2], Bb[2]), max(A[3], Bb[3])])
            if (M[2] - M[0]) * (M[3] - M[1]) > 20.0 * (csum[ra] + csum[rb]):
                continue
            if cnt[ra] + cnt[rb] >= G.n:            # tum grubu tek blok yapma
                continue
            par[ra] = rb
            cbb[rb], csum[rb], cnt[rb] = M, csum[ra] + csum[rb], cnt[ra] + cnt[rb]
            changed = True
        if not changed:
            break
    comp = {}
    for k in cand:
        comp.setdefault(f(k), []).append(k)
    return [c for c in comp.values() if len(c) > 1]


def _fix_internal_gaps(G, units, off, size):
    """Blok ici (halka, sus kumesi, baglanan parca) bosluk < 1 mm ise kucuk parca en kisa yoldan itilir.
    Tasarimdaki ara 1 mm'den kucukse (referanslarda 0,48-0,84 mm gorulen yerler) uretim kurali (>= 1 mm) oncelikli.
    Itilemeyen (her yonu kapali) parca bloktan cikarilip ayri birim olarak akisa eklenir. Doner: yeni birim listesi."""
    out = []
    for mem in units:
        if len(mem) < 2:
            out.append(mem)
            continue
        mem = list(mem)
        extracted = []
        for _ in range(3):
            moved = False
            for i in sorted(mem, key=lambda k: size[k]):
                if len(mem) < 2:
                    break
                others = G.geo([(k, off[k]) for k in mem if k != i])
                gi = affinity.translate(G.base[i], *off[i])
                if gi.distance(others) >= G.need:
                    continue
                v = _min_push(gi, others, G.need)
                if np.linalg.norm(v) > 0:
                    off[i] = off[i] + v
                else:
                    mem.remove(i)
                    off[i] = np.zeros(2)
                    extracted.append(i)
                moved = True
            if not moved:
                break
        out.append(mem)
        out += [[i] for i in extracted]
    return out


def _words_and_order(G, units, off, blocks=frozenset()):
    """K13/K17: satirlar, kelimeler ve okuma sirasi. blocks: halka/sus blogu birimleri (dikey yaziya katilmaz).
    Harf araligi genis yazi (G.tracked) tek kelimedir (K18: harfler 1 mm'ye yaklasir)."""
    U = [G.geo([(i, off[i]) for i in mem]) for mem in units]
    UB = np.array([_bb(u) for u in U])
    n = len(units)
    uh, uw = UB[:, 3] - UB[:, 1], UB[:, 2] - UB[:, 0]
    words, singles = [], []
    unit_of_root = {mem[0]: k for k, mem in enumerate(units)}
    taken = set()
    for ti, ch in enumerate(getattr(G, "tracked", [])):
        us = [unit_of_root[p] for p in ch if p in unit_of_root]
        if len(us) >= 2:
            words.append(dict(kind="h", units=sorted(us, key=lambda a: UB[a, 0]), line=("t", ti)))
            taken.update(us)
    rest = [k for k in range(n) if k not in taken]
    for li, ln in enumerate(_runs(UB, rest)):
        if len(ln) == 1:
            singles.append(ln[0])
            continue
        ln = sorted(ln, key=lambda a: UB[a, 0])
        gaps = np.array([UB[ln[k + 1], 0] - UB[ln[k], 2] for k in range(len(ln) - 1)])
        hm = float(np.median(uh[ln]))
        med = float(np.median(gaps))
        brk = [g > 0.35 * hm if len(gaps) == 1 else (g > 1.8 * max(med, 0.02 * hm) and g > 0.12 * hm) for g in gaps]
        cur = [ln[0]]
        for k, a in enumerate(ln[1:]):
            if brk[k]:
                words.append(dict(kind="h", units=cur, line=li))
                cur = [a]
            else:
                cur.append(a)
        words.append(dict(kind="h", units=cur, line=li))
    vpar = {a: a for a in singles}

    def vf(a):
        while vpar[a] != a:
            a = vpar[a]
        return a
    vsingles = [a for a in singles if a not in blocks and len(units[a]) <= 2]   # yalniz harf (+ noktasi)
    for ia, a in enumerate(vsingles):         # dikey yazi: satiri olmayan harf birimlerinden
        for b in vsingles[ia + 1:]:
            ov = min(UB[a, 2], UB[b, 2]) - max(UB[a, 0], UB[b, 0])
            gap = max(UB[a, 1], UB[b, 1]) - min(UB[a, 3], UB[b, 3])
            m = min(uw[a], uw[b])
            if m >= 0.5 * max(uw[a], uw[b]) and ov >= 0.5 * m and gap <= 0.35 * m:
                vpar[vf(a)] = vf(b)
    vg = {}
    for a in singles:
        vg.setdefault(vf(a), []).append(a)
    for g in vg.values():
        asp = np.median([max(uw[a], uh[a]) / max(min(uw[a], uh[a]), 1e-9) for a in g])
        if len(g) > 1 and asp <= VY_EN_BOY:
            words.append(dict(kind="v", units=sorted(g, key=lambda a: -UB[a, 3]), line=None))
        else:
            for a in g:                         # harf benzeri olmayan ust uste parcalar: ayri ayri
                words.append(dict(kind="h", units=[a], line=None))
    for wd in words:
        wb = UB[wd["units"]]
        wd["bb"] = (wb[:, 0].min(), wb[:, 1].min(), wb[:, 2].max(), wb[:, 3].max())
    words.sort(key=lambda wd: -wd["bb"][3])
    lines = []
    for wd in words:
        for ln in lines:
            lb = ln["bb"]
            ov = min(lb[3], wd["bb"][3]) - max(lb[1], wd["bb"][1])
            hl, hw = lb[3] - lb[1], wd["bb"][3] - wd["bb"][1]
            same = wd["line"] is not None and wd["line"] in ln["ids"]
            if wd["kind"] == "v" or ln.get("v"):
                xo = min(lb[2], wd["bb"][2]) - max(lb[0], wd["bb"][0])
                if wd["kind"] == "v" and ln.get("v") and xo >= 0.5 * min(lb[2] - lb[0], wd["bb"][2] - wd["bb"][0]):
                    ln["w"].append(wd)
                    ln["bb"] = (min(lb[0], wd["bb"][0]), min(lb[1], wd["bb"][1]), max(lb[2], wd["bb"][2]), max(lb[3], wd["bb"][3]))
                    break
                continue
            if same or (ov >= 0.5 * min(hl, hw) and min(hl, hw) >= 0.5 * max(hl, hw)):
                ln["w"].append(wd)
                ln["ids"].add(wd["line"])
                ln["bb"] = (min(lb[0], wd["bb"][0]), min(lb[1], wd["bb"][1]), max(lb[2], wd["bb"][2]), max(lb[3], wd["bb"][3]))
                break
        else:
            lines.append(dict(w=[wd], bb=wd["bb"], ids={wd["line"]}, v=wd["kind"] == "v"))
    lines.sort(key=lambda ln: -ln["bb"][3])
    seq = [wd for ln in lines for wd in (sorted(ln["w"], key=lambda wd: -wd["bb"][3]) if ln.get("v")
                                         else sorted(ln["w"], key=lambda wd: wd["bb"][0]))]
    return seq, U


def _slide(geom, placed, start, d, smax, need):
    """geom'u start'tan d yonunde en fazla smax kaydirir; placed'e uzaklik >= need kalir."""
    if placed is None or smax <= 0:
        return start
    g0 = affinity.translate(geom, *start)
    if g0.distance(placed) < need:
        return start
    # guvenli ilerletme: ince konturlu harfin cizgisinin icinden atlayip deligine girmez (eski "sonuna atla" yerine)
    return start + d * _advance(g0, placed, d, need, smax)


def _fix_vertical(G, units, off, wd):
    """K17: dikey yazinin harfleri kendi yonunde, okuma sirasiyla yan yana."""
    out, placed, right = [], None, 0.0
    last_x0 = last_w = 0.0
    for u in wd["units"]:
        items = [(i, off[i]) for i in units[u]]
        g = G.geo(items)
        b = _bb(g)
        if placed is None:
            pos = np.array([-b[0], -b[1]])
        else:
            start = np.array([right + G.need - b[0], -b[1]])
            smax = max(right + G.need - (last_x0 + 0.5 * last_w), 0.0)
            pos = _slide(g, placed, start, np.array([-1.0, 0.0]), smax, G.need)
        last_x0, last_w = pos[0] + b[0], b[2] - b[0]
        out.append([(i, t + pos) for i, t in items])
        gp = affinity.translate(g, *pos)
        placed = gp if placed is None else unary_union([placed, gp])
        right = max(right, pos[0] + b[2])
    return out


def _fix_word(G, units, off, wd):
    """Kelime ici: harfler orijinal dikey konumunda; soldan saga gercek konturla 1 mm'ye (K18) yaklastirilir,
    onceki harfin ortasini gecmez; cok yakinsa saga itilir."""
    if wd["kind"] == "v":
        return _fix_vertical(G, units, off, wd)
    pos = {u: np.zeros(2) for u in wd["units"]}
    items = lambda u: [(i, off[i] + pos[u]) for i in units[u]]
    order = wd["units"]
    for k in range(1, len(order)):
        prev = G.geo([it for u in order[:k] for it in items(u)])
        cur = G.geo(items(order[k]))
        pb, cb = _bb(prev), _bb(cur)
        if cur.distance(prev) < G.need:
            hi = 1.0
            while affinity.translate(cur, hi, 0).distance(prev) < G.need:
                hi *= 2
            lo = 0.0
            for _ in range(14):
                mid = (lo + hi) / 2
                if affinity.translate(cur, mid, 0).distance(prev) >= G.need:
                    hi = mid
                else:
                    lo = mid
            shift = hi
        else:
            lb_ = _bb(G.geo(items(order[k - 1])))
            smax = max(cb[0] - (lb_[0] + 0.5 * (lb_[2] - lb_[0])), 0.0)
            shift = _slide(cur, prev, np.zeros(2), np.array([-1.0, 0.0]), smax, G.need)[0]
        for u in order[k:]:
            pos[u] = pos[u] + np.array([shift, 0.0])
    return [[(i, off[i] + pos[u]) for i in units[u]] for u in order]


def _chunks(G, wd_items, limit, frag=None):
    out, cur = [], []
    for it in wd_items:
        trial = cur + [it]
        b = _bb(G.geo([x for c in trial for x in c]))
        if cur and (b[2] - b[0]) > limit:
            out.append(cur)
            cur = [it]
        else:
            cur = trial
    if cur:
        out.append(cur)
    if frag is not None and len(out) > 1 and min(len(c) for c in out) < min(3, len(wd_items)):
        frag.append(1)                          # kelime 3 harften kisa parcalara bolundu
    return [[x for c in ch for x in c] for ch in out]


def _layout(G, fixed, W, lines=None):
    """Akis: kelime parcalari satira, satirlar asagi; satir ici ve satirlar arasi gercek konturla yaklastirma.
    Satirdaki parcalar alttan hizalanir; ancak tasarimda ayni satirdaki kelimeler (lines) yan yana dusunce
    tasarimdaki ortak taban cizgilerini korur (K21: HOS'un cengeli kelimeyi kaldirmaz)."""
    need = G.need
    rows, row = [], []
    row_geo, row_right, last_mid = None, 0.0, 0.0
    last_line, last_y = None, 0.0
    frag = []
    for wi, it in enumerate(fixed):
        ln = lines[wi] if lines is not None else None
        for ch in _chunks(G, it, W, frag):
            g = G.geo(ch)
            b = _bb(g)
            same = row and ln is not None and ln == last_line
            bl = -last_y if same else b[1]
            if row:
                start = np.array([row_right + need - b[0], -bl])
                smax = max(min(b[2] - b[0], row_right + need - last_mid), 0.0)
                pos = _slide(g, row_geo, start, np.array([-1.0, 0.0]), smax, need)
                if pos[0] + b[0] < 0:
                    pos[0] = -b[0]
                if pos[0] + b[2] > W:
                    rows.append(row)
                    row, row_geo, row_right = [], None, 0.0
            if not row:
                pos = np.array([-b[0], -b[1]])
            row.append([(i, t + pos) for i, t in ch])
            last_line, last_y = ln, pos[1]
            last_mid = pos[0] + (b[0] + b[2]) / 2
            gp = affinity.translate(g, *pos)
            row_geo = gp if row_geo is None else unary_union([row_geo, gp])
            row_right = max(row_right, pos[0] + b[2])
    if row:
        rows.append(row)
    trans = {}
    placed, bottom, prev_mid = None, 0.0, 0.0
    for r in rows:
        items = [x for c in r for x in c]
        g = G.geo(items)
        b = _bb(g)
        if placed is None:
            pos = np.array([0.0, -b[3]])
        else:
            start = np.array([0.0, bottom - need - b[3]])
            smax = max(min(b[3] - b[1], prev_mid - (bottom - need)), 0.0)
            pos = _slide(g, placed, start, np.array([0.0, 1.0]), smax, need)
        for i, t in items:
            trans[i] = t + pos
        gp = affinity.translate(g, *pos)
        placed = gp if placed is None else unary_union([placed, gp])
        rb = _bb(gp)
        prev_mid = (rb[1] + rb[3]) / 2
        bottom = min(bottom, rb[1])
    allb = _bb(G.geo(list(trans.items())))
    for i in trans:
        trans[i] = trans[i] - allb[:2]
    return trans, allb[2] - allb[0], allb[3] - allb[1], len(rows), len(frag)


def arrange(pieces, cfg, max_w=None, max_h=None, extra=0.0, links=None):
    """Grup sinir kutusuna sigmazsa sus kumeleri (K16) ve cizim bloklari (K23) cozulerek yeniden denenir;
    sonuc raporda belirtilir."""
    best = _arrange(pieces, cfg, max_w, max_h, extra, decor_on=True, links=links)
    if best["over"] > 0 and best["decor_blocks"]:
        alt = _arrange(pieces, cfg, max_w, max_h, extra, decor_on=False)
        if alt["over"] < best["over"]:
            alt["decor_relaxed"] = True
            return alt
    best["decor_relaxed"] = False
    return best


def _arrange(pieces, cfg, max_w=None, max_h=None, extra=0.0, decor_on=True, links=None):
    """Doner: dict(trans, w, h, rows, W, words, units, ring_blocks, decor_blocks, candidates)."""
    nc = cfg["nesting"]
    gap = nc["parca_boslugu_mm"]
    G = _G(pieces, gap + 2 * TOL + 0.005 + extra)
    B, size, in_text = _text_pieces(G)
    dots = _text_dots(G, B, size, in_text)       # K14: harf noktalari sus kumesine girmez
    use_links = bool(decor_on and links and nc.get("sirali_cizim_blogu", True))
    if use_links:
        # K23: yazi satiri sanilan parcalar (asci govdesinin yan yana cizgileri) baska renkle bagli bir cizimin
        # icindeyse ve o cizimde ayni renkten yazi olmayan parca da varsa cizimin parcasidir
        demote = set()
        for L in links:
            if len(L) >= nc.get("sirali_cizim_min_parca", 3) and any(i not in in_text and i not in dots for i in L):
                demote |= {i for i in L if i in in_text}
        if demote:
            in_text -= demote
            G.tracked = [c for c in G.tracked if not (set(c) & demote)]
            dots = _text_dots(G, B, size, in_text)
    decor = _decor_clusters(G, B, size, in_text | dots) if decor_on else []
    rigid = set()
    if use_links:                                                       # K23: cizim blogu tasarimdaki haliyle
        decor, rigid = _merge_links(decor, links, in_text | dots, nc.get("sirali_cizim_min_parca", 3))
    n_decor = len(decor)
    units, off, host = _units(G, B, size, in_text, decor)
    units, n_ring, ring_top = _ring_blocks(G, units)
    ring_set = set(ring_top) | set(ring_top.values())
    n_marks = 0
    if nc.get("sirali_isaret_yaklastir", True):           # K20 (halka ici K15 geregi degismez)
        n_marks = _settle_marks(G, units, off, {i: j for i, j in host.items()
                                                if i not in ring_top and j not in ring_top and j in in_text}, dots)
    units = _fix_internal_gaps(G, units, off, size)
    dec_pieces = {i for c in decor for i in c}
    n_comp = 0
    if nc.get("sirali_kume_sikistir", True):              # K22
        for mem in units:
            # sus kumesi ya da metin harfi olmayan bir parcaya bagli parcalardan olusan birim
            if len(mem) > 1 and (any(i in dec_pieces for i in mem) or mem[0] not in in_text) \
                    and not any(i in rigid for i in mem):          # K23 cizim blogu buzulmez
                n_comp += _compact_cluster(G, mem, off, host, ring_top, dots)
    blocks = {k for k, mem in enumerate(units) if len(mem) > 2 or any(i in dec_pieces for i in mem)}
    seq, U = _words_and_order(G, units, off, blocks)
    fixed = [_fix_word(G, units, off, wd) for wd in seq]
    lines = [wd["line"] for wd in seq]
    lo = max(_bb(u)[2] - _bb(u)[0] for u in U) + 0.01
    for wd, it in zip(seq, fixed):            # K17: dikey yazinin harfleri yan yana -> satir en az iki harf alir
        if wd["kind"] == "v" and len(it) >= 2:
            ub = [_bb(G.geo(x)) for x in it]
            rotated = np.median([(b[2] - b[0]) / max(b[3] - b[1], 1e-9) for b in ub]) >= 1.0   # yatik harfler
            if rotated:
                b2 = _bb(G.geo(it[0] + it[1]))
                lo = max(lo, b2[2] - b2[0] + 0.01)
    widths = [_bb(G.geo([x for c in it for x in c])) for it in fixed]
    tot = sum(b[2] - b[0] for b in widths) + G.need * len(fixed)
    hi = max(lo * 1.01, tot)
    cands = []
    for W in np.unique(np.geomspace(lo, hi, nc.get("sirali_genislik_sayisi", 60))):
        tr, w, h, nr, nfrag = _layout(G, fixed, W, lines)
        over = max(0.0, w - (max_w or np.inf)) + max(0.0, h - (max_h or np.inf))
        cands.append(dict(trans=tr, w=w, h=h, rows=nr, W=float(W), area=w * h, asp=max(w, h) / max(min(w, h), 1e-9),
                          over=over, frag=nfrag))
    fit = [c for c in cands if c["over"] == 0] or [min(cands, key=lambda c: (c["over"], c["area"]))]
    fit = [c for c in fit if c["frag"] == 0] or fit      # K13: kelime 3 harften kisa parcalara bolunmez
    # K19: once alan. En/boy siniri (referanslarda en fazla 3,3; varsayilan 4) icinde en kucuk alan;
    # alani en kucukten en fazla %2 buyuk adaylar icinde en kareye yakin. Sinir uzun serit (7 gri: 12) uretmeyi onler.
    lim = nc.get("sirali_en_boy_siniri", 4.0)
    shaped = [c for c in fit if c["asp"] <= lim] or fit
    amin = min(c["area"] for c in shaped)
    tol = nc.get("sirali_alan_toleransi", 0.02)
    best = min([c for c in shaped if c["area"] <= amin * (1 + tol)], key=lambda c: (c["asp"], c["area"]))
    best.update(words=len(seq), units=len(units), ring_blocks=n_ring, decor_blocks=n_decor, candidates=len(cands),
                marks_settled=n_marks, cluster_moves=n_comp, drawing_pieces=len(rigid))
    return best


def _merge_links(decor, links, text, min_parts=3):
    """K23: renkler arasi baglantiyla ayni cizime ait, metin olmayan en az min_parts parca tek blok (sus kumeleriyle
    birlesir, K22 buzulmesi uygulanmaz). Iki parcali baglar (yazinin dis cizgisi ile noktasi) K22'ye birakilir.
    Doner: (yeni kume listesi, cizim blogundaki parcalar)."""
    sets = [set(c) for c in decor]
    rigid = set()
    for L in links:
        m = {i for i in L if i not in text}
        if len(m) >= min_parts:
            sets.append(m)
            rigid |= m
    par = list(range(len(sets)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    owner = {}
    for k, st in enumerate(sets):
        for i in st:
            if i in owner:
                par[f(k)] = f(owner[i])
            else:
                owner[i] = k
    out = {}
    for k, st in enumerate(sets):
        out.setdefault(f(k), set()).update(st)
    merged = [sorted(v) for v in out.values()]
    rigid = {i for c in merged if any(j in rigid for j in c) for i in c}
    return merged, rigid
