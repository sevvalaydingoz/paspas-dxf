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
Degismeyenler: bosluk >= 1 mm (gercek kontur), cakisma 0, dondurme 0, grup sinir kutusunu asmaz.
Hicbir parca onceki parcanin ortasini gecemez (sira bozulmaz)."""
from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

TOL = 0.01                         # yerlesim icin cokgen tolerans (mm)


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


def _text_pieces(G):
    B = np.array([_bb(g) for g in G.base])
    size = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    L = float(np.median(size[size >= 0.5 * size.max()]))
    in_text = set()
    for r in _runs(B, list(range(G.n)), wratio=0.12):
        if len(r) >= 3 and np.median(size[r]) >= 0.15 * L:
            in_text.update(r)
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
    return list(units.values()), off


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
        return units, 0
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
    return out, len(blocks)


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
    return {a for c in comp.values() if len(c) >= 3 for a in c}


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
    """K13/K17: satirlar, kelimeler ve okuma sirasi. blocks: halka/sus blogu birimleri (dikey yaziya katilmaz)."""
    U = [G.geo([(i, off[i]) for i in mem]) for mem in units]
    UB = np.array([_bb(u) for u in U])
    n = len(units)
    uh, uw = UB[:, 3] - UB[:, 1], UB[:, 2] - UB[:, 0]
    words, singles = [], []
    for li, ln in enumerate(_runs(UB, list(range(n)))):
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
        if len(g) > 1:
            words.append(dict(kind="v", units=sorted(g, key=lambda a: -UB[a, 3]), line=None))
        else:
            words.append(dict(kind="h", units=g, line=None))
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
    if affinity.translate(g0, *(d * smax)).distance(placed) >= need:
        return start + d * smax
    lo, hi = 0.0, smax
    for _ in range(12):
        mid = (lo + hi) / 2
        if affinity.translate(g0, *(d * mid)).distance(placed) >= need:
            lo = mid
        else:
            hi = mid
    return start + d * lo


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


def _layout(G, fixed, W):
    """Akis: kelime parcalari satira, satirlar asagi; satir ici ve satirlar arasi gercek konturla yaklastirma."""
    need = G.need
    rows, row = [], []
    row_geo, row_right, last_mid = None, 0.0, 0.0
    frag = []
    for it in fixed:
        for ch in _chunks(G, it, W, frag):
            g = G.geo(ch)
            b = _bb(g)
            if row:
                start = np.array([row_right + need - b[0], -b[1]])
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


def arrange(pieces, cfg, max_w=None, max_h=None, extra=0.0):
    """Grup sinir kutusuna sigmazsa sus kumeleri (K16) cozulerek yeniden denenir; sonuc raporda belirtilir."""
    best = _arrange(pieces, cfg, max_w, max_h, extra, decor_on=True)
    if best["over"] > 0 and best["decor_blocks"]:
        alt = _arrange(pieces, cfg, max_w, max_h, extra, decor_on=False)
        if alt["over"] < best["over"]:
            alt["decor_relaxed"] = True
            return alt
    best["decor_relaxed"] = False
    return best


def _arrange(pieces, cfg, max_w=None, max_h=None, extra=0.0, decor_on=True):
    """Doner: dict(trans, w, h, rows, W, words, units, ring_blocks, decor_blocks, candidates)."""
    nc = cfg["nesting"]
    gap = nc["parca_boslugu_mm"]
    G = _G(pieces, gap + 2 * TOL + 0.005 + extra)
    B, size, in_text = _text_pieces(G)
    dots = _text_dots(G, B, size, in_text)       # K14: harf noktalari sus kumesine girmez
    decor = _decor_clusters(G, B, size, in_text | dots) if decor_on else []
    n_decor = len(decor)
    units, off = _units(G, B, size, in_text, decor)
    units, n_ring = _ring_blocks(G, units)
    units = _fix_internal_gaps(G, units, off, size)
    dec_pieces = {i for c in decor for i in c}
    blocks = {k for k, mem in enumerate(units) if len(mem) > 2 or any(i in dec_pieces for i in mem)}
    seq, U = _words_and_order(G, units, off, blocks)
    fixed = [_fix_word(G, units, off, wd) for wd in seq]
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
        tr, w, h, nr, nfrag = _layout(G, fixed, W)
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
    best.update(words=len(seq), units=len(units), ring_blocks=n_ring, decor_blocks=n_decor, candidates=len(cands))
    return best
