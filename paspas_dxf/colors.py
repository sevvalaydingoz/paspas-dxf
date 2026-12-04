"""Adim 3: renk ayrimi (R08-R10) ve katalog eslesmesi (R11, R12)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb2hex(c):
    return "#%02X%02X%02X" % tuple(int(v) for v in c)


def lab_of(rgb):
    return rgb2lab(np.array([[np.asarray(rgb, float) / 255.0]]))[0, 0]


def delta_e(c1, c2):
    return float(deltaE_ciede2000(lab_of(c1), lab_of(c2)))


@dataclass
class ColorInfo:
    index: int
    rgb: tuple                       # temsilci ton (grubun en baskin tonu)
    share: float                     # piksel payi (birlesen tonlar dahil)
    members: list = field(default_factory=list)   # gruba katilan baskin tonlar (hex)
    match: object = None             # katalog eslesmesi (katalogla ayrildiysa)


@dataclass
class Separation:
    colors: list                     # ColorInfo, index = etiket
    background: int
    label: np.ndarray                # (H,W) uint8
    cov: np.ndarray                  # (H,W) float32: kendi etiketinin kaplama orani
    other: np.ndarray                # (H,W) uint8: karisimdaki diger renk
    core_share: float                # tam renkli piksel payi
    mixed_share: float               # kenar yumusatma payi
    unexplained_share: float         # iki renk karisimi ile aciklanamayan pay
    rgb: np.ndarray = None           # kaynak goruntu (temizlik icin)
    tones: np.ndarray = None         # (T,3) baskin tonlar (bir renk grubunda birden fazla olabilir)
    tone: np.ndarray = None          # (H,W) uint8: pikselin kendi tarafindaki ton
    tone_other: np.ndarray = None    # (H,W) uint8: karisimdaki diger ton
    main_tone: list = None           # renk grubu -> temsilci ton indeksi
    notes: list = field(default_factory=list)      # birlesen tonlar, belirsiz tonlar (rapor)
    uncertain_regions: list = field(default_factory=list)   # palete uymayan dolu kucuk bolgeler (rapor)


def _keys(arr):
    return (arr[..., 0].astype(np.int32) << 16) | (arr[..., 1].astype(np.int32) << 8) | arr[..., 2].astype(np.int32)


_CH = 200_000


def _lab(rgb):
    """(N,3) RGB 0-255 -> (N,3) CIE Lab (D65), parca parca."""
    rgb = np.asarray(rgb, np.float64).reshape(-1, 3) / 255.0
    out = np.empty_like(rgb)
    for s in range(0, len(rgb), _CH):
        out[s:s + _CH] = rgb2lab(rgb[s:s + _CH][None])[0]
    return out


def _de(lab, ref):
    """(N,3) Lab ile tek bir Lab arasi CIEDE2000."""
    out = np.empty(len(lab))
    for s in range(0, len(lab), _CH):
        a = lab[s:s + _CH]
        out[s:s + _CH] = deltaE_ciede2000(a, np.broadcast_to(np.asarray(ref, np.float64), a.shape))
    return out


def _peaks(prgb, pcount, total, rc):
    """R08: renk yogunlugu tepeleri. Tam ayni RGB degerini saymak yerine 4'luk RGB kutularinda yogunluk
    (gurultulu / JPEG'li kaynakta bir rengin pikselleri binlerce farkli degere dagilir). Doner: tepe kutulari."""
    from scipy import ndimage
    q = (prgb >> 2).astype(np.intp)
    hist = np.zeros((64, 64, 64), np.float64)
    np.add.at(hist, (q[:, 0], q[:, 1], q[:, 2]), pcount)
    sm = ndimage.uniform_filter(hist, size=3, mode="constant") * 27.0
    mx = ndimage.maximum_filter(sm, size=5, mode="constant")
    pk = np.argwhere((sm >= mx - 1e-9) & (sm >= 0.25 * rc["baskin_esik_pay"] * total))
    order = np.argsort(-sm[pk[:, 0], pk[:, 1], pk[:, 2]], kind="stable")
    return pk[order], q


def separate(arr, cfg, catalog=None) -> Separation:
    """Renk ayrimi (R08-R10). Baskin renkler CIE Lab / CIEDE2000 benzerligiyle bulunur; catalog verilirse
    ayni katalog rengine giren tonlar tek renk grubunda toplanir, farkli katalog renkleri asla birlestirilmez,
    iki katalog rengi arasinda kararsiz kalan ton zorla atanmaz (ayri grup, adi yok -> onay)."""
    rc = cfg["renk"]
    H, W, _ = arr.shape
    keys = _keys(arr)
    counts = np.bincount(keys.ravel(), minlength=1 << 24)
    total = keys.size
    present = np.nonzero(counts)[0]
    pcount = counts[present].astype(np.float64)
    prgb = np.stack([(present >> 16) & 255, (present >> 8) & 255, present & 255], 1)
    plab = _lab(prgb)
    index = CatalogIndex(catalog, cfg) if catalog is not None else None
    R = rc["ton_birlestirme_dE"]
    # R08/R09: tepeler -> temsilci tonlar. Temiz kaynakta temsilci en sik tam ton (eski davranis);
    # gurultulu kaynakta merkeze dE<=3 tonlarin agirlikli ortalamasi.
    pk, q = _peaks(prgb, pcount, total, rc)
    reps = []
    for p in pk:
        near = np.nonzero(np.all(np.abs(q - p) <= 1, axis=1))[0]
        if not len(near):
            continue
        c = (prgb[near] * pcount[near, None]).sum(0) / pcount[near].sum()
        d = _de(plab[near], _lab(c)[0])
        w = near[d <= 3.0] if (d <= 3.0).any() else near
        top = w[np.argmax(pcount[w])]
        if pcount[top] >= 0.3 * pcount[w].sum():
            rep = tuple(int(v) for v in prgb[top])
        else:
            rep = tuple(int(round(v)) for v in (prgb[w] * pcount[w, None]).sum(0) / pcount[w].sum())
        rl = _lab(rep)[0]
        dup = False
        for r in reps:
            de = float(deltaE_ciede2000(rl, r["lab"]))
            if de < R:
                # iki ton yalniz katalog karari aynıysa birlesir: ayni renge kesin/yuksek giren ya da ikisi de
                # kararsiz. Biri bir renge giren, digeri iki renk arasinda kararsiz ton ise birlestirilmez
                # (kararsiz ton komsu renge zorla katilmaz); farkli renklere giren tonlar asla birlesmez.
                if index is not None and de >= index.kesin:
                    cl = index.classify_lab(np.array([rl, r["lab"]]))
                    s0, s1 = int(cl["status"][0]), int(cl["status"][1])
                    same = s0 <= 1 and s1 <= 1 and cl["c1"][0] == cl["c1"][1]
                    if not (same or (s0 >= 2 and s1 >= 2)):
                        continue
                dup = True
                break
        if not dup:
            reps.append(dict(rgb=rep, lab=rl))
    # her tam tonu en yakin temsilciye (dE2000 < R) bagla; temsilcinin kutlesi
    nR = len(reps)
    memb = np.full(len(present), -1)
    dmemb = np.full(len(present), np.inf)
    for i, r in enumerate(reps):
        d = _de(plab, r["lab"])
        better = (d < R) & (d < dmemb)
        memb[better] = i
        dmemb[better] = d[better]
    mass = np.bincount(memb[memb >= 0], weights=pcount[memb >= 0], minlength=nR)
    reps = [dict(r, keys=present[memb == i], count=float(mass[i]), idx=i) for i, r in enumerate(reps)
            if mass[i] > rc["baskin_esik_pay"] * total]
    reps.sort(key=lambda r: -r["count"])
    # uretim rengi olmak icin dolu ic bolge sart: hic 3x3 dolu blogu olmayan ve iki baska
    # rengin karisim dogrusu uzerinde duran ton, ara tondur (orn. ince cizginin kenar tonu)
    if len(reps) > 2:
        keep = []
        for i, r in enumerate(reps):
            exact = np.isin(keys, r["keys"]).astype(np.uint8)
            solid = cv2.erode(exact, np.ones((3, 3), np.uint8)).any()
            on_mix = False
            c = np.array(r["rgb"], np.float32)
            others = [np.array(o["rgb"], np.float32) for j, o in enumerate(reps) if j != i]
            for a in range(len(others)):
                for b in range(a + 1, len(others)):
                    v = others[a] - others[b]
                    t = np.clip(np.dot(c - others[b], v) / max(np.dot(v, v), 1e-9), 0, 1)
                    if np.linalg.norm(c - (others[b] + t * v)) < 6 and 0.02 < t < 0.98:
                        on_mix = True
            if solid or not on_mix:
                keep.append(r)
        reps = keep
    # katalog: ayni katalog rengine (kesin/yuksek) giren tonlar tek grup; kararsiz / katalog disi ton ayri kalir
    notes = []
    T = len(reps)
    reps_rgb = np.array([r["rgb"] for r in reps], dtype=np.float32)
    group_of = list(range(T))
    matches = [None] * T
    if index is not None and T:
        cl = index.classify_lab(np.array([r["lab"] for r in reps]))
        first = {}
        for t in range(T):
            matches[t] = index.match_from(cl, t, reps[t]["rgb"])
            if cl["status"][t] <= 1:
                c1 = int(cl["c1"][t])
                if c1 in first:
                    group_of[t] = group_of[first[c1]]
                    continue
                first[c1] = t
    gids = sorted(set(group_of), key=group_of.index)
    gmap = {g: k for k, g in enumerate(gids)}
    tone_group = np.array([gmap[g] for g in group_of], np.int64)
    K = len(gids)
    main_tone = [int(np.nonzero(tone_group == k)[0][0]) for k in range(K)]
    for k in range(K):
        ts = np.nonzero(tone_group == k)[0]
        if len(ts) > 1:
            notes.append(dict(tur="birlesen_ton", renk=matches[ts[0]].name,
                              tonlar=[rgb2hex(reps[t]["rgb"]) for t in ts],
                              mesaj=f"{matches[ts[0]].name}: " + " + ".join(rgb2hex(reps[t]["rgb"]) for t in ts)
                                    + " ayni katalog rengi, tek grup"))
    for t in range(T):
        m = matches[t]
        if m is not None and m.name is None:
            notes.append(dict(tur="belirsiz_ton", ton=rgb2hex(reps[t]["rgb"]), mesaj=f"{rgb2hex(reps[t]['rgb'])}: {m.reason}"))
    # cekirdek LUT: temsilciye L1 <= esik olan tonlar; gurultulu kaynakta temsilcinin gurultu yaricapi icindekiler
    tone_index = {r["idx"]: t for t, r in enumerate(reps)}
    l1 = np.abs(prgb[:, None, :].astype(np.float32) - reps_rgb[None]).sum(-1) if T else np.zeros((len(present), 0))
    near = l1.argmin(1) if T else np.zeros(len(present), np.int64)
    is_core = l1.min(1) <= rc["cekirdek_l1"] if T else np.zeros(len(present), bool)
    mt = np.array([tone_index.get(int(m), -1) for m in memb]) if T else np.full(len(present), -1)
    rad = np.zeros(T)
    for t in range(T):
        sel = mt == t
        if sel.any():
            rms = float(np.sqrt((pcount[sel] * dmemb[sel] ** 2).sum() / pcount[sel].sum()))
            rad[t] = min(R, 2.5 * rms)
    core2 = (mt >= 0) & (dmemb <= rad[np.maximum(mt, 0)])
    core_tone = np.where(is_core, near, mt)
    is_core = is_core | core2
    core_lut = np.full(1 << 24, 255, np.uint8)
    core_lut[present[is_core]] = core_tone[is_core].astype(np.uint8)
    core_t = core_lut[keys]
    core_lab = np.where(core_t == 255, 255, tone_group[np.minimum(core_t, max(T - 1, 0))] if T else 255).astype(np.uint8)
    # tesadufi eslesmeleri ele: 3x3 komsulukta en az 3 ayni cekirdek piksel
    nearby_bits = np.zeros((H, W), np.uint16)
    kernel3 = np.ones((3, 3), np.float32)
    r = rc["komsuluk_px"]
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core_final = np.full((H, W), 255, np.uint8)
    for k in range(K):
        m = (core_lab == k).astype(np.uint8)
        cnt = cv2.filter2D(m, cv2.CV_8U, kernel3, borderType=cv2.BORDER_REPLICATE)
        good = (m == 1) & (cnt >= 3)
        core_final[good] = k
        nearby_bits |= (cv2.dilate(good.astype(np.uint8), kd).astype(np.uint16) << k)
    label = core_final.copy()
    cov = np.ones((H, W), np.float32)
    other = core_final.copy()
    tone = np.where(core_final == 255, 0, core_t).astype(np.uint8)
    tone_other = tone.copy()
    nc = core_final == 255
    unexpl = 0
    bad_mask = np.zeros((H, W), bool)
    if nc.any():
        ys, xs = np.nonzero(nc)
        combo = keys[ys, xs].astype(np.int64) * 65536 + nearby_bits[ys, xs]
        ucombo, inv = np.unique(combo, return_inverse=True)
        u_lab = np.zeros(len(ucombo), np.uint8)
        u_cov = np.zeros(len(ucombo), np.float32)
        u_oth = np.zeros(len(ucombo), np.uint8)
        u_t = np.zeros(len(ucombo), np.uint8)
        u_to = np.zeros(len(ucombo), np.uint8)
        u_bad = np.zeros(len(ucombo), bool)
        for i, cb in enumerate(ucombo):
            key = int(cb // 65536)
            bits = int(cb % 65536)
            c = np.array([(key >> 16) & 255, (key >> 8) & 255, key & 255], np.float32)
            cg = [k for k in range(K) if bits >> k & 1] or list(range(K))
            ct = [t for t in range(T) if tone_group[t] in cg]
            best = (1e9, ct[0], 1.0, ct[0])            # (uzaklik, kendi tonu, kaplama, diger ton)
            for a in ct:
                d = float(np.linalg.norm(c - reps_rgb[a]))
                if d < best[0]:
                    best = (d, a, 1.0, a)
            for ia, a in enumerate(ct):
                for b in ct[ia + 1:]:
                    A, B = reps_rgb[a], reps_rgb[b]
                    v = A - B
                    t = float(np.clip(np.dot(c - B, v) / max(np.dot(v, v), 1e-9), 0, 1))
                    d = float(np.linalg.norm(c - (B + t * v)))
                    if d < best[0] - 1e-6:
                        if tone_group[a] == tone_group[b]:      # ayni rengin iki tonu arasi: tam renk
                            best = (d, a if t >= 0.5 else b, 1.0, a if t >= 0.5 else b)
                        elif t >= 0.5:
                            best = (d, a, t, b)
                        else:
                            best = (d, b, 1 - t, a)
            u_t[i], u_cov[i], u_to[i] = best[1], best[2], best[3]
            u_lab[i], u_oth[i] = tone_group[best[1]], tone_group[best[3]]
            # yakinda (komsuluk_px) hic tam renkli piksel yoksa piksel bir bolgenin icidir; rengi palette yok
            u_bad[i] = best[0] > 30.0 or bits == 0
        label[ys, xs] = u_lab[inv]
        cov[ys, xs] = u_cov[inv]
        other[ys, xs] = u_oth[inv]
        tone[ys, xs] = u_t[inv]
        tone_other[ys, xs] = u_to[inv]
        bad_mask[ys, xs] = u_bad[inv]
        unexpl = int(bad_mask.sum())
    shares = np.bincount(label.ravel(), minlength=K) / total
    colors = []
    for k in range(K):
        ts = np.nonzero(tone_group == k)[0]
        mt0 = matches[ts[0]] if matches[ts[0]] is not None else None
        colors.append(ColorInfo(k, tuple(int(v) for v in reps[ts[0]]["rgb"]), float(shares[k]),
                                [rgb2hex(reps[t]["rgb"]) for t in ts], mt0))
    bg = int(np.argmax(shares))
    core_share = float((~nc).mean())
    sep = Separation(colors, bg, label, cov, other, core_share, 1 - core_share - unexpl / total, unexpl / total, arr,
                     reps_rgb, tone, tone_other, main_tone, notes)
    sep.uncertain_regions = _uncertain_regions(bad_mask, arr, index, rc, label, colors)
    return sep


def _uncertain_regions(bad, arr, index, rc, label=None, colors=None):
    """Palete ve iki renk karisimina uymayan, duz ve dolu (en az 3x3) kucuk bolgeler. Katalog eslesmesi, bolgenin
    atandigi renk grubunun katalog rengiyle ayniysa (ayni rengin farkli tonu) sorun yoktur; degilse ya da kararsizsa
    bolge baska bir renge zorla atanmis olabilir: en yakin iki katalog rengiyle raporlanir."""
    out = []
    if not bad.any():
        return out
    # yalniz duz (ic) pikseller: kenar yumusatma rampalari ve haleler renk gecisi oldugu icin duz degildir
    ys, xs = np.nonzero(bad)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 2
    Y0, Y1, X0, X1 = max(0, y0 - pad), min(bad.shape[0], y1 + pad), max(0, x0 - pad), min(bad.shape[1], x1 + pad)
    sub = cv2.GaussianBlur(arr[Y0:Y1, X0:X1].astype(np.float32), (0, 0), 1.0)
    k3 = np.ones((3, 3), np.uint8)
    rng = sum(cv2.dilate(sub[..., c], k3) - cv2.erode(sub[..., c], k3) for c in range(3))
    flat = np.zeros(bad.shape, bool)
    flat[Y0:Y1, X0:X1] = rng <= rc.get("belirsiz_duz_aralik", 30)
    bad = bad & flat
    if not bad.any():
        return out
    nl, L, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    lim = rc.get("belirsiz_bolge_min_px", 9)
    for i in range(1, nl):
        x, y, w, h, a = st[i]
        if a < lim:
            continue
        comp = (L[y:y + h, x:x + w] == i).astype(np.uint8)
        if not cv2.erode(np.pad(comp, 1), k3).any():          # en az 3x3 dolu blok (kenar dolgusu sifir)
            continue
        cm = comp.astype(bool)
        mean = arr[y:y + h, x:x + w][cm].reshape(-1, 3).mean(0)
        d = dict(bbox_px=(int(x), int(y), int(w), int(h)), alan_px=int(a), rgb=rgb2hex(np.round(mean)))
        if label is not None and colors is not None:
            k = int(np.bincount(label[y:y + h, x:x + w][cm]).argmax())
            d["atanan"] = (colors[k].match.name if colors[k].match is not None else None) or rgb2hex(colors[k].rgb)
        if index is not None:
            m = index.match(tuple(int(round(v)) for v in mean))
            d.update(katalog=m.name, en_yakin=m.tone_name, dE=round(m.dE, 1), ikinci=m.second_name,
                     ikinci_dE=None if m.second_dE is None else round(m.second_dE, 1), durum=m.confidence)
            if m.name is not None and m.name == d.get("atanan"):
                continue                                      # ayni katalog renginin tonu: dogru gruba katildi
        out.append(d)
    return out


# ------------------------------------------------- kusur temizligi (R10, R37)
@dataclass
class CleanupReport:
    seam_components: int = 0          # iki renk arasindaki cekirdeksiz ince bilesen (bilesim kusuru)
    seam_pixels: int = 0
    crumb_components: int = 0         # kirinti_px altindaki bilesen
    crumb_pixels: int = 0
    speck_components: int = 0         # alani kucuk_leke_sil_mm2 altindaki leke / delik (cevre renge katildi)
    speck_pixels: int = 0
    thin_candidates: list = field(default_factory=list)   # tek renkle cevrili cekirdeksiz bilesen (olasi ince cizgi)


def cleanup_artifacts(sep: Separation, cfg, max_iter=3, mm_per_px=None) -> CleanupReport:
    """Cekirdeksiz dikis kusurlarini, kirintilari ve kucuk lekeleri komsu renklere katar.

    - Cekirdeksiz (hic tam renkli pikseli olmayan) ve cevresinde en az iki farkli
      renk bulunan bilesen: katman birlesimi sirasinda olusan dikis kusurudur
      (orn. 10'da kirmizi/koyu haleler). Pikselleri komsu renklere dagitilir.
    - Cevresi tek renk olan cekirdeksiz bilesen gercek bir ince cizgi olabilir;
      silinmez, ince cizgi kontrolune (K2) aday olarak raporlanir.
    - kirinti_px alanina kadar bilesenler (her durumda) komsuya katilir ve raporlanir.
    - Kucuk leke (04.12.2026, kullanici istegi): alani kucuk_leke_sil_mm2'den (cikti olceginde) kucuk bilesen
      tam renkli olsa da cevre renge katilir: 1 mm'lik kirmizi nokta parca olarak kesilmez, zemindeki 1 mm'lik
      delik kapanir. Referanslarda elle tutulan en kucuk kontur 6,0 mm2 (7). mm_per_px verilmezse uygulanmaz.
    """
    rep = CleanupReport()
    lab = sep.label
    K = len(sep.colors)
    reps = np.array([c.rgb for c in sep.colors], np.float32)
    # bir renk grubunda birden fazla ton olabilir: uzaklik grubun en yakin tonuna
    gtones = [np.array([hex2rgb(h) for h in (c.members or [rgb2hex(c.rgb)])], np.float32) for c in sep.colors]
    crumb = cfg["renk"]["kirinti_px"]
    leke_mm2 = float(cfg["renk"].get("kucuk_leke_sil_mm2", 0.0)) if mm_per_px else 0.0
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(max_iter):
        core = (sep.cov >= 0.999) & (lab == sep.other)
        changed = 0
        for k in range(K):
            m = (lab == k).astype(np.uint8)
            nl, L, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            if nl <= 1:
                continue
            cc = np.bincount(L[core & (lab == k)].ravel(), minlength=nl)
            for i in range(1, nl):
                x, y, w, h, a = st[i]
                coreless = cc[i] == 0
                small = leke_mm2 > 0 and a * mm_per_px ** 2 < leke_mm2
                if not coreless and a > crumb and not small:
                    continue
                y0, y1 = max(0, y - 1), min(lab.shape[0], y + h + 1)
                x0, x1 = max(0, x - 1), min(lab.shape[1], x + w + 1)
                comp = (L[y0:y1, x0:x1] == i)
                ring = cv2.dilate(comp.astype(np.uint8), k3).astype(bool) & ~comp
                ring_labels = lab[y0:y1, x0:x1][ring]
                ring_set = [int(v) for v in np.unique(ring_labels) if v != k]
                if not ring_set:
                    continue
                if a > crumb and len(ring_set) == 1 and not small:
                    # olasi ince cizgi: korunur
                    rep.thin_candidates.append(dict(color=k, bbox=(int(x), int(y), int(w), int(h)), area_px=int(a),
                                                    surround=ring_set[0]))
                    continue
                # pikselleri komsu renklere dagit
                sub_lab = lab[y0:y1, x0:x1]
                sub_oth = sep.other[y0:y1, x0:x1]
                ys, xs = np.nonzero(comp)
                pix = sep_arr_rgb(sep, y0, x0, ys, xs)
                cand = np.array(ring_set)
                d = np.stack([np.linalg.norm(pix[:, None, :] - gtones[c][None], axis=2).min(1) for c in cand], 1)
                newl = cand[d.argmin(1)]
                o = sub_oth[ys, xs]
                use_o = np.isin(o, cand)
                newl[use_o] = o[use_o]
                sub_lab[ys, xs] = newl
                sep.cov[y0:y1, x0:x1][ys, xs] = 0.5
                if sep.tone is not None:
                    sep.tone[y0:y1, x0:x1][ys, xs] = np.array(sep.main_tone)[newl]
                changed += 1
                if a <= crumb:
                    rep.crumb_components += 1
                    rep.crumb_pixels += int(a)
                elif small:
                    rep.speck_components += 1
                    rep.speck_pixels += int(a)
                else:
                    rep.seam_components += 1
                    rep.seam_pixels += int(a)
        if not changed:
            break
    # tekrar eden aday kayitlarini ayikla (yinelemeler)
    seen = set()
    uniq = []
    for t in rep.thin_candidates:
        key = (t["color"], t["bbox"])
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    rep.thin_candidates = uniq
    return rep


def sep_arr_rgb(sep, y0, x0, ys, xs):
    return sep.rgb[y0 + ys, x0 + xs].astype(np.float32)


# ---------------------------------------------------------------- katalog (R11)
@dataclass
class CatalogMatch:
    rgb: tuple
    name: str | None                 # Belirsiz ise None
    tone: str | None
    tone_source: str | None
    dE: float
    second_name: str | None
    second_dE: float | None
    confidence: str                  # Kesin | Yuksek | Belirsiz
    material: str | None
    reason: str | None = None        # Belirsiz ise neden (iki renk arasinda / katalogda karsiligi yok)
    tone_name: str | None = None     # en yakin katalog renginin adi (Belirsiz olsa da)
    tolerance: float | None = None   # en yakin rengin toleransi (dE2000)


class CatalogIndex:
    """Kilitli katalogun CIE Lab karsiliklari ve renk basina CIEDE2000 toleranslari (katalog dosyasi degismez).

    Bir ton x, en yakin katalog rengi c1'e (uzaklik d1) ve ondan sonraki en yakin baska renk c2'ye (d2) gore:
      - Kesin   : d1 <= kesin_dE ve komsu ayrimi saglanir
      - Yuksek  : d1 <= tolerans(c1) ve komsu ayrimi saglanir
      - Belirsiz: d1 <= tolerans(c1) ama x iki rengin arasindaki kararsiz bolgede (zorla atanmaz), ya da
                  d1 > tolerans(c1) (katalogda karsiligi yok)
    Komsu ayrimi: d2 - d1 >= ikinci_aday_fark_min ve d1 <= goreli_oran_max * d2. Iki katalog rengi birbirine ne kadar
    yakinsa aralarindaki kararsiz bolge o kadar dar ve her birinin o yondeki kabul siniri o kadar kucuk olur.
    tolerans(c): katalogdaki 'eslesme_toleransi' blogundan; yoksa otomatik = tolerans_kat x en yakin baska renge
    uzaklik, [yuksek_dE, tolerans_ust_dE] araliginda."""

    def __init__(self, catalog, cfg):
        ce = cfg["katalog_eslesme"]
        self.names = [e["ad"] for e in catalog["renkler"]]
        self.materials = [e.get("malzeme") for e in catalog["renkler"]]
        tones = [(ci, t["rgb"], t.get("kaynak")) for ci, e in enumerate(catalog["renkler"]) for t in e["tonlar"]]
        self.tone_color = np.array([t[0] for t in tones])
        self.tone_hex = [t[1] for t in tones]
        self.tone_src = [t[2] for t in tones]
        self.tone_lab = _lab(np.array([hex2rgb(h) for h in self.tone_hex]))
        n = len(self.names)
        A, B = np.broadcast_arrays(self.tone_lab[:, None, :], self.tone_lab[None, :, :])
        Dt = deltaE_ciede2000(A, B)
        self.color_dist = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(n):
                if i != j:
                    self.color_dist[i, j] = Dt[np.ix_(self.tone_color == i, self.tone_color == j)].min()
        self.nearest = self.color_dist.min(1) if n > 1 else np.full(n, np.inf)
        self.kesin = float(ce["kesin_dE"])
        self.margin = float(ce["ikinci_aday_fark_min"])
        self.rho = float(ce.get("goreli_oran_max", 1.0))
        lo, hi = float(ce["yuksek_dE"]), float(ce.get("tolerans_ust_dE", ce["yuksek_dE"]))
        auto = np.clip(float(ce.get("tolerans_kat", 0.0)) * self.nearest, lo, hi)
        self.auto = np.round(auto * 2) / 2
        user = catalog.get("eslesme_toleransi") or {}
        if not isinstance(user, dict):
            raise ValueError("katalog: eslesme_toleransi 'renk adi: dE' biciminde olmali")
        unknown = [k for k in user if k not in self.names]
        if unknown:
            raise ValueError(f"katalog eslesme_toleransi: katalogda olmayan renk adi: {', '.join(map(str, unknown))}")
        tol = []
        for i, nm in enumerate(self.names):
            v = float(user[nm]) if nm in user else float(self.auto[i])
            if not (self.kesin <= v <= 30.0):
                raise ValueError(f"katalog eslesme_toleransi: {nm} = {v} gecersiz ({self.kesin}-30 arasi olmali)")
            tol.append(v)
        self.tol = np.array(tol)
        self.tol_source = ["katalog" if nm in user else "otomatik" for nm in self.names]

    def toward(self, i, j):
        """c_i'nin c_j yonundeki kabul siniri (iki katalog rengini birlestiren dogru uzerinde, dE2000)."""
        D = self.color_dist[i, j]
        return float(max(0.0, min(self.tol[i], self.rho * D / (1 + self.rho), (D - self.margin) / 2)))

    def classify_lab(self, lab):
        lab = np.asarray(lab, np.float64).reshape(-1, 3)
        N, nt, n = len(lab), len(self.tone_lab), len(self.names)
        dt = np.empty((N, nt))
        for k in range(nt):
            dt[:, k] = _de(lab, self.tone_lab[k])
        dc = np.full((N, n), np.inf)
        best_tone = np.zeros((N, n), np.int64)
        for ci in range(n):
            cols = np.nonzero(self.tone_color == ci)[0]
            j = dt[:, cols].argmin(1)
            dc[:, ci] = dt[np.arange(N), cols[j]]
            best_tone[:, ci] = cols[j]
        order = np.argsort(dc, 1, kind="stable")
        ar = np.arange(N)
        c1 = order[:, 0]
        c2 = order[:, 1] if n > 1 else order[:, 0]
        d1 = dc[ar, c1]
        d2 = dc[ar, c2] if n > 1 else np.full(N, np.inf)
        rel = (d2 - d1 >= self.margin) & (d1 <= self.rho * d2)
        within = d1 <= self.tol[c1]
        status = np.where(~within, 3, np.where(~rel, 2, np.where(d1 <= self.kesin, 0, 1)))
        return dict(c1=c1, c2=c2, d1=d1, d2=d2, t1=best_tone[ar, c1], status=status)

    def match_from(self, cl, k, rgb):
        st = int(cl["status"][k])
        c1, c2 = int(cl["c1"][k]), int(cl["c2"][k])
        d1, d2 = float(cl["d1"][k]), float(cl["d2"][k])
        t1 = int(cl["t1"][k])
        conf = ("Kesin", "Yüksek", "Belirsiz", "Belirsiz")[st]
        reason = None
        if st == 2:
            reason = (f"{self.names[c1]} (dE {d1:.1f}) ile {self.names[c2]} (dE {d2:.1f}) arasinda kararsiz; "
                      f"zorla atanmadi, onay gerekli")
        elif st == 3:
            reason = (f"katalogda karsiligi yok: en yakin {self.names[c1]} dE {d1:.1f} > tolerans {self.tol[c1]:.1f}; "
                      f"onay gerekli")
        ok = st <= 1
        return CatalogMatch(tuple(int(v) for v in rgb), self.names[c1] if ok else None, self.tone_hex[t1],
                            self.tone_src[t1], d1, self.names[c2] if len(self.names) > 1 else None,
                            d2 if len(self.names) > 1 else None, conf, self.materials[c1] if ok else None,
                            reason, self.names[c1], float(self.tol[c1]))

    def match(self, rgb):
        return self.match_from(self.classify_lab(_lab(rgb)), 0, rgb)


def match_catalog(rgb, catalog, cfg) -> CatalogMatch:
    return CatalogIndex(catalog, cfg).match(rgb)
