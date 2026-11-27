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
    rgb: tuple
    share: float                     # piksel payi (birlesen tonlar dahil)
    members: list = field(default_factory=list)   # birlestirilen tonlar (hex)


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


def _keys(arr):
    return (arr[..., 0].astype(np.int32) << 16) | (arr[..., 1].astype(np.int32) << 8) | arr[..., 2].astype(np.int32)


def separate(arr, cfg) -> Separation:
    rc = cfg["renk"]
    H, W, _ = arr.shape
    keys = _keys(arr)
    counts = np.bincount(keys.ravel(), minlength=1 << 24)
    total = keys.size
    cand = np.nonzero(counts > rc["baskin_esik_pay"] * total)[0]
    cand = cand[np.argsort(-counts[cand])]
    cand_rgb = [((k >> 16) & 255, (k >> 8) & 255, k & 255) for k in cand]
    # R09: dE2000 < esik olan adaylari birlestir (en sik ton temsilci)
    reps = []
    for k, c in zip(cand, cand_rgb):
        for r in reps:
            if delta_e(c, r["rgb"]) < rc["ton_birlestirme_dE"]:
                r["keys"].append(k)
                break
        else:
            reps.append(dict(rgb=c, keys=[k]))
    # uretim rengi olmak icin dolu ic bolge sart: hic 3x3 dolu blogu olmayan ve iki baska
    # rengin karisim dogrusu uzerinde duran ton, ara tondur (orn. ince cizginin kenar tonu)
    if len(reps) > 2:
        keep = []
        for i, r in enumerate(reps):
            exact = np.isin(keys, np.array(r["keys"], dtype=np.int32)).astype(np.uint8)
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
    reps_rgb = np.array([r["rgb"] for r in reps], dtype=np.float32)
    K = len(reps)
    # cekirdek LUT: temsilciye L1 <= esik olan tum tonlar
    present = np.nonzero(counts)[0]
    prgb = np.stack([(present >> 16) & 255, (present >> 8) & 255, present & 255], 1).astype(np.float32)
    l1 = np.abs(prgb[:, None, :] - reps_rgb[None]).sum(-1)
    near = l1.argmin(1)
    is_core = l1.min(1) <= rc["cekirdek_l1"]
    core_lut = np.full(1 << 24, 255, np.uint8)
    core_lut[present[is_core]] = near[is_core].astype(np.uint8)
    core_lab = core_lut[keys]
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
    nc = core_final == 255
    unexpl = 0
    if nc.any():
        ys, xs = np.nonzero(nc)
        combo = keys[ys, xs].astype(np.int64) * 65536 + nearby_bits[ys, xs]
        ucombo, inv = np.unique(combo, return_inverse=True)
        u_lab = np.zeros(len(ucombo), np.uint8)
        u_cov = np.zeros(len(ucombo), np.float32)
        u_oth = np.zeros(len(ucombo), np.uint8)
        u_bad = np.zeros(len(ucombo), bool)
        for i, cb in enumerate(ucombo):
            key = int(cb // 65536)
            bits = int(cb % 65536)
            c = np.array([(key >> 16) & 255, (key >> 8) & 255, key & 255], np.float32)
            cands = [k for k in range(K) if bits >> k & 1] or list(range(K))
            best = (1e9, cands[0], 1.0, cands[0])
            for a in cands:
                d = float(np.linalg.norm(c - reps_rgb[a]))
                if d < best[0]:
                    best = (d, a, 1.0, a)
            for ia, a in enumerate(cands):
                for b in cands[ia + 1:]:
                    A, B = reps_rgb[a], reps_rgb[b]
                    v = A - B
                    t = float(np.clip(np.dot(c - B, v) / max(np.dot(v, v), 1e-9), 0, 1))
                    d = float(np.linalg.norm(c - (B + t * v)))
                    if d < best[0] - 1e-6:
                        if t >= 0.5:
                            best = (d, a, t, b)
                        else:
                            best = (d, b, 1 - t, a)
            u_lab[i], u_cov[i], u_oth[i] = best[1], best[2], best[3]
            u_bad[i] = best[0] > 30.0
        label[ys, xs] = u_lab[inv]
        cov[ys, xs] = u_cov[inv]
        other[ys, xs] = u_oth[inv]
        unexpl = int(u_bad[inv].sum())
    shares = np.bincount(label.ravel(), minlength=K) / total
    colors = []
    for i, rp in enumerate(reps):
        colors.append(ColorInfo(i, tuple(int(v) for v in rp["rgb"]), float(shares[i]),
                                [rgb2hex(((k >> 16) & 255, (k >> 8) & 255, k & 255)) for k in rp["keys"]]))
    bg = int(np.argmax(shares))
    core_share = float((~nc).mean())
    return Separation(colors, bg, label, cov, other, core_share, 1 - core_share - unexpl / total, unexpl / total, arr)


# ------------------------------------------------- kusur temizligi (R10, R37)
@dataclass
class CleanupReport:
    seam_components: int = 0          # iki renk arasindaki cekirdeksiz ince bilesen (bilesim kusuru)
    seam_pixels: int = 0
    crumb_components: int = 0         # kirinti_px altindaki bilesen
    crumb_pixels: int = 0
    thin_candidates: list = field(default_factory=list)   # tek renkle cevrili cekirdeksiz bilesen (olasi ince cizgi)


def cleanup_artifacts(sep: Separation, cfg, max_iter=3) -> CleanupReport:
    """Cekirdeksiz dikis kusurlarini ve kirintilari komsu renklere katar.

    - Cekirdeksiz (hic tam renkli pikseli olmayan) ve cevresinde en az iki farkli
      renk bulunan bilesen: katman birlesimi sirasinda olusan dikis kusurudur
      (orn. 10'da kirmizi/koyu haleler). Pikselleri komsu renklere dagitilir.
    - Cevresi tek renk olan cekirdeksiz bilesen gercek bir ince cizgi olabilir;
      silinmez, ince cizgi kontrolune (K2) aday olarak raporlanir.
    - kirinti_px alanina kadar bilesenler (her durumda) komsuya katilir ve raporlanir.
    """
    rep = CleanupReport()
    lab = sep.label
    K = len(sep.colors)
    reps = np.array([c.rgb for c in sep.colors], np.float32)
    crumb = cfg["renk"]["kirinti_px"]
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
                if not coreless and a > crumb:
                    continue
                y0, y1 = max(0, y - 1), min(lab.shape[0], y + h + 1)
                x0, x1 = max(0, x - 1), min(lab.shape[1], x + w + 1)
                comp = (L[y0:y1, x0:x1] == i)
                ring = cv2.dilate(comp.astype(np.uint8), k3).astype(bool) & ~comp
                ring_labels = lab[y0:y1, x0:x1][ring]
                ring_set = [int(v) for v in np.unique(ring_labels) if v != k]
                if not ring_set:
                    continue
                if a > crumb and len(ring_set) == 1:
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
                d = np.linalg.norm(pix[:, None, :] - reps[cand][None], axis=2)
                newl = cand[d.argmin(1)]
                o = sub_oth[ys, xs]
                use_o = np.isin(o, cand)
                newl[use_o] = o[use_o]
                sub_lab[ys, xs] = newl
                sep.cov[y0:y1, x0:x1][ys, xs] = 0.5
                changed += 1
                if a <= crumb:
                    rep.crumb_components += 1
                    rep.crumb_pixels += int(a)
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


def match_catalog(rgb, catalog, cfg) -> CatalogMatch:
    ce = cfg["katalog_eslesme"]
    L = lab_of(rgb)
    tones = []
    for entry in catalog["renkler"]:
        for t in entry["tonlar"]:
            tones.append((float(deltaE_ciede2000(L, lab_of(hex2rgb(t["rgb"])))), entry["ad"], t["rgb"], t["kaynak"], entry.get("malzeme")))
    tones.sort(key=lambda x: x[0])
    best = tones[0]
    other = next((t for t in tones if t[1] != best[1]), None)
    margin = (other[0] - best[0]) if other else 1e9
    if best[0] <= ce["kesin_dE"]:
        conf = "Kesin"
    elif best[0] <= ce["yuksek_dE"] and margin >= ce["ikinci_aday_fark_min"]:
        conf = "Yüksek"
    else:
        conf = "Belirsiz"
    name = best[1] if conf != "Belirsiz" else None
    return CatalogMatch(tuple(rgb), name, best[2], best[3], best[0],
                        other[1] if other else None, other[0] if other else None, conf,
                        best[4] if conf != "Belirsiz" else None)
