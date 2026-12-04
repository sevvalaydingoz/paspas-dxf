"""Adim 5: ince cizgi analizi ve detay koruma (R37-R39, K2, K10).

- Genislik piksel sayisiyla degil, kaplama (alfa) toplamiyla fiziksel olarak olculur.
- < 0,2 mm cizgi yalniz guvenilir olcumde orta cizgi adayi olur; K10 geregi grubu
  referanslardan belirlenemedigi icin sistem otomatik islem yapmaz: dosya
  "onay bekliyor" durumuna gecer, DXF yazilmaz.
- Belirsiz durumlarda mevcut kontur korunur ve raporlanir.
- Hicbir detay alanina gore silinmez; yalniz kirinti_px altindaki kenar yumusatma
  kirintilari, iki renk arasindaki dikis kusurlari ve (04.12.2026'dan beri, kullanici istegi)
  alani kucuk_leke_sil_mm2 altindaki lekeler komsuya katilir (raporlanir).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class ThinItem:
    kind: str            # "ince_kontur" | "piksel_alti_cizgi"
    color: int
    bbox_px: tuple
    width_mm: float
    width_std_mm: float
    length_mm: float
    status: str          # "kontur" | "belirsiz" | "orta_cizgi_adayi"
    note: str = ""
    reliable: bool = False


@dataclass
class ThinReport:
    items: list = field(default_factory=list)
    necks: list = field(default_factory=list)       # yapisik harf / dar boyun uyarilari
    removed_crumbs: int = 0
    removed_crumb_px: int = 0
    removed_seams: int = 0
    removed_seam_px: int = 0
    removed_specks: int = 0           # alani kucuk_leke_sil_mm2 altindaki leke / delik (cevre renge katildi)
    removed_speck_px: int = 0
    lost_components: list = field(default_factory=list)
    residual_specks: int = 0          # aciklanamayan kucuk izler (rapor icin; cogu kenar kalintisi)
    residual_px: int = 0

    @property
    def needs_approval(self):
        """K10: guvenilir orta cizgi adayi varsa otomatik islem yapilmaz."""
        return any(i.status == "orta_cizgi_adayi" for i in self.items)

    @property
    def detail_loss(self):
        """Konturu olusmamis, guvenilir olculen belirgin ince iz (detay kaybi)."""
        return [i for i in self.items if i.kind == "piksel_alti_cizgi" and i.reliable and i.width_mm >= 0.15]


def _classify(w, std, cfg, reliable=True, contoured=True):
    t = cfg["ince_cizgi"]
    th, m, sd = t["esik_mm"], t["guven_payi_mm"], t["tutarlilik_std_mm"]
    if contoured and w >= th + m:
        return "kontur"
    if reliable and w < th - m and std <= sd:
        return "orta_cizgi_adayi"
    return "belirsiz"


def _profile_width(mask_cov, skel, mmpp):
    """Genislik = kaplama toplami / iskelet uzunlugu; std yerel pencerelerden."""
    L = max(int(skel.sum()), 1)
    w = float(mask_cov.sum()) / L
    ys, xs = np.nonzero(skel)
    loc = []
    for y, x in zip(ys[::5], xs[::5]):
        y0, y1, x0, x1 = max(0, y - 3), y + 4, max(0, x - 3), x + 4
        s = skel[y0:y1, x0:x1].sum()
        if s:
            loc.append(mask_cov[y0:y1, x0:x1].sum() / s)
    std = float(np.std(loc)) if len(loc) > 2 else 0.0
    return w * mmpp, std * mmpp, L * mmpp


def analyze(sep, vec, cleanup_rep, sc, cfg) -> ThinReport:
    rep = ThinReport(removed_crumbs=cleanup_rep.crumb_components, removed_crumb_px=cleanup_rep.crumb_pixels,
                     removed_seams=cleanup_rep.seam_components, removed_seam_px=cleanup_rep.seam_pixels,
                     removed_specks=getattr(cleanup_rep, "speck_components", 0),
                     removed_speck_px=getattr(cleanup_rep, "speck_pixels", 0))
    mmpp = sc.px_mm * sc.s
    H, W = sep.label.shape
    k3 = np.ones((3, 3), np.uint8)
    # 1) konturlu ince bolgeler: en kalin yeri 0,5 mm'den ince
    thick_lim_px = 0.5 / mmpp
    for r in vec.regions:
        if r.label == sep.background:
            continue
        x, y, w, h = r.bbox
        y0, y1, x0, x1 = max(0, y - 2), min(H, y + h + 2), max(0, x - 2), min(W, x + w + 2)
        m = vec.region_map[y0:y1, x0:x1] == r.id
        dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if 2 * dt.max() > thick_lim_px + 1:
            continue
        lab = sep.label[y0:y1, x0:x1]
        cov = sep.cov[y0:y1, x0:x1]
        oth = sep.other[y0:y1, x0:x1]
        ring = cv2.dilate(m.astype(np.uint8), k3).astype(bool) & ~m
        c = np.where(m, cov, 0) + np.where(ring & (oth == r.label), 1 - cov, 0)
        sk = skeletonize(m)
        wmm, std, Lmm = _profile_width(c, sk, mmpp)
        tc = cfg["ince_cizgi"]
        reliable = sk.sum() >= tc["guvenilir_min_uzunluk_px"] and std <= tc["tutarlilik_std_mm"]
        st = _classify(wmm, std, cfg, reliable=reliable)
        rep.items.append(ThinItem("ince_kontur", r.label, r.bbox, wmm, std, Lmm, st,
                                  "kontur korunur" if st != "orta_cizgi_adayi" else "orta cizgi adayi; K10: onay gerekli",
                                  reliable))
    # 2) piksel alti cizgiler: iki renk karisimi ile aciklanamayan, tek renkle cevrili izler
    reps = np.array([c.rgb for c in sep.colors], np.float32)
    if getattr(sep, "tones", None) is not None and len(sep.tones) > len(reps):    # bir grupta birden fazla ton
        pred = sep.cov[..., None] * sep.tones[sep.tone] + (1 - sep.cov[..., None]) * sep.tones[sep.tone_other]
    else:
        pred = sep.cov[..., None] * reps[sep.label] + (1 - sep.cov[..., None]) * reps[sep.other]
    res = np.linalg.norm(sep.rgb.astype(np.float32) - pred, axis=2)
    bad = (res > 30).astype(np.uint8)
    nl, L, st_, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    for i in range(1, nl):
        x, y, w, h, a = st_[i]
        rep.residual_specks += 1
        rep.residual_px += int(a)
        if a < 4:
            continue
        y0, y1, x0, x1 = max(0, y - 1), min(H, y + h + 1), max(0, x - 1), min(W, x + w + 1)
        comp = L[y0:y1, x0:x1] == i
        ring = cv2.dilate(comp.astype(np.uint8), k3).astype(bool) & ~comp
        rl = np.unique(sep.label[y0:y1, x0:x1][ring])
        if len(rl) != 1:
            continue                      # iki renk arasinda: dikis kusuru, ince cizgi degil
        s = int(rl[0])
        pix = sep.rgb[y0:y1, x0:x1][comp].astype(np.float32)
        best, bt, bc = None, None, None
        for cidx in range(len(reps)):
            if cidx == s:
                continue
            v = reps[cidx] - reps[s]
            t = np.clip(((pix - reps[s]) @ v) / max(v @ v, 1e-9), 0, 1)
            d = np.linalg.norm(pix - (reps[s] + t[:, None] * v), axis=1).mean()
            if best is None or d < best:
                best, bt, bc = d, t, cidx
        if best is None or best > 30:
            continue
        cmap = np.zeros(comp.shape, np.float32)
        cmap[comp] = bt
        sk = skeletonize(comp)
        wmm, std, Lmm = _profile_width(cmap, sk, mmpp)
        tc = cfg["ince_cizgi"]
        reliable = (sk.sum() >= tc["guvenilir_min_uzunluk_px"] and float(bt.mean()) >= tc["guvenilir_min_kaplama"]
                    and std <= tc["tutarlilik_std_mm"])
        stt = _classify(wmm, std, cfg, reliable=reliable, contoured=False)
        rep.items.append(ThinItem("piksel_alti_cizgi", bc, (int(x), int(y), int(w), int(h)), wmm, std, Lmm, stt,
                                  "konturu olusmadi (komsu renge katildi); "
                                  + ("guvenilir olcum" if reliable else "72 DPI'de guvenilir olculemiyor, kalinti olabilir"),
                                  reliable))
    # 3) dar boyun / yapisik harf: 1 px asindirma bolgeyi buyuk parcalara ayiriyorsa
    for r in vec.regions:
        if r.label == sep.background or r.area_px < 60:
            continue
        x, y, w, h = r.bbox
        m = (vec.region_map[y:y + h, x:x + w] == r.id).astype(np.uint8)
        er = cv2.erode(m, k3)
        n2, _, st2, _ = cv2.connectedComponentsWithStats(er, connectivity=4)
        big = [j for j in range(1, n2) if st2[j, 4] >= 20]
        if len(big) >= 2:
            rep.necks.append(dict(color=r.label, bbox_px=r.bbox, parts=len(big)))
    # 4) detay kaybi: her etiket bileseninin bir vektor bolgesi olmali
    vec_ids = {r.id for r in vec.regions if r.loops}
    for r in vec.regions:
        if r.id not in vec_ids and not r.touches_frame:
            rep.lost_components.append(dict(color=r.label, bbox_px=r.bbox, area_px=r.area_px))
    return rep
