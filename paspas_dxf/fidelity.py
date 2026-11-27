"""Kontur dogrulugu olcumu (R06): vektor bolgeleri TIFF piksel uzayinda rasterlestirilir."""
from __future__ import annotations

import cv2
import numpy as np

from .bezier import flatten
from .vectorize import loop_segments


def rasterize_regions(vec, region_ids, ss=4, tol=0.05):
    """Verilen bolgeleri (dis kontur + delikler, cift-tek kurali) ss kat ornekleme ile rasterlestirir."""
    H, W = vec.H, vec.W
    img = np.zeros((H * ss, W * ss), np.uint8)
    for rid in region_ids:
        for li in vec.regions[rid].loops:
            P = flatten(loop_segments(vec, vec.loops[li]), tol)
            q = np.round((P + 0.0) * ss * 16).astype(np.int32)
            tmp = np.zeros_like(img)
            cv2.fillPoly(tmp, [q], 1, lineType=cv2.LINE_8, shift=4)
            img ^= tmp
    return cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def mean_deviation_px(vec, label, colors_k=None):
    """Renk basina: (vektor alani XOR etiket alani) / etiket sinir uzunlugu -> ortalama sapma (px)."""
    res = {}
    ks = colors_k if colors_k is not None else sorted({r.label for r in vec.regions})
    for k in ks:
        rids = [r.id for r in vec.regions if r.label == k and not r.touches_frame]
        if not rids:
            continue
        cov = rasterize_regions(vec, rids)
        mask = np.isin(vec.region_map, rids).astype(np.float32)
        xor = np.abs(cov - mask).sum()
        cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        per = sum(cv2.arcLength(c, True) for c in cs)
        res[k] = (xor / max(per, 1e-9), float(per))
    return res
