"""Adim 8: grup etiketleri - Liberation Sans glif konturlari, kapali kubik Bezier halkalar (R30-R32).
Referanslarda etiketler yazi nesnesi degil kontur spline'dir (Arial benzeri); burada metrik uyumlu Liberation Sans (OFL)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

from .bezier import exact_bbox, straight
from .settings import FONT_PATH


class _BezierPen(BasePen):
    """Glif cizimini kubik Bezier halkalarina cevirir (TrueType kuadratik -> kubik, tam donusum)."""

    def __init__(self, glyphset):
        super().__init__(glyphset)
        self.loops, self.cur, self.p0, self.start = [], None, None, None

    def _moveTo(self, p):
        self.cur, self.p0 = [], np.asarray(p, float)
        self.start = self.p0

    def _lineTo(self, p):
        p = np.asarray(p, float)
        if np.linalg.norm(p - self.p0) > 1e-9:
            self.cur.append(straight(self.p0, p))
        self.p0 = p

    def _curveToOne(self, a, b, c):
        c = np.asarray(c, float)
        self.cur.append(np.array([self.p0, a, b, c], float))
        self.p0 = c

    def _qCurveToOne(self, q, p):
        q, p = np.asarray(q, float), np.asarray(p, float)
        self.cur.append(np.array([self.p0, self.p0 + 2 / 3 * (q - self.p0), p + 2 / 3 * (q - p), p]))
        self.p0 = p

    def _closePath(self):
        if self.cur is None:
            return
        if np.linalg.norm(self.p0 - self.start) > 1e-9:
            self._lineTo(self.start)
        if self.cur:
            self.loops.append(self.cur)
        self.cur = None

    _endPath = _closePath


@lru_cache(maxsize=1)
def _font():
    f = TTFont(str(FONT_PATH))
    return f, f.getGlyphSet(), f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm


def tr_lower(s):
    """Turkce kucuk harf (I -> i-noktasiz, I-noktali -> i)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def render_text(text, em_mm):
    """Metni konturlara cevirir. Doner: (halkalar [segment listesi], murekkep kutusu (x0,y0,x1,y1)).
    Taban cizgisi y=0, ilk karakter x=0'dan baslar. Karakter fontta yoksa ValueError."""
    font, gs, cmap, hmtx, upm = _font()
    k = em_mm / upm
    loops = []
    x = 0.0
    for ch in text:
        g = cmap.get(ord(ch))
        if g is None:
            raise ValueError(f"Fontta karakter yok: {ch!r}")
        pen = _BezierPen(gs)
        gs[g].draw(pen)
        for lp in pen.loops:
            loops.append([b * k + (x, 0.0) for b in lp])
        x += hmtx[g][0] * k
    if not loops:
        return [], (0.0, 0.0, x, 0.0)
    return loops, exact_bbox(loops)          # murekkep kutusu (egrinin kendisi, kontrol noktalari degil)


def place_label(text, em_mm, cx, bottom_y):
    """Etiketi murekkep kutusu ortasi cx'te, alt kenari bottom_y'de olacak sekilde yerlestirir."""
    loops, (x0, y0, x1, y1) = render_text(text, em_mm)
    dx, dy = cx - (x0 + x1) / 2, bottom_y - y0
    return [[b + (dx, dy) for b in lp] for lp in loops], (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


def space_width(em_mm):
    font, gs, cmap, hmtx, upm = _font()
    return hmtx[cmap[ord(" ")]][0] * em_mm / upm
