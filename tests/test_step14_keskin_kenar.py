"""Adim 17: keskin (kenar yumusatmasiz) kaynakta dalgali cizgi duzeltmesi ve kucuk leke silme
(04.12.2026 kullanici istegi). Sentetik goruntuler kullanilir (sirket verisi yok)."""
import copy

import cv2
import numpy as np

from paspas_dxf.bezier import flatten
from paspas_dxf.colors import cleanup_artifacts, separate
from paspas_dxf.settings import load_config
from paspas_dxf.vectorize import vectorize

CFG = load_config()
OFF = copy.deepcopy(CFG)
OFF["vektor"]["keskin_kenar_px"] = 0.0
BG, FG, RED = (0x23, 0x23, 0x23), (255, 255, 255), (230, 20, 30)
MM_PX = 25.4 / 72                     # 72 DPI, olcek 1


def _sharp():
    """Kenar yumusatmasiz cizim (piksel merdiveni): egik govde, halka, kucuk goz."""
    a = np.zeros((300, 520, 3), np.uint8)
    a[:] = BG
    cv2.fillPoly(a, [np.array([[40, 260], [80, 260], [120, 40], [80, 40]], np.int32)], FG, cv2.LINE_8)
    cv2.circle(a, (250, 150), 80, FG, -1, cv2.LINE_8)
    cv2.circle(a, (250, 150), 45, BG, -1, cv2.LINE_8)
    cv2.ellipse(a, (430, 150), (8, 5), 20, 0, 360, FG, -1, cv2.LINE_8)
    return a


def _vec(img, cfg=CFG):
    sep = separate(img, cfg)
    cleanup_artifacts(sep, cfg)
    return vectorize(sep.label, sep.cov, sep.other, cfg, sep.rgb, [c.rgb for c in sep.colors])


def _inner(vec):
    return [c for c in vec.chains if c.left != vec.outside and c.right != vec.outside]


def _chain_at(vec, x, y):
    return min(_inner(vec), key=lambda c: np.min(np.linalg.norm(c.pts - [x, y], axis=1)))


def _inflections(P, ds=1.0):
    """1 px araliklarla orneklenen egride egrilik isaret degisimi sayisi (dalga olcusu)."""
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    t = np.arange(0, s[-1], ds)
    R = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    v = np.diff(R, axis=0)
    a = np.arctan2(v[:, 1], v[:, 0])
    th = np.angle(np.exp(1j * (np.roll(a, -1) - a)))
    sg = th[np.abs(th) > np.radians(1.0)]
    return int((np.sign(sg) != np.sign(np.roll(sg, 1))).sum()) if len(sg) > 1 else 0


def _area(Q):
    Q = np.asarray(Q, float)
    return 0.5 * abs(float(np.dot(Q[:, 0], np.roll(Q[:, 1], 1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], 1))))


def _is_straight(b):
    d = b[3] - b[0]
    L = np.linalg.norm(d)
    if L < 1e-9:
        return True
    n = np.array([-d[1], d[0]]) / L
    return abs((b[1] - b[0]) @ n) < 1e-6 and abs((b[2] - b[0]) @ n) < 1e-6


def test_sharp_source_is_smoothed():
    v = _vec(_sharp())
    assert v.source_width < 2.0                                  # bulanik kaynak degil
    assert all(c.regular and c.smoothed for c in _inner(v))


def test_slanted_stem_straight():
    v = _vec(_sharp())
    s = _chain_at(v, 100, 150)
    assert len(s.segs) == 4 and all(_is_straight(b) for b in s.segs), "egik govde 4 duz kenar olmali"


def test_ring_without_waves():
    v, o = _vec(_sharp()), _vec(_sharp(), OFF)
    for r0, x in [(80, 330), (45, 295)]:
        c, c0 = _chain_at(v, x, 150), _chain_at(o, x, 150)
        P = flatten(c.segs, 0.1)
        assert _inflections(P) == 0
        assert _inflections(flatten(c0.segs, 0.1)) >= 8           # kapaliyken merdiven dalgasi
        r = np.linalg.norm(P - [250, 150], axis=1)
        assert abs(r.mean() - r0) < 1.0 and r.std() < 0.02 * r0


def test_small_shape_kept():
    v = _vec(_sharp())
    e = _chain_at(v, 430, 150)
    a0, a1 = _area(e.pts), _area(flatten(e.segs, 0.1))
    assert e.smoothed and abs(a1 - a0) <= 0.06 * a0


def test_sharp_smoothing_can_be_disabled():
    assert not any(c.smoothed or c.regular for c in _inner(_vec(_sharp(), OFF)))


def _specks():
    a = np.zeros((200, 300, 3), np.uint8)
    a[:] = BG
    a[20:180, 20:120] = FG
    a[60:65, 60:65] = BG                 # beyaz parcada 5x5 delik (3,1 mm2)
    a[20:120, 180:280] = RED
    a[150:155, 150:155] = RED            # 5x5 kirmizi leke (3,1 mm2)
    a[150:157, 200:207] = RED            # 7x7 kirmizi parca (6,1 mm2 > 5): korunur
    return a


def test_small_specks_removed():
    sep = separate(_specks(), CFG)
    rep = cleanup_artifacts(sep, CFG, mm_per_px=MM_PX)
    lab = sep.label
    bg, white, red = lab[5, 5], lab[100, 70], lab[50, 230]
    assert lab[62, 62] == white                                  # delik kapandi
    assert lab[152, 152] == bg                                   # leke zemine katildi
    assert lab[153, 203] == red                                  # esik ustu parca kaldi
    assert rep.speck_components == 2 and rep.speck_pixels == 50


def test_specks_kept_without_scale_or_when_off():
    for cfg, mm in [(CFG, None), ({**CFG, "renk": {**CFG["renk"], "kucuk_leke_sil_mm2": 0.0}}, MM_PX)]:
        sep = separate(_specks(), cfg)
        rep = cleanup_artifacts(sep, cfg, mm_per_px=mm)
        lab = sep.label
        assert lab[62, 62] == lab[5, 5] and lab[152, 152] == lab[50, 230]
        assert rep.speck_components == 0
