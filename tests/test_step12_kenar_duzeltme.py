"""Adim 12: bulanik / dusuk cozunurluklu kaynaktan buyutulmus TIFF'lerde kenar duzeltme.
Sentetik goruntuler kullanilir (sirket verisi yok)."""
import copy

import cv2
import numpy as np

from paspas_dxf.bezier import flatten
from paspas_dxf.colors import cleanup_artifacts, separate
from paspas_dxf.fidelity import mean_deviation_px
from paspas_dxf.settings import load_config
from paspas_dxf.vectorize import Chain, _regular_ok, loop_segments, vectorize

CFG = load_config()
BG, FG = (0x23, 0x23, 0x23), (255, 255, 255)


def _shapes(img, s):
    """Duz kenarli harf benzeri bicimler + dar yarikli U + daire (s: olcek)."""
    def R(x0, y0, x1, y1):
        cv2.rectangle(img, (int(x0 * s), int(y0 * s)), (int(x1 * s) - 1, int(y1 * s) - 1), FG, -1)
    # H
    R(10, 20, 18, 80); R(34, 20, 42, 80); R(18, 46, 34, 54)
    # E
    R(55, 20, 63, 80); R(63, 20, 85, 28); R(63, 46, 80, 54); R(63, 72, 85, 80)
    # U (iki kol arasinda dar yarik) : kollar 8, yarik 3 birim
    R(100, 20, 108, 80); R(111, 20, 119, 80); R(100, 72, 119, 80)
    # daire
    cv2.circle(img, (int(150 * s), int(50 * s)), int(25 * s), FG, -1, cv2.LINE_AA)
    cv2.circle(img, (int(150 * s), int(50 * s)), int(14 * s), BG, -1, cv2.LINE_AA)


def _blurry(k=4, q=60, f=4):
    """Kucuk boyutta (kenar yumusatmali; kenarlar piksel ortasinda) cizilmis logo: k kat bikubik buyutulmus
    ve JPEG sikistirilmis. Bicimler yarim kucuk piksel kaydirilir."""
    W, H = 190, 100
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = BG
    _shapes(hi, float(f))
    hi = np.roll(hi, (f // 2, f // 2), axis=(0, 1))
    lo = hi.reshape(H, f, W, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)
    big = cv2.resize(lo, (W * k, H * k), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _crisp(k=6, f=8):
    """Ayni bicimler, keskin (kenar yumusatmali) kaynak."""
    W, H = 190 * k, 100 * k
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = BG
    _shapes(hi, k * f)
    return hi.reshape(H, f, W, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def _vec(img, cfg=CFG):
    sep = separate(img, cfg)
    cleanup_artifacts(sep, cfg)
    return sep, vectorize(sep.label, sep.cov, sep.other, cfg, sep.rgb, [c.rgb for c in sep.colors])


def _inner(vec):
    return [c for c in vec.chains if c.left != vec.outside and c.right != vec.outside]


def _chain_at(vec, x, y):
    return min(_inner(vec), key=lambda c: np.min(np.linalg.norm(c.pts - [x, y], axis=1)))


def _is_straight(b):
    d = b[3] - b[0]
    L = np.linalg.norm(d)
    if L < 1e-9:
        return True
    n = np.array([-d[1], d[0]]) / L
    return abs((b[1] - b[0]) @ n) < 1e-6 and abs((b[2] - b[0]) @ n) < 1e-6


def test_blur_measure_separates_sources():
    _, vb = _vec(_blurry())
    _, vc = _vec(_crisp())
    assert vb.source_width >= 3.0
    assert vc.source_width < 2.0
    assert all(c.regular for c in _inner(vb))
    assert not any(c.regular and not c.smoothed for c in _inner(vc))   # keskin kaynak: yalniz merdiven yumusatmasi (Adim 17)


def test_straight_edges_and_sharp_corners():
    k = 4
    _, vb = _vec(_blurry(k))
    cfg_off = copy.deepcopy(CFG)
    cfg_off["vektor"]["kenar_duzeltme"] = "kapali"
    _, vo = _vec(_blurry(k), cfg_off)
    for x, y in [(14 * k, 50 * k), (59 * k, 50 * k)]:          # H ve E
        c = _chain_at(vb, x, y)
        o = _chain_at(vo, x, y)
        assert c.regular
        assert all(_is_straight(b) for b in c.segs), "duz kenarli harf yalniz dogru parcalarindan olusmali"
        assert len(c.segs) == 12                                 # H ve E: 12 kenar
        assert len(c.segs) < len(o.segs)
        # tum kenarlar tam yatay/dikey
        for b in c.segs:
            d = b[3] - b[0]
            assert min(abs(d[0]), abs(d[1])) < 1e-6


def test_narrow_slit_kept_and_shape_faithful():
    k = 4
    sep, vb = _vec(_blurry(k))
    u = _chain_at(vb, 109.5 * k, 50 * k)                       # U'nun yarigi
    P = flatten(u.segs, 0.1)
    # yarigin dibine (y ~ 72k) kadar inen nokta olmali
    inside = P[(P[:, 0] > 108 * k) & (P[:, 0] < 111 * k)]
    assert len(inside) and inside[:, 1].max() > 65 * k
    dev = mean_deviation_px(vb, sep.label)
    assert all(v[0] <= 0.35 * vb.source_width for v in dev.values())


def test_circle_stays_round():
    k = 4
    _, vb = _vec(_blurry(k))
    c = _chain_at(vb, 150 * k, 25 * k)
    P = flatten(c.segs, 0.1)
    r = np.linalg.norm(P - [150.5 * k, 50.5 * k], axis=1)             # bicimler yarim piksel kaydirildi
    assert r.std() < 0.02 * r.mean()


def test_safety_rejects_lost_feature():
    # sac tokasi bicimli girinti; egri girintiyi atlayip duz gecerse reddedilmeli
    down = np.c_[np.full(50, 10.0), np.linspace(0, 49, 50)]
    up = np.c_[np.full(50, 13.0), np.linspace(49, 0, 50)]
    pts = np.vstack([np.c_[np.linspace(0, 9, 10), np.zeros(10)], down, up, np.c_[np.linspace(14, 30, 17), np.zeros(17)]])
    c = Chain(0, 1, 0, 1, pts, width=2.0)
    skip = [np.array([[0, 0], [10, 0], [20, 0], [30, 0]], float)]
    assert not _regular_ok(c, skip)


def test_config_can_disable():
    cfg_off = copy.deepcopy(CFG)
    cfg_off["vektor"]["kenar_duzeltme"] = "kapali"
    _, vo = _vec(_blurry(), cfg_off)
    assert not any(c.regular for c in vo.chains)
