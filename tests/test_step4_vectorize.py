"""Adim 4: kontur dogrulugu ve ortak sinir testleri (R05-R07)."""
import cv2
import numpy as np
import pytest

from conftest import REF_IDS, pipeline_upto_vector
from paspas_dxf.bezier import flatten
from paspas_dxf.colors import cleanup_artifacts, separate
from paspas_dxf.fidelity import mean_deviation_px
from paspas_dxf.settings import load_config
from paspas_dxf.vectorize import loop_segments, vectorize

CFG = load_config()


def _aa_img(draw, W=220, H=220, f=8, bg=(0x23, 0x23, 0x23)):
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = bg
    draw(hi, f)
    return hi.reshape(H, f, W, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def _vec(img):
    sep = separate(img, CFG)
    cleanup_artifacts(sep, CFG)
    return sep, vectorize(sep.label, sep.cov, sep.other, CFG, sep.rgb, [c.rgb for c in sep.colors])


def _closed_ok(vec):
    for lp in vec.loops:
        segs = loop_segments(vec, lp)
        if not segs:
            continue
        for a, b in zip(segs, segs[1:] + segs[:1]):
            assert np.allclose(a[3], b[0], atol=1e-9)


def test_circle_accuracy_and_economy():
    cx = cy = 110.0
    R = 70.0
    img = _aa_img(lambda hi, f: cv2.circle(hi, (int(cx * f), int(cy * f)), int(R * f), (255, 255, 255), -1))
    sep, vec = _vec(img)
    _closed_ok(vec)
    reg = [r for r in vec.regions if r.label != sep.background][0]
    outer = [vec.loops[i] for i in reg.loops if vec.loops[i].is_outer][0]
    P = flatten(loop_segments(vec, outer), 0.01)
    r = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    tol = CFG["vektor"]["bezier_hata_px"]
    assert np.abs(r - R).max() <= tol + 0.05     # nokta basina en fazla tolerans (0,6 px ~ 0,2 mm)
    assert np.abs(r - R).mean() < 0.3            # ortalama < 0,3 px (~0,1 mm)
    assert len(loop_segments(vec, outer)) <= 16


def test_square_corners():
    img = _aa_img(lambda hi, f: cv2.rectangle(hi, (50 * f, 60 * f), (170 * f - 1, 160 * f - 1), (255, 255, 255), -1))
    sep, vec = _vec(img)
    reg = [r for r in vec.regions if r.label != sep.background][0]
    outer = [vec.loops[i] for i in reg.loops if vec.loops[i].is_outer][0]
    P = flatten(loop_segments(vec, outer), 0.01)
    for c in [(50, 60), (170, 60), (170, 160), (50, 160)]:
        assert np.min(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])) < 0.45


def test_shared_boundaries_zero_offset():
    def draw(hi, f):
        cv2.circle(hi, (110 * f, 110 * f), 80 * f, (255, 255, 255), -1)
        cv2.circle(hi, (110 * f, 110 * f), 50 * f, (0x44, 0x10, 0x56), -1)
        cv2.rectangle(hi, (90 * f, 90 * f), (130 * f, 130 * f), (0xF4, 0xD5, 0x01), -1)
    sep, vec = _vec(_aa_img(draw))
    _closed_ok(vec)
    # her zincir iki bolgenin donguleri tarafindan, zit yonlerde kullanilir
    use = {}
    for lp in vec.loops:
        for ci, rev in lp.items:
            use.setdefault(ci, set()).add(rev)
    for ci, c in enumerate(vec.chains):
        if vec.outside in (c.left, c.right):
            continue
        assert use.get(ci) == {False, True}


def test_triple_junction():
    def draw(hi, f):
        cv2.rectangle(hi, (40 * f, 40 * f), (110 * f, 180 * f), (255, 255, 255), -1)
        cv2.rectangle(hi, (110 * f, 40 * f), (180 * f, 180 * f), (255, 0, 0), -1)
    sep, vec = _vec(_aa_img(draw))
    _closed_ok(vec)
    for r in vec.regions:
        if r.touches_frame:
            continue
        assert sum(vec.loops[i].is_outer for i in r.loops) == 1


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_fidelity(n):
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    _closed_ok(vec)
    for r in vec.regions:
        if r.touches_frame:
            assert r.label == sep.background
            continue
        assert sum(vec.loops[i].is_outer for i in r.loops) == 1
    dev = mean_deviation_px(vec, sep.label)
    mm = sc.px_mm * sc.s
    tot = sum(d * p for d, p in dev.values()) / sum(p for d, p in dev.values())
    assert tot * mm <= 0.2                        # R06: ortalama sapma <= 0,2 mm
