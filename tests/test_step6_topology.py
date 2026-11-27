"""Adim 6: topoloji, zemin (K4) ve gruplar; referansla parca karsilastirmasi."""
import collections

import cv2
import numpy as np
import pytest

from conftest import REF_IDS, dxf, pipeline_upto_vector
from paspas_dxf.colors import cleanup_artifacts, separate
from paspas_dxf.compare import explain
from paspas_dxf.io_scale import ScaleInfo
from paspas_dxf.settings import load_catalog, load_config, load_pending
from paspas_dxf.topology import DesignError, build_model
from paspas_dxf.vectorize import vectorize

CFG = load_config()


class _Info:
    sha256 = "test"


def _model(img):
    sep = separate(img, CFG)
    rep = cleanup_artifacts(sep, CFG)
    vec = vectorize(sep.label, sep.cov, sep.other, CFG, sep.rgb, [c.rgb for c in sep.colors])
    h, w = img.shape[:2]
    sc = ScaleInfo(w * 25.4 / 72, h * 25.4 / 72, 1.0, 25.4 / 72, 0, 0, 0, 0, 0, 0)
    sc.img_h_px = h
    return sep, vec, build_model(vec, sep, sc, _Info(), load_catalog(), CFG)


def _key(segs):
    pts = np.vstack([b for b in segs])
    return frozenset(map(tuple, np.round(pts, 6)))


def _no_duplicates(contours):
    keys = [_key(c) for c in contours]
    assert len(keys) == len(set(keys))


def _aa(draw, W=240, H=200, f=8):
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = (0x23, 0x23, 0x23)
    draw(hi, f)
    return hi.reshape(H, f, W, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def test_three_level_nesting_zemin_minimal():
    def draw(hi, f):
        cv2.circle(hi, (120 * f, 100 * f), 90 * f, (255, 255, 255), -1)      # beyaz halka
        cv2.circle(hi, (120 * f, 100 * f), 70 * f, (0x44, 0x10, 0x56), -1)   # mor disk
        cv2.rectangle(hi, (100 * f, 80 * f), (140 * f, 120 * f), (255, 255, 255), -1)   # beyaz kare (3. seviye)
    sep, vec, m = _model(_aa(draw))
    # zemin yalniz zemine degen konturu icerir (beyaz halkanin dis cemberi); ic ice renkler cift cizilmez
    assert len(m.zemin_contours) == 1
    _no_duplicates(m.zemin_contours)
    counts = {g.name: len(g.pieces) for g in m.groups}
    assert counts == {"beyaz": 2, "mor": 1}


def test_zemin_island_included():
    def draw(hi, f):
        cv2.circle(hi, (120 * f, 100 * f), 60 * f, (255, 255, 255), -1)
        cv2.circle(hi, (120 * f, 100 * f), 30 * f, (0x23, 0x23, 0x23), -1)  # O harfinin ici: zemin adasi
    sep, vec, m = _model(_aa(draw))
    assert len(m.zemin_contours) == 2           # yuva + ada
    _no_duplicates(m.zemin_contours)


def test_frame_touching_design_stops():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (0x23, 0x23, 0x23)
    img[0:40, 30:60] = 255                      # kenara degen parca
    with pytest.raises(DesignError):
        _model(img)


def test_zero_offset_zemin_vs_piece():
    def draw(hi, f):
        cv2.circle(hi, (120 * f, 100 * f), 60 * f, (255, 255, 255), -1)
    sep, vec, m = _model(_aa(draw))
    piece = m.groups[0].pieces[0]
    zk = {_key(c) for c in m.zemin_contours}
    assert _key(piece.outer) in zk              # yuva = parca konturu, ayni kontrol noktalari (ofset 0)


EXPECTED_EXPL = {
    4: {"kucuk leke": 29, "ayni parca; farki yalniz icindeki kucuk leke delikleri": 3, "ince parca": 18},
    5: {"referansta 90 derece dondurulmus": 6},
    6: {}, 7: {}, 10: {}, 12: {}, 13: {},
    8: {"referansta 'beyaz' grubuna konmus; TIFF'te bu parcanin rengi 'turuncu'": 1},
    11: {"ayni parca; farki yalniz icindeki kucuk leke delikleri": 1, "referansta iki parca birlestirilmis": 1},
}


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_topology(n):
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    m = build_model(vec, sep, sc, info, load_catalog(), cfg, load_pending())
    _no_duplicates(m.zemin_contours)                       # R36 / K4
    res, ex, un = explain(m, sc, info, str(dxf(n)), cfg)
    assert un == []                                        # her fark gerekcelendirildi
    got = collections.Counter(e[1].split(" (")[0] for e in ex)
    assert dict(got) == EXPECTED_EXPL[n]
    if n == 10:
        assert len(m.pending_pieces) == 3                  # K9: DES harfleri uretilmez
        assert {g.name: len(g.pieces) for g in m.groups} == {"beyaz": 16, "siyah": 4}
    else:
        assert not m.pending_pieces
