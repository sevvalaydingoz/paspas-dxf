"""Adim 5: ince cizgi ve detay koruma testleri (R37-R39, K2, K10)."""
import cv2
import numpy as np
import pytest

from conftest import REF_IDS, pipeline_upto_vector
from paspas_dxf.colors import cleanup_artifacts, separate
from paspas_dxf.io_scale import ScaleInfo
from paspas_dxf.settings import load_config
from paspas_dxf.thin import analyze
from paspas_dxf.vectorize import vectorize

CFG = load_config()
PX = 25.4 / 72


def _scale1():
    s = ScaleInfo(0, 0, 1.0, PX, 0, 0, 0, 0, 0, 0)
    return s


def _run(img):
    sep = separate(img, CFG)
    rep = cleanup_artifacts(sep, CFG)
    vec = vectorize(sep.label, sep.cov, sep.other, CFG, sep.rgb, [c.rgb for c in sep.colors])
    return sep, rep, vec, analyze(sep, vec, rep, _scale1(), CFG)


def _line_image(width_mm, f=16, W=200, H=120):
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = (0x23, 0x23, 0x23)
    cv2.rectangle(hi, (10 * f, 10 * f), (60 * f, 60 * f), (255, 255, 255), -1)   # beyaz baskin renk olsun
    wpx = width_mm / PX * f
    y0 = int(90 * f)
    cv2.rectangle(hi, (70 * f, y0), (190 * f, y0 + int(round(wpx)) - 1), (255, 255, 255), -1)
    return hi.reshape(H, f, W, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def _items_near(tr, y_px=90):
    return [i for i in tr.items if abs(i.bbox_px[1] - y_px) <= 2 and i.bbox_px[0] >= 65]


def test_subpixel_line_centerline_candidate_blocks():
    sep, rep, vec, tr = _run(_line_image(0.10))
    it = _items_near(tr)
    assert it and it[0].kind == "piksel_alti_cizgi"
    assert abs(it[0].width_mm - 0.10) < 0.03
    assert it[0].status == "orta_cizgi_adayi" and it[0].reliable
    assert tr.needs_approval              # K10: otomatik islem yok


def test_borderline_line_reported_as_loss():
    sep, rep, vec, tr = _run(_line_image(0.16))
    it = _items_near(tr)
    assert it and it[0].status == "belirsiz"
    assert abs(it[0].width_mm - 0.16) < 0.03
    assert tr.detail_loss                  # konturlanamayan belirgin iz -> detay kaybi olarak raporlanir


def test_thin_contour_kept():
    sep, rep, vec, tr = _run(_line_image(0.40))
    it = [i for i in _items_near(tr) if i.kind == "ince_kontur"]
    assert it and it[0].status == "kontur"
    assert abs(it[0].width_mm - 0.40) < 0.06
    assert not tr.needs_approval and not tr.detail_loss
    # beyaz cizgi bir vektor bolgesi olarak var
    assert any(r.label != sep.background and r.bbox[1] in range(88, 93) for r in vec.regions)


def test_small_dots_preserved_and_crumbs_reported():
    img = np.zeros((80, 120, 3), np.uint8)
    img[:] = (0x23, 0x23, 0x23)
    img[5:45, 5:45] = 255
    img[60:63, 60:63] = 255          # 3x3 px nokta (~1 mm): korunmali
    img[70, 100] = 255               # tek piksel: kirinti
    sep, rep, vec, tr = _run(img)
    assert any(r.bbox == (60, 60, 3, 3) for r in vec.regions)
    assert not any(r.bbox[:2] == (100, 70) for r in vec.regions)
    assert tr.removed_crumbs + tr.residual_specks >= 1     # sessizce kaybolmaz, raporlanir


def test_neck_warning():
    img = np.zeros((60, 120, 3), np.uint8)
    img[:] = (0x23, 0x23, 0x23)
    img[10:50, 10:50] = 255
    img[10:50, 51:91] = 255
    img[30, 50] = 255                # 1 px kopru
    sep, rep, vec, tr = _run(img)
    assert tr.necks


@pytest.mark.parametrize("n", REF_IDS)
def test_references_no_loss_no_block(n):
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    tr = analyze(sep, vec, rep, sc, cfg)
    assert not tr.lost_components
    assert not tr.detail_loss
    assert not tr.needs_approval
