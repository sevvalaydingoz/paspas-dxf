"""Adim 2: olculendirme testleri (R01-R04, K1)."""
import numpy as np
import pytest
import tifffile

from conftest import REF_IDS, tif
from paspas_dxf.io_scale import InputError, compute_scale, read_tiff
from paspas_dxf.settings import load_config

CFG = load_config()
# Bolum 11 tablosu: olcek ve tasarim kuculmesi
TABLE_S = {4: 0.9286, 5: 0.9444, 6: 0.9500, 7: 0.9091, 8: 0.9167, 10: 0.9500, 11: 0.9667, 12: 0.9375, 13: 0.9500}
MATS = {4: (1400, 700), 5: (3000, 900), 6: (3500, 1000), 7: (800, 550), 8: (900, 600),
        10: (1800, 1000), 11: (1500, 3200), 12: (800, 2400), 13: (1000, 1500)}


def _write(path, w, h, res=(72, 72), unit=2):
    img = np.zeros((h, w, 3), np.uint8)
    kw = {}
    if res is not None:
        kw = dict(resolution=res, resolutionunit=unit)
    tifffile.imwrite(path, img, photometric="rgb", **kw)


def test_dpi_missing(tmp_path):
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, np.zeros((10, 10, 3), np.uint8), photometric="rgb")
    with pytest.raises(InputError):
        read_tiff(p, CFG)


def test_dpi_wrong(tmp_path):
    p = tmp_path / "a.tif"
    _write(p, 300, 300, res=(150, 150))
    with pytest.raises(InputError):
        read_tiff(p, CFG)


def test_dpi_cm_unit(tmp_path):
    p = tmp_path / "a.tif"
    _write(p, 2835, 1417, res=(72 / 2.54, 72 / 2.54), unit=3)   # 1000 x 500 mm
    _, info = read_tiff(p, CFG)
    assert (info.mat_w_mm, info.mat_h_mm) == (1000, 500)


def test_rounding_limit(tmp_path):
    p = tmp_path / "a.tif"
    _write(p, 2836, 1417)          # 1000,48 mm -> tam mm degil: fark 0,48 mm > yarim piksel (0,176)
    with pytest.raises(InputError):
        read_tiff(p, CFG)


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_scale(n):
    arr, info = read_tiff(tif(n), CFG)
    assert (info.mat_w_mm, info.mat_h_mm) == MATS[n]
    sc = compute_scale(info, CFG)
    assert sc.border_w == MATS[n][0] - 50 and sc.border_h == MATS[n][1] - 50       # R02
    assert abs(sc.s - TABLE_S[n]) < 5e-4                                            # Bolum 11
    # olceklenen goruntu sinira sigar, bir eksende tam dolar, ortalidir
    assert sc.img_w_scaled <= sc.border_w + 1e-9 and sc.img_h_scaled <= sc.border_h + 1e-9
    assert min(sc.extra_x, sc.extra_y) < 1e-9
    assert abs(sc.offset_x - sc.extra_x / 2) < 1e-9 and abs(sc.offset_y - sc.extra_y / 2) < 1e-9
    # oranti: piksel -> mm donusumu iki eksende ayni
    p = sc.px_to_mm(np.array([[0, 0], [100, 0], [0, 100]]))
    assert abs(np.linalg.norm(p[1] - p[0]) - np.linalg.norm(p[2] - p[0])) < 1e-9


def test_rounding_max_reference_within_limit():
    # referanslardaki en buyuk fark (4: 3969 px = 1400,175 mm) sinirin icinde kalmali
    _, info = read_tiff(tif(4), CFG)
    assert abs(info.w_mm_exact - info.mat_w_mm) < 0.5 * 25.4 / 72
