"""Adim 1: referans olcum araci rapordaki sayilari yeniden uretmeli."""
import json

import numpy as np
import pytest

from conftest import REF_IDS, dxf, ROOT
from paspas_dxf.refmeasure import measure_reference, original_extent

BORDERS = {4: (1350, 650), 5: (2950, 850), 6: (3450, 950), 7: (750, 500), 8: (850, 550),
           10: (1750, 950), 11: (1450, 3150), 12: (750, 2350), 13: (950, 1450)}
PIECES = {4: [19, 47, 7], 5: [24, 32], 6: [31, 1], 7: [21, 4, 1, 21], 8: [15, 10],
          10: [16, 4], 11: [19, 28, 54], 12: [59, 14], 13: [14, 38, 8]}


@pytest.fixture(scope="module")
def meas():
    m = {n: measure_reference(str(dxf(n))) for n in REF_IDS}
    out = ROOT / "tests" / "fixtures"
    out.mkdir(exist_ok=True)
    (out / "reference_measurements.json").write_text(json.dumps(m, default=float, indent=1), encoding="utf-8")
    return m


def test_structure(meas):
    for n, m in meas.items():
        assert m["version"] == "AC1018"
        assert m["insunits"] == 4
        assert m["codepage"] == "ANSI_1254"
        assert m["layers_used"] == ["Katman 1"]
        assert m["n_group"] == 0
        assert m["all_closed"]
    assert {n for n, m in meas.items() if m["n_image"]} == {8, 13}


def test_borders(meas):
    for n, (w, h) in BORDERS.items():
        assert abs(meas[n]["border_w"] - w) < 1e-3 and abs(meas[n]["border_h"] - h) < 1e-3
        assert meas[n]["border_lineweight"] == 20


def test_groups_and_pieces(meas):
    for n, exp in PIECES.items():
        assert [g["n_pieces"] for g in meas[n]["groups"]] == exp, n


def test_zero_offset_477(meas):
    assert sum(m["matched_total"] for m in meas.values()) == 477
    assert sum(m["zero_offset_total"] for m in meas.values()) == 477


def test_duplicates_and_rotation(meas):
    assert {n: m["zemin_duplicates"] for n, m in meas.items() if m["zemin_duplicates"]} == {13: 54}
    assert sum(g["rotated"] for g in meas[5]["groups"]) == 8
    assert sum(g["rotated"] for n, m in meas.items() if n != 5 for g in m["groups"]) == 0


def test_layout_statistics(meas):
    gaps = [g for m in meas.values() for g in m["group_gaps"]]
    assert len(gaps) == 23 and round(np.median(gaps)) == 611
    desc = sorted(n for n, m in meas.items() if m["area_descending"])
    assert desc == [4, 5, 6, 7, 8, 10, 12]


def test_section5_gaps(meas):
    g = {(n, i): grp for n, m in meas.items() for i, grp in enumerate(m["groups"])}
    assert abs(g[(7, 3)]["gap_min"] - 0.99) < 0.01
    assert abs(g[(8, 0)]["gap_min"] - 0.90) < 0.01
    assert abs(g[(8, 1)]["gap_median"] - 1.46) < 0.01


def test_original_extent_section5():
    # 7 gri grup: 471 x 34 -> 100 x 175
    b = original_extent(str(dxf(7)), 3)
    assert abs((b[2] - b[0]) - 471) < 1 and abs((b[3] - b[1]) - 34) < 1
