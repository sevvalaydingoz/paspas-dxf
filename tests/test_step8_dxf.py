"""Adim 8: etiketler, yerlesim, DXF yazici. Cikti yeniden okunur, denetlenir ve referans yapisiyla karsilastirilir."""
import functools

import ezdxf
import numpy as np
import pytest

from conftest import REF_IDS, ROOT, dxf, model_of, nested_groups, pipeline_upto_vector
from paspas_dxf.bezier import straight
from paspas_dxf.dxf_writer import write_dxf
from paspas_dxf.labels import render_text, tr_lower
from paspas_dxf.layout import Item, Sheet, build_sheet, _overlap
from paspas_dxf.refmeasure import measure_reference
from paspas_dxf.settings import load_config

CFG = load_config()
OUT = ROOT / "output"


@functools.lru_cache(maxsize=1)
def sheet_of(n):
    m = model_of(n)
    sh = build_sheet(m, [(g, r) for g, r, _ in nested_groups(n)], CFG)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{n}.dxf"
    write_dxf(sh, str(path), CFG)
    return m, sh, path


def test_spline_roundtrip(tmp_path):
    sq = [straight((0, 0), (10, 0)), straight((10, 0), (10, 10)), straight((10, 10), (0, 10)), straight((0, 10), (0, 0))]
    curve = [np.array([[20, 0], [30, 10], [40, -10], [50, 0]], float), straight((50, 0), (20, 0))]
    sh = Sheet((100, 50), items=[Item("zemin", "z", sq), Item("parca", "g", curve)])
    p = tmp_path / "t.dxf"
    write_dxf(sh, str(p), CFG)
    doc = ezdxf.readfile(str(p))
    aud = doc.audit()
    assert not aud.has_errors
    sp = [e for e in doc.modelspace() if e.dxftype() == "SPLINE"]
    assert len(sp) == 2
    for e, segs in zip(sp, (sq, curve)):
        cps = np.array(e.control_points)
        assert cps.shape == (4 * len(segs), 3) and np.allclose(cps[:, :2], np.vstack(segs))
        kn = np.array(e.knots)
        assert np.allclose(kn, np.repeat(np.linspace(0, 1, len(segs) + 1), 4))
        assert e.dxf.degree == 3 and e.dxf.flags == 11 and e.dxf.lineweight == 9


def test_label_text_turkish():
    assert tr_lower("ZEMİN SİYAH") == "zemin siyah" and tr_lower("KIRMIZI") == "kırmızı"
    loops, bb = render_text("koyu mavi", 170)
    assert len(loops) == 11                               # k o(2) y u m a(2) v i(2) = 11
    for lp in loops:                                      # kapali ve surekli
        assert np.allclose(lp[0][0], lp[-1][3])
        for a, b in zip(lp, lp[1:]):
            assert np.allclose(a[3], b[0])
    with pytest.raises(ValueError):
        render_text("中", 170)


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_dxf_output(n):
    m, sh, path = sheet_of(n)
    cfg, info, sc, *_ = pipeline_upto_vector(n)
    doc = ezdxf.readfile(str(path))
    assert not doc.audit().has_errors
    assert doc.dxfversion == "AC1018"
    meas = measure_reference(str(path))
    ref = measure_reference(str(dxf(n)))
    # dosya yapisi referansla ayni (renk K5 geregi farkli)
    for k in ("version", "insunits", "codepage", "layers_used", "border_lineweight"):
        assert meas[k] == ref[k], (k, meas[k], ref[k])
    assert meas["n_image"] == 0 and meas["n_group"] == 0      # 8 ve 13 referansinda IMAGE var; bizde yasak
    assert set(meas["entity_types"]) <= {"SPLINE", "LWPOLYLINE"} and meas["all_closed"]
    assert len(doc.blocks) == 2                            # yalniz *Model_Space ve *Paper_Space
    assert all(e.dxf.color == 256 for e in doc.modelspace())   # K5: ByLayer (katman rengi 7 = siyah)
    # sinir ve olcek (K1)
    assert abs(meas["border_w"] - sc.border_w) < 1e-6 and abs(meas["border_h"] - sc.border_h) < 1e-6
    # gruplar ve parcalar
    assert len(meas["groups"]) == len(m.groups)
    exp = sorted(len(g.pieces) for g in m.groups)
    assert sorted(g["n_pieces"] for g in meas["groups"]) == exp
    assert meas["zemin_duplicates"] == 0
    assert sum(g["rotated"] for g in meas["groups"]) == 0  # K3
    # yerlesim: zemin solda, alan azalan, aralik >= varsayilan, dikey merkez zemin merkezinde
    assert meas["area_descending"]
    assert min(meas["group_gaps"]) >= CFG["yerlesim"]["grup_araligi_mm"] - 1e-6
    assert max(abs(v) for v in meas["group_vcenter_rel"]) < 1e-3
    # cakisma yok (gruplar, etiketler, sinir)
    boxes = [b for _, b in sh.group_boxes] + [b for _, b in sh.label_boxes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not _overlap(boxes[i], boxes[j]), (i, j)
    # etiketler: grup ustunden mesafe_mm yukarida, ortali
    for (_, gb), (_, lb) in zip(sh.group_boxes, sh.label_boxes):
        assert abs(lb[1] - gb[3] - CFG["etiket"]["mesafe_mm"]) < 1e-6
        assert abs((lb[0] + lb[2]) / 2 - (gb[0] + gb[2]) / 2) < 1e-6
    # kontrol noktalari birebir yazilmis
    sp = [e for e in doc.modelspace() if e.dxftype() == "SPLINE"]
    assert len(sp) == len(sh.items)
    for e, it in zip(sp, sh.items):
        assert np.allclose(np.array(e.control_points)[:, :2], np.vstack(it.segs), atol=1e-9)
    # zemin <-> parca yuva eslesmesi (sifir ofset, oteleme ile korunur)
    assert meas["matched_total"] >= ref["matched_total"] * 0.9 or meas["matched_total"] >= sum(exp) * 0.5
    if n == 10:                                            # K9: DES harfleri uretilmedi (yuvalar referanstaki gibi korunur)
        ids = {it.piece_id for it in sh.items if it.role == "parca"}
        assert len(m.pending_pieces) == 3 and not ids & {p.id for p in m.pending_pieces}
