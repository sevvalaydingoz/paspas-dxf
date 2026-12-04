"""Adim 8: DXF yazici - referans dosya yapisi (R33-R39, K5).
AC1018, ANSI_1254, INSUNITS=4, tek katman; her kapali halka = kubik Bezier SPLINE (segment basina 4 kontrol
noktasi, dugum carpikligi 4, 0..1 normalize, flags 11); sinir = kapali LWPOLYLINE. GROUP/BLOCK/IMAGE yok."""
from __future__ import annotations

import ezdxf
import numpy as np

_VERSIONS = {"AC1018": "R2004"}


def spline_data(segs):
    cps = [tuple(map(float, pt)) for b in segs for pt in b]
    knots = np.repeat(np.linspace(0.0, 1.0, len(segs) + 1), 4).tolist()
    return cps, knots


def write_dxf(sheet, path, cfg):
    d = cfg["dxf"]
    doc = ezdxf.new(_VERSIONS[d["surum"]], setup=False)
    # ezdxf kaydederken $DWGCODEPAGE'i doc.encoding'den uretir: ANSI_1254 <-> cp1254
    doc.encoding = "cp" + d["kod_sayfasi"].split("_")[-1]
    doc.header["$DWGCODEPAGE"] = d["kod_sayfasi"]
    doc.header["$INSUNITS"] = 4
    doc.header["$MEASUREMENT"] = 0
    lay = d["katman"]
    doc.layers.add(lay, color=d["katman_rengi"], linetype="Continuous")
    msp = doc.modelspace()
    bw, bh = sheet.border
    for x0, y0, x1, y1 in (getattr(sheet, "borders", None) or [(0, 0, bw, bh)]):   # birlesik sayfada her kopya
        msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], close=True,   # referans: 5 nokta + kapali bayragi
                           dxfattribs=dict(layer=lay, color=256, lineweight=d["cizgi_kalinligi_sinir"]))
    for it in sheet.items:
        cps, knots = spline_data(it.segs)
        lw = -1 if it.role == "etiket" else d["cizgi_kalinligi_geometri"]
        s = msp.add_spline(dxfattribs=dict(layer=lay, color=256, lineweight=lw))
        s.dxf.degree = 3
        s.control_points = cps
        s.knots = knots
        s.dxf.flags = 11            # kapali + periyodik + duzlemsel (referanslarla ayni)
    doc.saveas(path)
    return path
