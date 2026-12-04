"""Uctan uca donusum: TIFF -> (dogrulanmis) DXF + rapor."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

from . import __version__
from .colors import cleanup_artifacts, match_catalog, rgb2hex, separate
from .dxf_writer import write_dxf
from .gates import blocking_failures, run_gates
from .io_scale import compute_scale, read_tiff
from .layout import build_sheet
from .nesting import nest_group
from .settings import catalog_hash, load_catalog, load_config, load_pending
from .thin import analyze
from .topology import build_model
from .vectorize import vectorize


def convert(tif, out_dxf, cfg=None, ref_dxf=None, report_html=None, report_json=None, progress=print):
    """Doner: sonuc sozlugu. DXF yalniz engelleyici kapilarin hepsi gecerse out_dxf'e yazilir."""
    t0 = time.time()
    cfg = cfg or load_config()
    catalog = load_catalog()
    res = dict(surum=__version__, giris=str(tif), cikis=str(out_dxf), katalog_sha256=catalog_hash(), durum=None)
    arr, info = read_tiff(tif, cfg)
    sc = compute_scale(info, cfg)
    progress("renk ayristirma...")
    sep = separate(arr, cfg, catalog)
    crep = cleanup_artifacts(sep, cfg, mm_per_px=sc.px_mm * sc.s)
    progress("vektorlestirme...")
    vec = vectorize(sep.label, sep.cov, sep.other, cfg, sep.rgb, [c.rgb for c in sep.colors])
    thin = analyze(sep, vec, crep, sc, cfg)
    model = build_model(vec, sep, sc, info, catalog, cfg, load_pending())
    nested = []
    from .ordered import cross_color_links
    links = cross_color_links(model.groups, cfg) if cfg["nesting"].get("mod", "sirali") == "sirali" else [None] * len(model.groups)
    for g, lk in zip(model.groups, links):
        progress(f"nesting: {g.name or rgb2hex(g.rgb)} ({len(g.pieces)} parca)...")
        tg = time.time()
        r = nest_group(g.pieces, cfg, max_w=sc.border_w, max_h=sc.border_h, links=lk)
        r["sure_sn"] = time.time() - tg
        nested.append((g, r))
    sheet = build_sheet(model, nested, cfg)
    tmpd = tempfile.mkdtemp()
    tmp = os.path.join(tmpd, "cikti.dxf")
    write_dxf(sheet, tmp, cfg)
    gates = run_gates(model, sheet, tmp, sc, info, thin, sep, cfg)
    blk = blocking_failures(gates)
    if blk:
        res["durum"] = "REDDEDILDI"
        if Path(out_dxf).exists():
            Path(out_dxf).unlink()
    else:
        Path(out_dxf).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp, out_dxf)
        res["durum"] = "URETILDI"
    shutil.rmtree(tmpd, ignore_errors=True)
    res.update(dict(info=info, sc=sc, sep=sep, vec=vec, thin=thin, model=model, nested=nested, sheet=sheet,
                    gates=gates, cleanup=crep))
    if ref_dxf:
        from .compare import explain
        from .refmeasure import measure_reference
        cmp, explained, unexplained = explain(model, sc, info, str(ref_dxf), cfg)
        res["referans"] = dict(yol=str(ref_dxf), karsilastirma=cmp, aciklanan=explained, aciklanamayan=unexplained,
                               olcum=measure_reference(str(ref_dxf)))
        # K19: grup yerlesim alani / olcek duzeltilmis referans grup alani
        import numpy as np
        from .compare import ref_groups, ref_scale
        (rbw, rbh), rgs = ref_groups(str(ref_dxf))
        sxr, syr = ref_scale((rbw, rbh), info)
        oran = []
        for (g, r), c in zip(nested, cmp):
            j = c.get("ref_index")
            if j is None:
                oran.append(None)
                continue
            rb = np.array([it["bbox"] for it in rgs[j]])
            ra = (rb[:, 2].max() - rb[:, 0].min()) * (rb[:, 3].max() - rb[:, 1].min()) * sc.s ** 2 / (sxr * syr)
            oran.append(round(r["area"] / ra, 4))
        res["referans"]["alan_oranlari"] = oran
    if res["durum"] == "URETILDI":
        from .refmeasure import measure_reference
        res["olcum"] = measure_reference(str(out_dxf))
    from .fidelity import mean_deviation_px
    res["sapma"] = {k: (v[0] * sc.px_mm * sc.s, v[1]) for k, v in mean_deviation_px(vec, sep.label).items()}
    res["sure_sn"] = time.time() - t0
    if report_json or report_html:
        from .report import write_reports
        write_reports(res, cfg, report_html, report_json)
    return res
