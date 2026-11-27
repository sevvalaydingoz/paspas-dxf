import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = ROOT / "refdata"
REF_IDS = [4, 5, 6, 7, 8, 10, 11, 12, 13]   # K12: dogrulama kapsami 9 referans


def tif(n):
    return REF / f"{n}.tif"


def dxf(n):
    return REF / f"{n}.dxf"


@pytest.fixture(scope="session")
def ref_ids():
    return REF_IDS


import functools


@functools.lru_cache(maxsize=2)          # buyuk diziler: bellek (11 numara ~4300x9100 px)
def pipeline_upto_vector(n):
    """Testlerde tekrar hesaplamayi onlemek icin: okuma -> olcek -> renk -> vektor."""
    from paspas_dxf.colors import cleanup_artifacts, separate
    from paspas_dxf.io_scale import compute_scale, read_tiff
    from paspas_dxf.settings import load_config
    from paspas_dxf.vectorize import vectorize
    cfg = load_config()
    arr, info = read_tiff(tif(n), cfg)
    sc = compute_scale(info, cfg)
    sep = separate(arr, cfg)
    rep = cleanup_artifacts(sep, cfg)
    vec = vectorize(sep.label, sep.cov, sep.other, cfg, sep.rgb, [c.rgb for c in sep.colors])
    return cfg, info, sc, sep, rep, vec


@functools.lru_cache(maxsize=None)
def model_of(n):
    from paspas_dxf.settings import load_catalog, load_pending
    from paspas_dxf.topology import build_model
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    return build_model(vec, sep, sc, info, load_catalog(), cfg, load_pending())


@functools.lru_cache(maxsize=None)
def nested_groups(n):
    """Her renk grubu icin nest_group sonucu ve suresi (Adim 7+ testleri paylasir)."""
    import time
    from paspas_dxf.nesting import nest_group
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    m = model_of(n)
    out = []
    for g in m.groups:
        t = time.time()
        r = nest_group(g.pieces, cfg, max_w=sc.border_w, max_h=sc.border_h)
        out.append((g, r, time.time() - t))
    return out
