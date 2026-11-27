"""Adim 10: komut satirindan uctan uca regresyon (9 referans) ve hatali girdi davranisi."""
import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from conftest import REF_IDS, ROOT, dxf, tif

OUT = ROOT / "output" / "regresyon"


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "paspas_dxf", *map(str, args)], cwd=ROOT, capture_output=True,
                          text=True, timeout=1800)


@pytest.mark.parametrize("n", REF_IDS)
def test_end_to_end(n):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{n}.dxf"
    r = run_cli(tif(n), out, "--referans", dxf(n), "--sessiz")
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.exists()
    j = json.loads((OUT / f"{n}.rapor.json").read_text(encoding="utf-8"))
    assert j["durum"] == "URETILDI"
    assert not [g for g in j["kapilar"] if g["engelleyici"] and g["durum"] == "KALDI"]
    assert j["referans"]["aciklanamayan_farklar"] == []
    assert all(g["min_bosluk_mm"] is None or g["min_bosluk_mm"] >= 1.0 for g in j["gruplar"])
    assert all(g["kontur_sapmasi_mm"] <= 0.2 for g in j["gruplar"])
    s = j["dosya_yapisi"]
    assert s["version"] == "AC1018" and s["codepage"] == "ANSI_1254" and s["insunits"] == 4
    assert s["layers_used"] == ["Katman 1"] and s["n_image"] == 0 and s["n_group"] == 0 and s["all_closed"]
    assert s["zemin_duplicates"] == 0
    assert min(s["grup_araliklari_mm"]) >= 611 - 0.01


def test_cli_rejects_missing_dpi(tmp_path):
    p = tmp_path / "nodpi.tif"
    tifffile.imwrite(p, np.zeros((50, 50, 3), np.uint8))
    r = run_cli(p, tmp_path / "x.dxf", "--sessiz")
    assert r.returncode == 2 and "HATA" in r.stderr and not (tmp_path / "x.dxf").exists()
