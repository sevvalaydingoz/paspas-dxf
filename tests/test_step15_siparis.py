"""Adim 19: siparis klasoru -> tek DXF (adet dosya adindan; 04.12.2026 kullanici istegi, insan ornekleri).
Ornek TIFF'ler (sentetik) kullanilir."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import ezdxf
import pytest

from paspas_dxf.batch import BASARILI, HATALI, siniflandir, toplu_donustur
from paspas_dxf.pipeline import convert
from paspas_dxf.siparis import adet_oku, birlesik_donustur, siparis_klasorleri

ORNEK = Path(__file__).resolve().parents[1] / "ornekler" / "tiff"
KOK = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("ad,adet", [
    ("acil_döner_120x250cm_zemin_siyah.tif", 1), ("mark_euro_2adet_160x240cm_zemin_siyah.tif", 2),
    ("zafer_air_3ad_133x200cm_zemin_turkuaz.tif", 3), ("madura_300x150_2ad_zemin_siyah.tif", 2),
    ("logo 2 adet.tif", 2), ("logo_2_adet.tif", 2), ("LOGO_4ADET.TIF", 4), ("2adet_logo.tif", 2),
    ("madura_2adana.tif", 1), ("kebap_ad.tif", 1), ("adet.tif", 1)])
def test_adet_from_name(ad, adet):
    assert adet_oku(ad) == adet


def _siparis(tmp_path, ad, dosyalar):
    d = tmp_path / ad
    d.mkdir(parents=True)
    for kaynak, hedef in dosyalar:
        shutil.copy(ORNEK / kaynak, d / hedef)
    return d


def _lw(dxf):
    return [e for e in ezdxf.readfile(str(dxf)).modelspace() if e.dxftype() == "LWPOLYLINE"]


def test_order_combines_copies(tmp_path):
    d = _siparis(tmp_path, "a", [("ornek_logo.tif", "ornek_logo_2adet.tif"), ("BUYUK_HARF_UZANTI.TIF", "BUYUK_HARF_UZANTI.TIF")])
    tek = {Path(t).stem: convert(ORNEK / t, tmp_path / "tek" / (Path(t).stem + ".dxf"), progress=lambda *_: None)
           for t in ("ornek_logo.tif", "BUYUK_HARF_UZANTI.TIF")}
    rap = birlesik_donustur(d, tmp_path / "c" / "a.dxf", progress=lambda *_: None)
    assert rap["durum"] == "URETILDI" and siniflandir(rap)[0] == BASARILI
    assert all(g["durum"] == "GECTI" for g in rap["kapilar"] if g["engelleyici"])
    assert rap["sinir_sayisi"] == 3 and len(_lw(tmp_path / "c" / "a.dxf")) == 3
    beklenen = {}
    for stem, adet in (("ornek_logo", 2), ("BUYUK_HARF_UZANTI", 1)):
        for g, _ in tek[stem]["nested"]:
            beklenen[g.name] = beklenen.get(g.name, 0) + adet * len(g.pieces)
    assert {g["ad"]: g["parca"] for g in rap["gruplar"]} == beklenen          # ayni renk tek grup, parca x adet
    bh = tek["ornek_logo"]["model"].border_h
    kutu = [(min(x for x, _ in e.get_points("xy")), min(y for _, y in e.get_points("xy"))) for e in _lw(tmp_path / "c" / "a.dxf")]
    sutun = {}
    for x0, y0 in kutu:
        sutun.setdefault(round(x0, 6), []).append(y0)
    iki = [sorted(v) for v in sutun.values() if len(v) == 2]
    assert len(iki) == 1 and abs(iki[0][1] - iki[0][0] - bh) < 1e-6           # 2 kopya alt alta, ortak kenarla bitisik


def test_order_fails_if_one_design_fails(tmp_path):
    d = _siparis(tmp_path, "h", [("ornek_logo.tif", "ornek_logo.tif"), ("dpi_yok.tif", "dpi_yok.tif")])
    rap = birlesik_donustur(d, tmp_path / "c" / "h.dxf", progress=lambda *_: None)
    assert rap["durum"] == "HATA" and "dpi_yok.tif" in rap["hata"] and siniflandir(rap)[0] == HATALI
    assert not (tmp_path / "c" / "h.dxf").exists()
    assert (tmp_path / "c" / "h" / "dpi_yok.rapor.html").exists()


def test_order_with_uncatalogued_color(tmp_path):
    d = _siparis(tmp_path, "r", [("ornek_onay_gerekli.tif", "ornek_onay_gerekli_2ad.tif")])
    rap = birlesik_donustur(d, tmp_path / "c" / "r.dxf", progress=lambda *_: None)
    assert rap["durum"] == "URETILDI" and rap["sinir_sayisi"] == 2
    assert any(g["ad"] == "Renk adi" and g["durum"] == "UYARI" for g in rap["kapilar"])
    assert any(g["ad"].startswith("#") for g in rap["gruplar"])


def test_order_folders_found(tmp_path):
    _siparis(tmp_path, "kok/a", [("ornek_logo.tif", "x.tif")])
    _siparis(tmp_path, "kok/b/c", [("ornek_logo.tif", "y.tif")])
    _siparis(tmp_path, "kok/DXF_cikti", [("ornek_logo.tif", "z.tif")])
    k = tmp_path / "kok"
    assert [p.relative_to(k).as_posix() for p in siparis_klasorleri(k, k / "DXF_cikti")] == ["a", "b/c"]


def test_batch_combine_cli(tmp_path):
    _siparis(tmp_path, "kok/a", [("ornek_logo.tif", "ornek_logo_3adet.tif")])
    _siparis(tmp_path, "kok/b", [("ornek_logo.tif", "ornek_logo.tif"), ("bozuk.tif", "bozuk.tif")])
    r = subprocess.run([sys.executable, "-m", "paspas_dxf", "--klasor", str(tmp_path / "kok"), "--cikis", str(tmp_path / "o"),
                        "--birlestir"], capture_output=True, text=True, encoding="utf-8", cwd=KOK)
    assert r.returncode == 5, r.stderr
    oz = json.loads((tmp_path / "o" / "toplu_rapor.json").read_text(encoding="utf-8"))
    assert (oz["toplam"], oz["basarili"], oz["hatali"]) == (2, 1, 1)
    assert len(_lw(tmp_path / "o" / "a.dxf")) == 3 and not (tmp_path / "o" / "b.dxf").exists()
    assert (tmp_path / "o" / "raporlar" / "a.rapor.html").exists()


def test_single_folder_order_matches_single(tmp_path):
    d = _siparis(tmp_path, "s", [("ornek_logo.tif", "ornek_logo.tif")])
    rap = birlesik_donustur(d, tmp_path / "c" / "s.dxf", progress=lambda *_: None)
    tek = convert(ORNEK / "ornek_logo.tif", tmp_path / "t.dxf", progress=lambda *_: None)
    n = lambda p: sum(1 for e in ezdxf.readfile(str(p)).modelspace() if e.dxftype() == "SPLINE")
    assert rap["durum"] == "URETILDI" and n(tmp_path / "c" / "s.dxf") == n(tmp_path / "t.dxf")
    assert rap["sinir_sayisi"] == 1 and tek["durum"] == "URETILDI"
