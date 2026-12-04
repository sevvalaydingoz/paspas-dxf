"""Adim 11: toplu donusturme (klasor), tekli donusturmenin korunmasi, hata yalitimi, raporlar, siniflar."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT, dxf, tif
from paspas_dxf.batch import BASARILI, HATALI, ONAY, tiff_bul, toplu_donustur

sys.path.insert(0, str(ROOT / "ornekler"))
from olustur import olustur  # noqa: E402


@pytest.fixture(scope="module")
def klasor(tmp_path_factory):
    k = olustur(tmp_path_factory.mktemp("giris"))
    shutil.copy(tif(7), k / "7.tif")          # gercek referans: basarili
    shutil.copy(tif(10), k / "10.tif")        # gercek referans: DES bekliyor (K9) -> onay bekliyor
    (k / "alt").mkdir()
    shutil.copy(k / "ornek_logo.tif", k / "alt" / "alt_logo.tif")
    return k


@pytest.fixture(scope="module")
def ozet(klasor, tmp_path_factory):
    out = tmp_path_factory.mktemp("cikis")
    olaylar = []
    oz = toplu_donustur(klasor, out, ilerleme=lambda *a: olaylar.append(a[:3]))
    oz["_olaylar"] = olaylar
    return oz


def test_tiff_discovery(klasor):
    names = [p.name for p in tiff_bul(klasor)]
    assert names == ["10.tif", "7.tif", "bozuk.tif", "BUYUK_HARF_UZANTI.TIF", "dpi_yok.tif",
                     "ornek_logo.tif", "ornek_onay_gerekli.tif"]          # .png ve alt klasor yok
    assert "alt_logo.tif" in [p.name for p in tiff_bul(klasor, alt_klasorler=True)]


def test_batch_counts_and_isolation(ozet):
    assert ozet["toplam"] == 7 and ozet["islenen"] == 7 and not ozet["durduruldu"]
    d = {Path(s["dosya"]).name: s["durum"] for s in ozet["dosyalar"]}
    assert d == {"10.tif": ONAY, "7.tif": BASARILI, "bozuk.tif": HATALI, "BUYUK_HARF_UZANTI.TIF": BASARILI,
                 "dpi_yok.tif": HATALI, "ornek_logo.tif": BASARILI, "ornek_onay_gerekli.tif": BASARILI}
    assert (ozet["basarili"], ozet["hatali"], ozet["onay_bekliyor"]) == (4, 2, 1)   # katalog disi renkte DXF (04.12.2026)
    # dosya bazinda ilerleme: her dosya icin basla + bitti, sirayla
    assert [o[0] for o in ozet["_olaylar"]] == ["basla", "bitti"] * 7
    assert [o[1] for o in ozet["_olaylar"]] == [i for i in range(7) for _ in (0, 1)]


def test_outputs_names_and_reports(ozet):
    out = Path(ozet["cikis_klasoru"])
    for s in ozet["dosyalar"]:
        stem = Path(s["dosya"]).stem
        assert Path(s["rapor_json"]) == out / "raporlar" / f"{stem}.rapor.json" and Path(s["rapor_json"]).exists()
        assert s["rapor_html"] and Path(s["rapor_html"]).exists()                  # her dosyaya kalite raporu
        if s["durum"] == BASARILI or Path(s["dosya"]).name == "10.tif":
            assert s["dxf"] == str(out / f"{stem}.dxf") and Path(s["dxf"]).exists()  # orijinal ad korunur
        else:
            assert s["dxf"] is None and not (out / f"{stem}.dxf").exists()
    assert (out / "toplu_rapor.html").exists() and (out / "toplu_rapor.json").exists()
    j = json.loads((out / "toplu_rapor.json").read_text(encoding="utf-8"))
    assert j["toplam"] == 7 and j["basarili"] == 4
    hata = json.loads((out / "raporlar" / "dpi_yok.rapor.json").read_text(encoding="utf-8"))
    assert hata["durum"] == "HATA" and "DPI" in hata["hata"]
    ack = {Path(s["dosya"]).name: s["aciklama"] for s in ozet["dosyalar"]}
    assert "Renk adi" in ack["ornek_onay_gerekli.tif"] and "renk kodu" in ack["ornek_onay_gerekli.tif"]
    assert "K9" in ack["10.tif"]


def test_subfolders_mirrored(klasor, tmp_path):
    oz = toplu_donustur(klasor / "alt", tmp_path / "o")
    assert oz["basarili"] == 1 and (tmp_path / "o" / "alt_logo.dxf").exists()


def run(*a):
    return subprocess.run([sys.executable, "-m", "paspas_dxf", *map(str, a)], cwd=ROOT, capture_output=True,
                          text=True, timeout=1800)


def test_single_cli_kept_and_exit_codes(klasor, tmp_path):
    assert run(klasor / "ornek_logo.tif", tmp_path / "a.dxf", "--sessiz").returncode == 0
    assert (tmp_path / "a.dxf").exists() and (tmp_path / "a.rapor.html").exists()
    assert run(klasor / "ornek_onay_gerekli.tif", tmp_path / "b.dxf", "--sessiz").returncode == 0   # katalog disi renk: DXF
    assert (tmp_path / "b.dxf").exists() and (tmp_path / "b.rapor.json").exists()
    ayar = tmp_path / "eski.yaml"                                 # eski davranis: onay, DXF yok
    ayar.write_text("katalog_eslesme: {belirsiz_renkte_uret: false}\n", encoding="utf-8")
    assert run(klasor / "ornek_onay_gerekli.tif", tmp_path / "e.dxf", "--sessiz", "--ayar", ayar).returncode == 3
    assert not (tmp_path / "e.dxf").exists() and (tmp_path / "e.rapor.json").exists()
    assert run(klasor / "dpi_yok.tif", tmp_path / "c.dxf", "--sessiz").returncode == 2
    r = run(klasor / "bozuk.tif", tmp_path / "d.dxf", "--sessiz")
    j = json.loads((tmp_path / "d.rapor.json").read_text(encoding="utf-8"))
    assert r.returncode == 2 and j["durum"] == "HATA" and "okunamadi" in j["hata"]


def test_batch_cli(klasor, tmp_path):
    r = run("--klasor", klasor, "--cikis", tmp_path / "o")
    assert r.returncode == 5                                    # hatali/onay bekleyen var
    assert "Toplam: 7  Başarılı: 4  Hatalı: 2  Onay bekleyen: 1" in r.stdout
    assert run("--klasor", tmp_path / "yok").returncode == 2
