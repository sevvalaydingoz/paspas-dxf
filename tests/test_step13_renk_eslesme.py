"""Adim 13: CIE Lab / CIEDE2000 renk eslesmesi (27.11.2026).

- Baskin renkler tam RGB sayimi yerine Lab yogunlugundan bulunur (gurultulu kaynakta renk kaybolmaz).
- Ayni katalog rengine giren tonlar tek renk grubu olur; farkli katalog renkleri asla birlesmez.
- Iki katalog rengi arasinda kararsiz ton zorla atanmaz (adsiz grup, gerekcesiyle uyari; etikette renk kodu).
- Renk basina tolerans katalogdaki 'eslesme_toleransi' blogundan (yoksa otomatik); katalog dosyasi degismez.
"""
import copy

import cv2
import numpy as np
import pytest

from paspas_dxf.colors import CatalogIndex, _de, cleanup_artifacts, hex2rgb, match_catalog, separate
from paspas_dxf.settings import catalog_hash, load_catalog, load_config

CFG = load_config()
CAT = load_catalog()
BG = hex2rgb("#232323")


def _aa(hi, f):
    h, w, _ = hi.shape
    return hi.reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def _canvas(W, H, f=4):
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = BG
    return hi


def _names(sep):
    return [c.match.name for c in sep.colors]


def test_noise_keeps_palette():
    """Tam RGB sayimi gurultude rengi kaybediyordu (sigma 3 ile tum tasarim beyaz kaliyordu)."""
    f, W, H = 4, 300, 200
    hi = _canvas(W, H, f)
    cv2.circle(hi, (70 * f, 100 * f), 50 * f, (255, 255, 255), -1)
    cv2.rectangle(hi, (140 * f, 40 * f), (200 * f, 160 * f), hex2rgb("#FF0000"), -1)
    cv2.rectangle(hi, (220 * f, 40 * f), (280 * f, 160 * f), hex2rgb("#0058A2"), -1)
    img = _aa(hi, f).astype(float)
    rng = np.random.default_rng(3)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    sep = separate(img, CFG, CAT)
    assert sorted(_names(sep)) == sorted(["siyah", "beyaz", "kırmızı", "koyu mavi"])
    lab = {c.match.name: c.index for c in sep.colors}
    assert (sep.label[60:140, 150:190] == lab["kırmızı"]).mean() > 0.99
    assert (sep.label[60:140, 230:270] == lab["koyu mavi"]).mean() > 0.99
    assert (sep.label[90:110, 60:80] == lab["beyaz"]).mean() > 0.99


def test_same_catalog_color_tones_one_group():
    """#FF0000 ve #DE0000 ikisi de kirmizi: tek grup (eski sistem iki ayri 'kirmizi' grubu uretirdi)."""
    img = np.zeros((100, 300, 3), np.uint8)
    img[:] = BG
    img[10:90, 10:140] = hex2rgb("#FF0000")
    img[10:90, 160:290] = hex2rgb("#DE0000")
    sep = separate(img, CFG, CAT)
    assert _names(sep).count("kırmızı") == 1 and len(sep.colors) == 2
    k = _names(sep).index("kırmızı")
    assert set(sep.colors[k].members) == {"#FF0000", "#DE0000"}
    assert any(n["tur"] == "birlesen_ton" for n in sep.notes)
    assert len(separate(img, CFG).colors) == 3          # katalogsuz: iki ayri ton (testin anlamli oldugunun kaniti)


@pytest.mark.parametrize("a,b,na,nb", [("#3C5FF9", "#0058A2", "orta mavi", "koyu mavi"),
                                       ("#FF0000", "#F56000", "kırmızı", "turuncu"),
                                       ("#00013F", "#441056", "lacivert", "mor"),
                                       ("#FFEE00", "#FF9000", "sarı", "turuncu"),
                                       ("#680000", "#361900", "bordo", "koyu kahverengi")])
def test_close_catalog_colors_stay_apart(a, b, na, nb):
    """Birbirine degen yakin katalog renkleri ayri kalir, kenar tonlari yeni grup olusturmaz."""
    f, W, H = 4, 240, 140
    hi = _canvas(W, H, f)
    cv2.rectangle(hi, (20 * f, 20 * f), (120 * f, 120 * f), hex2rgb(a), -1)
    cv2.rectangle(hi, (120 * f, 20 * f), (220 * f, 120 * f), hex2rgb(b), -1)
    sep = separate(_aa(hi, f), CFG, CAT)
    cleanup_artifacts(sep, CFG)
    assert sorted(_names(sep)) == sorted(["siyah", na, nb])
    ia, ib = _names(sep).index(na), _names(sep).index(nb)
    assert (sep.label[25:115, 25:115] == ia).all() and (sep.label[25:115, 125:215] == ib).all()


def test_ambiguous_tone_not_forced():
    """Orta mavi ile koyu mavi arasindaki ton komsu renge katilmaz (eski sistem koyu maviye katardi)."""
    ix = CatalogIndex(CAT, CFG)
    mid = (ix.tone_lab[ix.tone_hex.index("#156EDD")] + ix.tone_lab[ix.tone_hex.index("#0058A2")]) / 2
    from skimage.color import lab2rgb
    mrgb = tuple(int(round(v)) for v in np.clip(lab2rgb(mid[None, None])[0, 0] * 255, 0, 255))
    img = np.zeros((100, 330, 3), np.uint8)
    img[:] = BG
    img[10:90, 10:100] = hex2rgb("#156EDD")
    img[10:90, 120:210] = mrgb
    img[10:90, 230:320] = hex2rgb("#0058A2")
    sep = separate(img, CFG, CAT)
    assert len(sep.colors) == 4
    k = int(sep.label[50, 165])
    m = sep.colors[k].match
    assert m.name is None and m.confidence == "Belirsiz"
    assert "orta mavi" in m.reason and "koyu mavi" in m.reason
    assert _names(sep).count("orta mavi") == 1 and _names(sep).count("koyu mavi") == 1
    old = separate(img, CFG)                             # eski davranis: ara ton komsuya katiliyordu
    assert len(old.colors) == 3


def test_aa_does_not_create_groups():
    """Siyah zemin uzerindeki beyaz ince seritler (gri ara tonlar) ve sari ustundeki kirmizi daire
    (turuncu ara tonlar) yeni grup olusturmaz."""
    f, W, H = 4, 300, 160
    hi = _canvas(W, H, f)
    for k in range(6):
        cv2.rectangle(hi, ((20 + 22 * k) * f, 20 * f), ((27 + 22 * k) * f, 140 * f), (255, 255, 255), -1)
    cv2.rectangle(hi, (160 * f, 20 * f), (290 * f, 140 * f), hex2rgb("#FFEE00"), -1)
    cv2.circle(hi, (225 * f, 80 * f), 40 * f, hex2rgb("#FF0000"), -1)
    sep = separate(_aa(hi, f), CFG, CAT)
    assert sorted(_names(sep)) == sorted(["siyah", "beyaz", "sarı", "kırmızı"])


def test_small_offpalette_region_reported():
    """Payi baskin esigin altinda kalan dolu kucuk saman kare palete girmez; komsu renge katilir ama raporlanir."""
    img = np.zeros((300, 400, 3), np.uint8)
    img[:] = BG
    img[50:250, 50:200] = (255, 255, 255)
    img[100:112, 300:312] = hex2rgb("#AC805D")
    sep = separate(img, CFG, CAT)
    assert "saman" not in _names(sep)
    u = [r for r in sep.uncertain_regions if r.get("katalog") == "saman"]
    assert len(u) == 1 and u[0]["atanan"] != "saman"


def test_dead_zone_between_close_pairs():
    """Iki yakin katalog rengini birlestiren dogru uzerindeki hicbir ton ucuncu bir renge gitmez; ortadaki tonlar
    kararsizdir; komsu yonundeki kabul siniri renk ciftine gore olceklenir."""
    ix = CatalogIndex(CAT, CFG)
    for a, b in [("#156EDD", "#0058A2"), ("#F56000", "#FF0000"), ("#00013F", "#441056"), ("#D6AC00", "#FF9000")]:
        A, B = ix.tone_lab[ix.tone_hex.index(a)], ix.tone_lab[ix.tone_hex.index(b)]
        t = np.linspace(0, 1, 201)
        cl = ix.classify_lab(A + t[:, None] * (B - A))
        ca, cb = ix.tone_color[ix.tone_hex.index(a)], ix.tone_color[ix.tone_hex.index(b)]
        ok = cl["status"] <= 1
        assert set(cl["c1"][ok]) <= {ca, cb}
        assert cl["status"][100] >= 2                      # tam orta: kararsiz
        assert ok[0] and ok[-1] and cl["c1"][0] == ca and cl["c1"][-1] == cb
        acc = _de((A + t[:, None] * (B - A))[ok & (cl["c1"] == ca)], A).max()
        assert acc <= ix.toward(ca, cb) + 0.3


def test_catalog_tolerance_block_and_lock(tmp_path):
    """Katalogdaki 'eslesme_toleransi' renk basina tolerans verir; bilinmeyen ad hata verir; dosya degismez."""
    h0 = catalog_hash()
    cat = copy.deepcopy(CAT)
    cat.pop("eslesme_toleransi", None)                  # kullanici blogu yapistirmis olabilir
    ix0 = CatalogIndex(cat, CFG)
    assert ix0.tol_source[ix0.names.index("kırmızı")] == "otomatik"
    cat["eslesme_toleransi"] = {"kırmızı": 6.0}
    ix = CatalogIndex(cat, CFG)
    k = ix.names.index("kırmızı")
    assert ix.tol[k] == 6.0 and ix.tol_source[k] == "katalog"
    m = ix.match(hex2rgb("#DE0000"))                     # kirmiziya dE 7,1 > 6 -> katalogda karsiligi yok
    assert m.name is None and "katalogda karsiligi yok" in m.reason
    assert match_catalog(hex2rgb("#DE0000"), CAT, CFG).name == "kırmızı"             # dosyadaki (varsayilan) tolerans
    cat["eslesme_toleransi"] = {"pembe": 8.0}
    with pytest.raises(ValueError):
        CatalogIndex(cat, CFG)
    assert catalog_hash() == h0


def test_rgb_names_sources_unchanged():
    """Katalog kilitli: tonlar, adlar, kaynaklar, malzeme bilgisi bu adimda degismedi."""
    exp = {"siyah": ["#232323"], "beyaz": ["#FFFFFF"], "gri": ["#656565"], "sarı": ["#FFEE00", "#D6AC00"],
           "kırmızı": ["#FF0000"], "bordo": ["#680000"], "lacivert": ["#00013F"], "orta mavi": ["#3C5FF9", "#156EDD"],
           "koyu mavi": ["#0C07D9", "#0058A2"], "turuncu": ["#FF9000", "#F56000"], "koyu yeşil": ["#103A00"],
           "açık yeşil": ["#2D9A02"], "koyu kahverengi": ["#361900"], "saman": ["#AC805D"], "mor": ["#441056"]}
    got = {e["ad"]: [t["rgb"] for t in e["tonlar"]] for e in CAT["renkler"]}
    for ad, tonlar in exp.items():
        assert got[ad][:len(tonlar)] == tonlar
    assert all(e.get("malzeme") is None for e in CAT["renkler"])
