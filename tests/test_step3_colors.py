"""Adim 3: renk ayrimi testleri (R08-R12, K6, K11)."""
import cv2
import numpy as np
import pytest

from conftest import REF_IDS, tif
from paspas_dxf.colors import cleanup_artifacts, hex2rgb, match_catalog, rgb2hex, separate
from paspas_dxf.io_scale import read_tiff
from paspas_dxf.settings import catalog_hash, load_catalog, load_config

CFG = load_config()


def _aa(hi, f=8):
    """Yuksek cozunurluklu goruntuyu alan ortalamasi ile kucult (kenar yumusatma)."""
    h, w, _ = hi.shape
    return hi.reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def test_aa_circle_area():
    f, W = 8, 200
    hi = np.zeros((W * f, W * f, 3), np.uint8)
    hi[:] = (0x23, 0x23, 0x23)
    cv2.circle(hi, (W * f // 2, W * f // 2), 60 * f, (255, 255, 255), -1)
    img = _aa(hi, f)
    sep = separate(img, CFG)
    assert len(sep.colors) == 2
    k = [c.index for c in sep.colors if c.rgb == (255, 255, 255)][0]
    area = (sep.label == k).sum()
    assert abs(area - np.pi * 60 ** 2) / (np.pi * 60 ** 2) < 0.01


def test_gray_trap_no_spurious_gray():
    """7'deki tuzak: siyah-beyaz kenar tonlari griye cok yakin; sahte gri olusmamali."""
    f, W, H = 8, 240, 120
    hi = np.zeros((H * f, W * f, 3), np.uint8)
    hi[:] = (0x23, 0x23, 0x23)
    cv2.circle(hi, (60 * f, 60 * f), 40 * f, (255, 255, 255), -1)
    cv2.rectangle(hi, (140 * f, 20 * f), (220 * f, 100 * f), (0x65, 0x65, 0x65), -1)
    img = _aa(hi, f)
    sep = separate(img, CFG)
    cleanup_artifacts(sep, CFG)
    g = [c.index for c in sep.colors if c.rgb == (0x65, 0x65, 0x65)][0]
    gray = sep.label == g
    allowed = np.zeros_like(gray)
    allowed[19:101, 139:221] = True
    assert (gray & ~allowed).sum() == 0
    # en yakin renk yontemi ayni goruntude sahte gri uretirdi (testin anlamli oldugunun kaniti)
    reps = np.array([c.rgb for c in sep.colors], np.float32)
    naive = np.linalg.norm(img[:, :, None, :].astype(np.float32) - reps[None, None], axis=3).argmin(2)
    assert ((naive == g) & ~allowed).sum() > 0


def test_near_tones_merge():
    img = np.zeros((90, 300, 3), np.uint8)
    img[:] = (0x23, 0x23, 0x23)
    img[10:80, 10:90] = (0xDE, 0, 0)
    img[10:80, 110:190] = (0xDD, 0, 0)
    img[10:80, 210:290] = (0xDC, 0, 0)
    sep = separate(img, CFG)
    assert len(sep.colors) == 2


def test_conflation_seam_removed():
    """Kirmizi zemin uzerinde ayri ayri yumusatilip birlestirilmis siyah kutu + beyaz harf:
    aradaki kirmizi hale dikis kusurudur, kirmizi parca olusmamali."""
    f, W = 8, 200
    red = np.array([255, 0, 0], np.float32)
    box = np.zeros((W * f, W * f), np.float32)
    cv2.rectangle(box, (40 * f, 40 * f), (160 * f, 160 * f), 1.0, -1)
    let = np.zeros_like(box)
    cv2.rectangle(let, (70 * f + 3, 70 * f + 3), (130 * f + 3, 130 * f + 3), 1.0, -1)
    def down(m):
        return m.reshape(W, f, W, f).mean(axis=(1, 3))
    a_box, a_let = down(box), down(let)
    img = red[None, None] * (1 - a_box[..., None]) + np.array([0, 0, 0], np.float32) * a_box[..., None]
    img = img * (1 - a_let[..., None]) + np.array([255, 255, 255], np.float32) * a_let[..., None]
    # birlesim kusuru: harf kenarinda kirmizi sizinti (yari saydam kenarlar zemine karisir)
    edge = (a_let > 0) & (a_let < 1)
    img[edge] = 0.5 * img[edge] + 0.5 * red
    img = img.round().astype(np.uint8)
    sep = separate(img, CFG)
    rep = cleanup_artifacts(sep, CFG)
    r = [c.index for c in sep.colors if c.rgb == (255, 0, 0)][0]
    inner = np.zeros(sep.label.shape, bool)
    inner[45:155, 45:155] = True
    assert ((sep.label == r) & inner).sum() == 0


def test_catalog_table_and_lock():
    """Bolum 4'teki 19 rengin tablosu sabit test verisidir."""
    exp = {"#232323": ("siyah", "Kesin"), "#1E1E1E": ("siyah", "Kesin"), "#1D1D1B": ("siyah", "Yüksek"),
           "#222222": ("siyah", "Kesin"), "#000000": ("siyah", "Yüksek"), "#FFFFFF": ("beyaz", "Kesin"),
           "#656565": ("gri", "Kesin"), "#FF0000": ("kırmızı", "Kesin"), "#DE0000": ("kırmızı", "Yüksek"),
           "#F4D501": ("sarı", "Yüksek"), "#D6AC00": ("sarı", "Kesin"), "#FF7500": ("turuncu", "Yüksek"),
           "#FF7200": ("turuncu", "Yüksek"), "#FF7E00": ("turuncu", "Yüksek"), "#F56000": ("turuncu", "Kesin"),
           "#AC805D": ("saman", "Kesin"), "#0058A2": ("koyu mavi", "Kesin"), "#441056": ("mor", "Kesin"),
           "#156EDD": ("orta mavi", "Kesin")}
    h0 = catalog_hash()
    cat = load_catalog()
    for hx, (name, conf) in exp.items():
        m = match_catalog(hex2rgb(hx), cat, CFG)
        assert (m.name, m.confidence) == (name, conf), hx
        assert m.material is None                      # R12: malzeme kodu uretilmez
    cat["renkler"].clear()                             # kopyayi bozmak dosyayi etkilememeli
    assert catalog_hash() == h0


def test_ambiguous_tone_not_named():
    # orta mavi #156EDD ile koyu mavi #0058A2 arasinda bir ton -> Belirsiz, ad yok
    m = match_catalog((0x0B, 0x63, 0xC0), load_catalog(), CFG)
    assert m.confidence == "Belirsiz" and m.name is None


EXPECT = {4: ["siyah", "mor", "beyaz", "sarı"], 5: ["siyah", "sarı", "beyaz"], 6: ["siyah", "beyaz", "kırmızı"],
          7: ["siyah", "turuncu", "koyu mavi", "beyaz", "gri"], 8: ["siyah", "beyaz", "turuncu"],
          10: ["kırmızı", "beyaz", "siyah"], 11: ["siyah", "turuncu", "saman", "beyaz"],
          12: ["siyah", "beyaz", "kırmızı"], 13: ["siyah", "orta mavi", "turuncu", "beyaz"]}


@pytest.mark.parametrize("n", REF_IDS)
def test_reference_groups(n):
    arr, info = read_tiff(tif(n), CFG)
    sep = separate(arr, CFG)
    rep = cleanup_artifacts(sep, CFG)
    cat = load_catalog()
    names = [match_catalog(c.rgb, cat, CFG).name for c in sep.colors]
    assert sorted(names) == sorted(EXPECT[n])
    assert names[sep.background] == EXPECT[n][0]        # zemin rengi
    # sahte renk parcasi 0: her bilesenin tam renkli pikseli var ya da ince cizgi adayi olarak raporlandi
    core = (sep.cov >= 0.999) & (sep.label == sep.other)
    thin = {(t["color"], t["bbox"]) for t in rep.thin_candidates}
    for k in range(len(sep.colors)):
        nl, L, st, _ = cv2.connectedComponentsWithStats((sep.label == k).astype(np.uint8), connectivity=4)
        cc = np.bincount(L[core & (sep.label == k)].ravel(), minlength=nl)
        for i in range(1, nl):
            if cc[i] == 0:
                assert (k, tuple(int(v) for v in st[i, :4])) in thin
