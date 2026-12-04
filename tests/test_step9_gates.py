"""Adim 9: dogrulama kapilari (her kapi icin hatali girdi testi) + referanslarda kapilar ve rapor."""
import copy
import functools
import json
from types import SimpleNamespace

import ezdxf
import numpy as np
import pytest

from conftest import REF_IDS, ROOT, dxf, model_of, nested_groups, pipeline_upto_vector
from paspas_dxf import gates as G
from paspas_dxf.bezier import straight
from paspas_dxf.dxf_writer import write_dxf
from paspas_dxf.layout import Item, Sheet, build_sheet
from paspas_dxf.settings import catalog_hash, load_config
from paspas_dxf.thin import analyze

CFG = load_config()
OUT = ROOT / "output"


@functools.lru_cache(maxsize=1)
def ctx(n):
    cfg, info, sc, sep, rep, vec = pipeline_upto_vector(n)
    m = model_of(n)
    nested = [(g, r) for g, r, _ in nested_groups(n)]
    sh = build_sheet(m, nested, CFG)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{n}.dxf"
    write_dxf(sh, str(path), CFG)
    thin = analyze(sep, vec, rep, sc, cfg)
    return dict(info=info, sc=sc, sep=sep, vec=vec, model=m, nested=nested, sheet=sh, path=path, thin=thin, cleanup=rep)


def sq(x, y, s=10):
    return [straight((x, y), (x + s, y)), straight((x + s, y), (x + s, y + s)),
            straight((x + s, y + s), (x, y + s)), straight((x, y + s), (x, y))]


def mini_sheet(d):
    """Iki kare parca, aralarinda d mm (d<0: cakisma)."""
    return Sheet((100, 100), items=[Item("parca", "g", sq(200, 0), 0), Item("parca", "g", sq(210 + d, 0), 1)],
                 group_boxes=[("zemin", (0, 0, 100, 100)), ("g", (200, 0, 220 + d, 10))],
                 label_boxes=[("zemin x", (0, 300, 100, 400)), ("g", (200, 300, 220, 400))])


# --- hatali girdi testleri (her kapi KALDI/UYARI vermeli) ---
def test_gate_border_faulty():
    c = ctx(7)
    sh = copy.copy(c["sheet"])
    sh.border = (sh.border[0] + 1, sh.border[1])
    assert G.gate_border(c["sheet"], c["sc"]).durum == G.GECTI
    assert G.gate_border(sh, c["sc"]).durum == G.KALDI


def test_gate_proportion_faulty():
    c = ctx(7)
    sc = copy.copy(c["sc"])
    sc.offset_x += 1.0                     # ortali degil
    assert G.gate_proportion(c["sc"], c["info"]).durum == G.GECTI
    assert G.gate_proportion(sc, c["info"]).durum == G.KALDI
    sc2 = copy.copy(c["sc"])
    sc2.img_h_scaled *= 1.01               # eksenlerde farkli olcek
    assert G.gate_proportion(sc2, c["info"]).durum == G.KALDI


def test_gate_transform_faulty():
    c = ctx(7)
    sh = copy.copy(c["sheet"])
    sh.items = list(sh.items)
    k = next(i for i, it in enumerate(sh.items) if it.role == "parca")
    it = sh.items[k]
    p0 = it.segs[0][0]
    rot = [np.column_stack([-(b[:, 1] - p0[1]), b[:, 0] - p0[0]]) + p0 for b in it.segs]   # 90 derece
    sh.items[k] = Item(it.role, it.group, rot, it.piece_id)
    assert G.gate_transform(c["model"], c["sheet"]).durum == G.GECTI
    assert G.gate_transform(c["model"], sh).durum == G.KALDI


def test_gate_gap_and_overlap_faulty():
    assert G.gate_gap(mini_sheet(1.2), CFG).durum == G.GECTI
    assert G.gate_gap(mini_sheet(0.5), CFG).durum == G.KALDI
    assert G.gate_overlap(mini_sheet(1.2)).durum == G.GECTI
    assert G.gate_overlap(mini_sheet(-2)).durum == G.KALDI
    sh = mini_sheet(1.2)
    sh.label_boxes[1] = ("g", (50, 350, 220, 420))          # etiketler cakisiyor
    assert G.gate_overlap(sh).durum == G.KALDI


def test_gate_duplicates_and_closed_faulty():
    sh = mini_sheet(1.2)
    assert G.gate_duplicates(sh).durum == G.GECTI and G.gate_closed(sh).durum == G.GECTI
    sh.items.append(Item("zemin", "z", sq(200, 0)))
    assert G.gate_duplicates(sh).durum == G.KALDI
    sh2 = mini_sheet(1.2)
    broken = [b.copy() for b in sh2.items[0].segs]
    broken[-1][3] = broken[-1][3] + (0.5, 0)
    sh2.items[0] = Item("parca", "g", broken, 0)
    assert G.gate_closed(sh2).durum == G.KALDI


def test_gate_detail_faulty():
    ok = SimpleNamespace(needs_approval=False, detail_loss=[], items=[], removed_crumbs=0, removed_seams=0)
    assert G.gate_detail(ok).durum == G.GECTI
    cl = SimpleNamespace(needs_approval=True, detail_loss=[], items=[SimpleNamespace(status="orta_cizgi_adayi")])
    assert G.gate_detail(cl).durum == G.KALDI                       # K10
    loss = SimpleNamespace(needs_approval=False, detail_loss=[1], items=[])
    assert G.gate_detail(loss).durum == G.KALDI                     # K2


def test_gate_file_faulty(tmp_path):
    c = ctx(7)
    assert G.gate_file(c["path"], CFG).durum == G.GECTI
    doc = ezdxf.readfile(str(c["path"]))
    doc.layers.add("Yazi")
    doc.modelspace().add_text("x", dxfattribs={"layer": "Yazi"})
    bad = tmp_path / "bad.dxf"
    doc.saveas(bad)
    g = G.gate_file(bad, CFG)
    assert g.durum == G.KALDI and "TEXT" in g.ayrinti and "katman" in g.ayrinti


def test_gate_group_count_uncertain_names_faulty():
    c = ctx(7)
    m = copy.copy(c["model"])
    assert G.gate_group_count(m, c["sep"]).durum == G.GECTI
    assert G.gate_color_names(m).durum == G.GECTI
    m0 = copy.copy(m)
    m0.groups = []
    g = G.gate_group_count(m0, c["sep"])
    assert g.durum == G.UYARI and not g.engelleyici
    m1 = copy.copy(m)
    m1.groups = [copy.copy(x) for x in m.groups]
    m1.groups[0].name = None                                         # Belirsiz renk (K6)
    g = G.gate_color_names(m1, CFG)                                  # varsayilan: DXF uretilir, uyari (04.12.2026)
    assert g.durum == G.UYARI and not g.engelleyici and "renk kodu" in g.ayrinti
    eski = {**CFG, "katalog_eslesme": {**CFG["katalog_eslesme"], "belirsiz_renkte_uret": False}}
    g = G.gate_color_names(m1, eski)
    assert g.durum == G.KALDI and g.engelleyici
    c10 = ctx(10)
    u = G.gate_uncertain(c10["model"], c10["thin"])
    assert u.durum == G.UYARI and "K9" in u.ayrinti and not u.engelleyici


# --- referanslar: engelleyici kapi kalmaz, rapor uretilir ---
@pytest.mark.parametrize("n", REF_IDS)
def test_reference_gates_and_report(n):
    from paspas_dxf.compare import explain
    from paspas_dxf.fidelity import mean_deviation_px
    from paspas_dxf.refmeasure import measure_reference
    from paspas_dxf.report import write_reports
    c = ctx(n)
    gates = G.run_gates(c["model"], c["sheet"], c["path"], c["sc"], c["info"], c["thin"], c["sep"], CFG)
    assert len(gates) == 12
    assert G.blocking_failures(gates) == [], [g.as_dict() for g in G.blocking_failures(gates)]
    sc = c["sc"]
    res = dict(surum="test", giris=f"{n}.tif", cikis=str(c["path"]), katalog_sha256=catalog_hash(), durum="URETILDI",
               sure_sn=0.0, **{k: c[k] for k in ("info", "sc", "sep", "vec", "thin", "model", "nested", "sheet", "cleanup")},
               gates=gates, olcum=measure_reference(str(c["path"])))
    for g, r in res["nested"]:
        r.setdefault("sure_sn", 0.0)
    cmp, expl, unexp = explain(c["model"], sc, c["info"], str(dxf(n)), CFG)
    res["referans"] = dict(yol=str(dxf(n)), karsilastirma=cmp, aciklanan=expl, aciklanamayan=unexp,
                           olcum=measure_reference(str(dxf(n))))
    res["sapma"] = {k: (v[0] * sc.px_mm * sc.s, v[1]) for k, v in mean_deviation_px(c["vec"], c["sep"].label).items()}
    rep = write_reports(res, CFG, OUT / f"{n}.rapor.html", OUT / f"{n}.rapor.json")
    j = json.loads((OUT / f"{n}.rapor.json").read_text(encoding="utf-8"))
    assert j["durum"] == "URETILDI" and len(j["kapilar"]) == 12
    assert j["referans"]["aciklanamayan_farklar"] == []
    assert all(g["kontur_sapmasi_mm"] <= 0.2 for g in j["gruplar"])
    assert all(g["min_bosluk_mm"] is None or g["min_bosluk_mm"] >= 1.0 for g in j["gruplar"])
    assert "<table>" in (OUT / f"{n}.rapor.html").read_text(encoding="utf-8")
