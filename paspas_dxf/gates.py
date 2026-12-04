"""Adim 9: dogrulama kapilari. Her kapi: GECTI / UYARI / KALDI.
KALDI olan bir engelleyici kapi varsa DXF uretim icin teslim edilmez (K10: belirsizlikte otomatik islem yok)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import ezdxf
import numpy as np

from .layout import _overlap

GECTI, UYARI, KALDI = "GECTI", "UYARI", "KALDI"


@dataclass
class Gate:
    ad: str
    durum: str
    ayrinti: str
    engelleyici: bool = True

    def as_dict(self):
        return asdict(self)


def _g(ad, ok, ok_msg, bad_msg, engelleyici=True, warn=False):
    if ok:
        return Gate(ad, GECTI, ok_msg, engelleyici)
    return Gate(ad, UYARI if warn else KALDI, bad_msg, engelleyici)


def gate_border(sheet, sc):
    bw, bh = sheet.border
    ok = abs(bw - sc.border_w) < 1e-6 and abs(bh - sc.border_h) < 1e-6
    return _g("Sinir", ok, f"{bw:.1f} x {bh:.1f} mm (TIFF olcusu - kenar payi)",
              f"sinir {bw:.3f} x {bh:.3f}, beklenen {sc.border_w:.3f} x {sc.border_h:.3f}")


def gate_proportion(sc, info, tol=1e-6):
    sx = sc.img_w_scaled / info.w_mm_exact
    sy = sc.img_h_scaled / info.h_mm_exact
    cx = abs(2 * sc.offset_x + sc.img_w_scaled - sc.border_w)
    cy = abs(2 * sc.offset_y + sc.img_h_scaled - sc.border_h)
    ok = abs(sx - sy) < tol and abs(sx - sc.s) < tol and cx < 1e-6 and cy < 1e-6
    return _g("Oranti", ok, f"tek olcek s = {sc.s:.6f} iki eksende, tasarim ortali (K1)",
              f"sx={sx:.6f} sy={sy:.6f} s={sc.s:.6f}, merkez farki {cx:.4f}/{cy:.4f} mm")


def _piece_map(model):
    m = {}
    for g in model.groups:
        for p in g.pieces:
            m[p.id] = p
    return m


def gate_transform(model, sheet, tol=1e-6):
    """Her parca yalniz otelenmis olmali: tum kontrol noktalarinda ayni (dx, dy) (K3, dondurme/olcek yok)."""
    pm = _piece_map(model)
    seen = {}
    bad = []
    for it in sheet.items:
        if it.role != "parca":
            continue
        seen.setdefault(it.piece_id, []).append(np.vstack(it.segs))
    for pid, arrs in seen.items():
        p = pm.get(pid)
        if p is None:
            bad.append(pid)
            continue
        orig = [np.vstack(p.outer)] + [np.vstack(h) for h in p.holes]
        if len(orig) != len(arrs) or any(a.shape != o.shape for a, o in zip(arrs, orig)):
            bad.append(pid)
            continue
        d = arrs[0][0] - orig[0][0]
        if not all(np.allclose(a - o, d, atol=tol) for a, o in zip(arrs, orig)):
            bad.append(pid)
    missing = set(pm) - set(seen)
    ok = not bad and not missing
    return _g("Donusum", ok, f"{len(seen)} parca yalniz otelendi (dondurme 0, olcek 1)",
              f"donusum hatasi: parca {sorted(bad)[:10]}, eksik {sorted(missing)[:10]}")


def _group_polys(sheet):
    from .nesting import true_polygon
    from .topology import Piece
    by = {}
    for it in sheet.items:
        if it.role == "parca":
            by.setdefault(it.group, {}).setdefault(it.piece_id, []).append(it.segs)
    out = {}
    for g, d in by.items():
        out[g] = [true_polygon(Piece(pid, 0, 0, l[0], l[1:], 1.0, None), 0.002) for pid, l in d.items()]
    return out


def gate_gap(sheet, cfg):
    gap = cfg["nesting"]["parca_boslugu_mm"]
    from shapely.strtree import STRtree
    worst = (np.inf, None)
    for g, polys in _group_polys(sheet).items():
        if len(polys) < 2:
            continue
        tree = STRtree(polys)
        for i, pg in enumerate(polys):
            for j in tree.query(pg.buffer(gap * 2)):
                if j > i:
                    d = pg.distance(polys[j]) - 0.004
                    if d < worst[0]:
                        worst = (d, g)
    ok = worst[0] >= gap
    msg = "tek parcali gruplar" if worst[1] is None else f"en kucuk {worst[0]:.3f} mm ({worst[1]})"
    return _g("Parca boslugu", ok, f">= {gap} mm; {msg}", f"{worst[1]}: {worst[0]:.3f} mm < {gap} mm")


def gate_overlap(sheet):
    over = []
    for g, polys in _group_polys(sheet).items():
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                if polys[i].intersects(polys[j]) and polys[i].intersection(polys[j]).area > 1e-9:
                    over.append((g, i, j))
    boxes = [("grup " + n, b) for n, b in sheet.group_boxes] + [("etiket " + n, b) for n, b in sheet.label_boxes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _overlap(boxes[i][1], boxes[j][1]):
                over.append((boxes[i][0], boxes[j][0]))
    return _g("Cakisma", not over, "parca, grup, etiket ve sinir cakismasi yok", f"cakisma: {over[:5]}")


def gate_duplicates(sheet):
    keys = {}
    dup = 0
    for it in sheet.items:
        k = tuple(np.round(np.vstack(it.segs), 6).ravel())
        dup += k in keys
        keys[k] = 1
    return _g("Cift kontur", dup == 0, "cift kontur yok (K4)", f"{dup} cift kontur")


def gate_detail(thin_report):
    if thin_report is None:
        return Gate("Detay kaybi", GECTI, "ince cizgi analizi verilmedi")
    if thin_report.needs_approval:
        n = sum(1 for i in thin_report.items if i.status == "orta_cizgi_adayi")
        return Gate("Detay kaybi", KALDI, f"{n} guvenilir orta cizgi adayi: hedef grup belirlenemedi, onay gerekli (K2/K10)")
    loss = thin_report.detail_loss
    if loss:
        return Gate("Detay kaybi", KALDI, f"{len(loss)} belirgin ince iz konturlanamadi (K2)")
    return Gate("Detay kaybi", GECTI, f"kayip yok (kirinti {thin_report.removed_crumbs}, dikis {thin_report.removed_seams}, "
                                      f"kucuk leke {getattr(thin_report, 'removed_specks', 0)} temizlendi)")


def gate_closed(sheet):
    bad = sum(1 for it in sheet.items if not np.allclose(it.segs[0][0], it.segs[-1][3], atol=1e-9)
              or any(not np.allclose(a[3], b[0], atol=1e-9) for a, b in zip(it.segs, it.segs[1:])))
    return _g("Kapalilik", bad == 0, f"{len(sheet.items)} halka kapali ve surekli", f"{bad} acik/kopuk halka")


def gate_file(dxf_path, cfg, n_sinir=1):
    d = cfg["dxf"]
    doc = ezdxf.readfile(str(dxf_path))
    errs = []
    if doc.audit().has_errors:
        errs.append("audit hatasi")
    if doc.dxfversion != d["surum"]:
        errs.append(f"surum {doc.dxfversion}")
    if doc.header.get("$DWGCODEPAGE") != d["kod_sayfasi"]:
        errs.append(f"kod sayfasi {doc.header.get('$DWGCODEPAGE')}")
    if doc.header.get("$INSUNITS") != 4:
        errs.append("birim mm degil")
    ents = list(doc.modelspace())
    types = {e.dxftype() for e in ents}
    if not types <= {"SPLINE", "LWPOLYLINE"}:
        errs.append(f"izinsiz nesne {sorted(types - {'SPLINE', 'LWPOLYLINE'})}")
    layers = {e.dxf.layer for e in ents}
    if layers != {d["katman"]}:
        errs.append(f"katmanlar {sorted(layers)}")
    if any(e.dxf.get("color", 256) != 256 for e in ents):
        errs.append("ByLayer disi renk (K5)")
    if len(doc.blocks) != 2:
        errs.append(f"blok sayisi {len(doc.blocks)}")
    if len(doc.objects.query("GROUP")):
        errs.append("GROUP nesnesi")
    if sum(1 for e in ents if e.dxftype() == "LWPOLYLINE") != n_sinir:
        errs.append(f"sinir LWPOLYLINE sayisi {n_sinir} degil")
    return _g("Dosya yapisi", not errs, f"{d['surum']}, {d['kod_sayfasi']}, mm, tek katman, {len(ents)} nesne",
              "; ".join(errs))


def gate_group_count(model, sep):
    n_col = len([c for c in sep.colors if c.index != sep.background]) if sep is not None else len(model.groups)
    ok = len(model.groups) > 0 and len(model.groups) == n_col
    return _g("Grup sayisi", ok, f"{len(model.groups)} renk grubu + zemin",
              f"{len(model.groups)} grup; tasarimdaki zemin disi renk sayisi {n_col}", engelleyici=False, warn=True)


def gate_uncertain(model, thin_report, sep=None):
    notes = []
    unc = getattr(sep, "uncertain_regions", None) or []
    if unc:
        notes.append(f"{len(unc)} belirsiz renk bolgesi (palete uymayan kucuk dolu alan; komsu renge katildi): "
                     + ", ".join(f"{u['rgb']} -> {u.get('atanan')}" for u in unc[:3]))
    if model.pending_pieces:
        notes.append(f"{len(model.pending_pieces)} parca karar bekliyor (K9): {model.pending_pieces[0].pending}")
    from .colors import rgb2hex
    for g in model.groups:
        if g.match.confidence != "Kesin":
            notes.append(f"{g.name or rgb2hex(g.rgb)}: eslesme {g.match.confidence} (dE {g.match.dE:.1f})")
    w = model.warnings
    if w is not None:
        if w.specks:
            notes.append(f"{len(w.specks)} kucuk leke")
        if w.thin_pieces:
            notes.append(f"{len(w.thin_pieces)} ince parca")
        if w.narrow_gaps:
            notes.append(f"{len(w.narrow_gaps)} dar ara")
    if thin_report is not None:
        b = [i for i in thin_report.items if i.status == "belirsiz"]
        if b:
            notes.append(f"{len(b)} belirsiz ince cizgi olcumu")
    return _g("Belirsizlikler", not notes, "belirsizlik yok", "; ".join(notes), engelleyici=False, warn=True)


def gate_color_names(model, cfg=None):
    """Katalogla eslesmeyen renk. Varsayilan (kullanici karari 04.12.2026): DXF yine uretilir, etikete renk kodu
    yazilir, kapi UYARI verir. katalog_eslesme.belirsiz_renkte_uret: false ile eski davranis (onay, DXF yok)."""
    uret = bool(((cfg or {}).get("katalog_eslesme") or {}).get("belirsiz_renkte_uret", True))
    missing = [g for g in model.groups if not g.name]
    zok = bool(model.zemin_name)
    ok = not missing and zok
    from .colors import rgb2hex

    def why(m):
        r = getattr(m, "reason", None)
        return f" ({r})" if r else ""
    msg = ", ".join(rgb2hex(g.rgb) + why(g.match) for g in missing) + ("" if zok else " zemin" + why(model.zemin_match))
    sonuc = "DXF uretildi, etikette renk kodu; malzemeyi kontrol edin" if uret else "onay gerekli"
    return _g("Renk adi", ok, "tum gruplar katalogdan adlandirildi (K6/K11)",
              f"katalogla eslesmeyen (Belirsiz) renk: {msg.strip(', ')}; {sonuc}", engelleyici=not uret, warn=uret)


def run_gates(model, sheet, dxf_path, sc, info, thin_report, sep, cfg):
    return [
        gate_border(sheet, sc),
        gate_proportion(sc, info),
        gate_transform(model, sheet),
        gate_gap(sheet, cfg),
        gate_overlap(sheet),
        gate_duplicates(sheet),
        gate_detail(thin_report),
        gate_closed(sheet),
        gate_file(dxf_path, cfg),
        gate_group_count(model, sep),
        gate_uncertain(model, thin_report, sep),
        gate_color_names(model, cfg),
    ]


def blocking_failures(gates):
    return [g for g in gates if g.engelleyici and g.durum == KALDI]
