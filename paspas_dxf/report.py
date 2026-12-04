"""Adim 9: dosya basina karsilastirma raporu (JSON + HTML)."""
from __future__ import annotations

import html
import json
from collections import Counter

import numpy as np

from .colors import rgb2hex


def _match(m):
    return dict(ad=m.name, rgb=rgb2hex(m.rgb), ton=m.tone, ton_kaynak=m.tone_source, dE=round(m.dE, 2),
                guven=m.confidence, ikinci_aday=m.second_name,
                ikinci_dE=None if m.second_dE is None else round(m.second_dE, 2), malzeme=m.material,
                tolerans_dE=getattr(m, "tolerance", None), neden=getattr(m, "reason", None))


def _renk(sep):
    """CIEDE2000 renk eslesmesi ozeti: ayni katalog rengine katilan tonlar, kararsiz tonlar, belirsiz bolgeler."""
    if sep is None:
        return None
    return dict(notlar=[n["mesaj"] for n in getattr(sep, "notes", [])],
                belirsiz_bolgeler=getattr(sep, "uncertain_regions", []),
                aciklanamayan_pay=round(float(sep.unexplained_share), 5))


def _kenar(res, cfg):
    """Bulanik / buyutulmus kaynakta kenar duzeltme ozeti."""
    vec = res.get("vec")
    if vec is None:
        return None
    inner = [c for c in vec.chains if c.left != vec.outside and c.right != vec.outside]
    n = sum(1 for c in inner if c.regular)
    mod = cfg.get("vektor", {}).get("kenar_duzeltme", "otomatik")
    if mod == "kapali":
        durum = "kapali (ayar)"
    elif n == 0:
        durum = "gerekmedi (kaynak keskin)"
    elif n == len(inner):
        durum = "uygulandi (kaynak bulanik / buyutulmus)"
    else:
        durum = "kismen uygulandi (bulanik bolgeler)"
    return dict(durum=durum, kaynak_gecis_px=round(float(getattr(vec, "source_width", 0.0)), 2),
                duzeltilen_sinir=n, toplam_sinir=len(inner))


def build_report(res, cfg):
    info, sc, model, sep = res["info"], res["sc"], res["model"], res["sep"]
    thin = res["thin"]
    groups = []
    for g, r in res["nested"]:
        groups.append(dict(
            ad=g.name, eslesme=_match(g.match), tonlar=list(getattr(sep.colors[g.color], "members", []) or []),
            parca=len(g.pieces),
            parca_alani_mm2=round(sum(p.area_mm2 for p in g.pieces), 1),
            yerlesim_kutusu_mm=[round(r["w"], 1), round(r["h"], 1)], yerlesim_alani_mm2=round(r["area"], 1),
            min_bosluk_mm=None if not np.isfinite(r["min_gap"]) else round(r["min_gap"], 4),
            medyan_komsu_mm=None if not np.isfinite(r["median_gap"]) else round(r["median_gap"], 3),
            nesting_modu=r["mode"], sure_sn=round(r.get("sure_sn", 0), 1),
            kontur_sapmasi_mm=round(res["sapma"].get(g.color, (float("nan"),))[0], 3)))
    w = model.warnings
    rep = dict(
        surum=res["surum"], durum=res["durum"], giris=res["giris"], cikis=res["cikis"],
        katalog_sha256=res["katalog_sha256"], sure_sn=round(res["sure_sn"], 1),
        olculer=dict(tiff_px=[info.w_px, info.h_px], dpi=[info.dpi_x, info.dpi_y], paspas_mm=[info.mat_w_mm, info.mat_h_mm],
                     sinir_mm=[sc.border_w, sc.border_h], olcek_s=round(sc.s, 6),
                     tasarim_mm=[round(sc.img_w_scaled, 2), round(sc.img_h_scaled, 2)],
                     ofset_mm=[round(sc.offset_x, 2), round(sc.offset_y, 2)]),
        zemin=dict(ad=model.zemin_name, eslesme=_match(model.zemin_match) if model.zemin_match else None,
                   kontur=len(model.zemin_contours),
                   kontur_sapmasi_mm=round(res["sapma"].get(model.background, (float("nan"),))[0], 3)),
        gruplar=groups,
        detay=dict(orta_cizgi_onayi_gerekli=thin.needs_approval, detay_kaybi=len(thin.detail_loss),
                   ince_olcumler=dict(Counter(i.status for i in thin.items)),
                   temizlenen_kirinti=thin.removed_crumbs, temizlenen_dikis=thin.removed_seams,
                   silinen_kucuk_leke=getattr(thin, "removed_specks", 0),
                   kayip_bilesen=len(thin.lost_components), boyun_uyarisi=len(thin.necks)),
        uyarilar=dict(kucuk_leke=len(w.specks), ince_parca=len(w.thin_pieces), dar_ara=len(w.narrow_gaps)),
        kenar_duzeltme=_kenar(res, cfg),
        renk_eslesme=_renk(sep),
        bekleyenler=[dict(konu=p.pending, alan_mm2=round(p.area_mm2, 1)) for p in model.pending_pieces],
        kapilar=[g.as_dict() for g in res["gates"]],
    )
    if "olcum" in res:
        m = res["olcum"]
        rep["dosya_yapisi"] = {k: m[k] for k in ("version", "insunits", "codepage", "layers_used", "entity_types",
                                                 "n_image", "n_group", "border_lineweight", "all_closed",
                                                 "zemin_duplicates", "matched_total")}
        rep["dosya_yapisi"]["grup_araliklari_mm"] = [round(v, 1) for v in m["group_gaps"]]
    if "referans" in res and "alan_oranlari" in res["referans"]:
        for gd, o in zip(groups, res["referans"]["alan_oranlari"]):
            gd["alan_referans_orani"] = o
    for (g, r), gd in zip(res["nested"], groups):
        st = r.get("stats") or {}
        gd["yerlesim"] = {k: st.get(k) for k in ("rows", "words", "units", "ring_blocks", "decor_blocks", "decor_relaxed",
                                                 "marks_settled", "cluster_moves") if k in st}
    if "referans" in res:
        R = res["referans"]
        rm = R["olcum"]
        rep["referans"] = dict(
            yol=R["yol"], sinir_mm=[rm["border_w"], rm["border_h"]],
            gruplar=[dict(grup=c["group"], bizim=c["ours"], referans=c["ref"], eslesen=c["matched"]) for c in R["karsilastirma"]],
            aciklanan_farklar=[dict(grup=a, neden=b, alan_mm2=c) for a, b, c in R["aciklanan"]],
            aciklanamayan_farklar=[str(u) for u in R["aciklanamayan"]],
            referans_grup_araliklari_mm=[round(v, 1) for v in rm["group_gaps"]])
    return rep


def _table(rows, head):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def to_html(rep):
    css = ("body{font-family:system-ui,sans-serif;margin:24px;color:#222;max-width:1100px}"
           "table{border-collapse:collapse;margin:8px 0 20px;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}"
           "th{background:#f3f3f3}.GECTI{color:#176f2c}.UYARI{color:#9a6700}.KALDI{color:#b42318;font-weight:600}"
           "h1{font-size:20px}h2{font-size:16px;margin-top:24px}")
    o = rep["olculer"]
    parts = [f"<h1>Donusum raporu - {html.escape(rep['giris'])}</h1>",
             f"<p><b>Durum:</b> <span class='{'GECTI' if rep['durum'] == 'URETILDI' else 'KALDI'}'>{rep['durum']}</span>"
             f" · surum {rep['surum']} · sure {rep['sure_sn']} sn · katalog sha256 {rep['katalog_sha256'][:12]}…</p>",
             "<h2>Dogrulama kapilari</h2>",
             _table([(g["ad"], g["durum"], g["ayrinti"], "evet" if g["engelleyici"] else "uyari") for g in rep["kapilar"]],
                    ["Kapi", "Durum", "Ayrinti", "Engelleyici"]).replace("<td>GECTI</td>", "<td class='GECTI'>GECTI</td>")
             .replace("<td>UYARI</td>", "<td class='UYARI'>UYARI</td>").replace("<td>KALDI</td>", "<td class='KALDI'>KALDI</td>"),
             "<h2>Olculer</h2>",
             _table([("TIFF", f"{o['tiff_px'][0]} x {o['tiff_px'][1]} px, {o['dpi'][0]:.0f} DPI"),
                     ("Paspas", f"{o['paspas_mm'][0]} x {o['paspas_mm'][1]} mm"),
                     ("Sinir", f"{o['sinir_mm'][0]} x {o['sinir_mm'][1]} mm"),
                     ("Olcek", f"s = {o['olcek_s']} (iki eksende ayni)"),
                     ("Tasarim / ofset", f"{o['tasarim_mm'][0]} x {o['tasarim_mm'][1]} mm, ofset {o['ofset_mm']}")], ["", ""]),
             "<h2>Renkler ve gruplar</h2>"]
    z = rep["zemin"]
    rows = []
    if z["eslesme"]:
        e = z["eslesme"]
        rows.append(("zemin", z["ad"], e["rgb"], e["ton"], e["dE"], e["guven"], e["ikinci_aday"], e["malzeme"] or "—",
                     z["kontur"], "", "", "", z["kontur_sapmasi_mm"]))
    for g in rep["gruplar"]:
        e = g["eslesme"]
        rows.append(("grup", g["ad"] or f"BELIRSIZ: {e.get('neden') or ''}", " + ".join(g.get("tonlar") or [e["rgb"]]),
                     e["ton"], e["dE"], e["guven"], e["ikinci_aday"], e["malzeme"] or "—",
                     g["parca"], f"{g['yerlesim_kutusu_mm'][0]} x {g['yerlesim_kutusu_mm'][1]}", g["min_bosluk_mm"],
                     g["nesting_modu"], g.get("alan_referans_orani", ""), g["kontur_sapmasi_mm"]))
    for r in rows:
        if r[0] == "zemin":
            rows[rows.index(r)] = r[:12] + ("",) + r[12:]
    parts.append(_table(rows, ["Tur", "Ad", "RGB", "Katalog tonu", "dE", "Guven", "2. aday", "Malzeme", "Parca/kontur",
                               "Yerlesim (mm)", "Min bosluk", "Mod", "Alan / referans", "Kontur sapmasi (mm)"]))
    d = rep["detay"]
    parts += ["<h2>Detay ve uyarilar</h2>",
              _table([("Orta cizgi onayi gerekli", d["orta_cizgi_onayi_gerekli"]), ("Detay kaybi", d["detay_kaybi"]),
                      ("Ince cizgi olcumleri", d["ince_olcumler"]), ("Temizlenen kirinti / dikis / kucuk leke", f"{d['temizlenen_kirinti']} / {d['temizlenen_dikis']} / {d.get('silinen_kucuk_leke', 0)}"),
                      ("Kucuk leke / ince parca / dar ara", f"{rep['uyarilar']['kucuk_leke']} / {rep['uyarilar']['ince_parca']} / {rep['uyarilar']['dar_ara']}"),
                      ("Kenar duzeltme", (f"{rep['kenar_duzeltme']['durum']}: {rep['kenar_duzeltme']['duzeltilen_sinir']} / "
                                          f"{rep['kenar_duzeltme']['toplam_sinir']} sinir, kaynak gecis bandi "
                                          f"{rep['kenar_duzeltme']['kaynak_gecis_px']} px") if rep.get("kenar_duzeltme") else "—"),
                      ("Renk eslesme (CIEDE2000)", "; ".join((rep.get("renk_eslesme") or {}).get("notlar") or []) or "ek not yok"),
                      ("Belirsiz renk bolgesi", "; ".join(f"{u['rgb']} ({u['alan_px']} px, en yakin {u.get('en_yakin')} dE {u.get('dE')}, "
                                                          f"atanan {u.get('atanan')})"
                                                          for u in (rep.get("renk_eslesme") or {}).get("belirsiz_bolgeler") or []) or "yok"),
                      ("Bekleyen kararlar", "; ".join(f"{b['konu']} ({b['alan_mm2']} mm2)" for b in rep["bekleyenler"]) or "yok")], ["", ""])]
    if "dosya_yapisi" in rep:
        parts += ["<h2>Dosya yapisi</h2>", _table(list(rep["dosya_yapisi"].items()), ["Alan", "Deger"])]
    if "referans" in rep:
        R = rep["referans"]
        parts += [f"<h2>Referans karsilastirmasi ({html.escape(R['yol'])})</h2>",
                  _table([(g["grup"], g["bizim"], g["referans"], g["eslesen"]) for g in R["gruplar"]],
                         ["Grup", "Bizim parca", "Referans parca", "Eslesen"]),
                  _table([(k, v) for k, v in Counter((a["grup"], a["neden"]) for a in R["aciklanan_farklar"]).items()],
                         ["(Grup, aciklanan fark)", "Adet"]),
                  f"<p>Aciklanamayan fark: <b>{len(R['aciklanamayan_farklar'])}</b></p>"]
    return f"<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>Donusum raporu</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"


def write_reports(res, cfg, html_path=None, json_path=None):
    rep = build_report(res, cfg)
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    if html_path:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(to_html(rep))
    return rep
