"""Pencereli uygulama: toplu ve tekli TIFF -> DXF donusturme (tkinter; Windows'ta ek kurulum gerektirmez)."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .batch import BASARILI, DURUM_ADI, HATALI, ONAY, _cikis_yollari, tek_dosya_isle, tiff_bul, toplu_donustur
from .siparis import siparis_klasorleri

RENK = {BASARILI: "#176f2c", HATALI: "#b42318", ONAY: "#9a6700", "isleniyor": "#1d4ed8", "bekliyor": "#666666"}


def ac(yol):
    """Dosya ya da klasoru isletim sisteminin varsayilan programiyla acar."""
    try:
        if os.name == "nt":
            os.startfile(str(yol))  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(yol)])
        else:
            subprocess.Popen(["xdg-open", str(yol)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        messagebox.showerror("Açılamadı", f"{yol}\n{e}")


class App(tk.Tk):
    def __init__(self, test_modu=False):
        super().__init__()
        self.test_modu = test_modu
        self.title(f"Paspas DXF {__version__} — TIFF → DXF dönüştürücü")
        self.geometry("1180x760")
        self.minsize(900, 600)
        self.q = queue.Queue()
        self.calisiyor = False
        self.durdur_istegi = False
        self.aktif_surec = None
        self.son_ozet = None
        self.tekli_sonuc = None
        st = ttk.Style(self)
        if "vista" in st.theme_names():
            st.theme_use("vista")
        elif "clam" in st.theme_names():
            st.theme_use("clam")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.f_toplu, self.f_tekli, self.f_hak = ttk.Frame(nb, padding=10), ttk.Frame(nb, padding=10), ttk.Frame(nb, padding=14)
        nb.add(self.f_toplu, text="  Toplu dönüştürme  ")
        nb.add(self.f_tekli, text="  Tekli dönüştürme  ")
        nb.add(self.f_hak, text="  Hakkında  ")
        self._toplu_sekme()
        self._tekli_sekme()
        self._hakkinda()
        self.protocol("WM_DELETE_WINDOW", self._kapat)
        self.after(100, self._kuyruk)

    # ------------------------------------------------------------------ toplu
    def _toplu_sekme(self):
        f = self.f_toplu
        f.columnconfigure(1, weight=1)
        self.v_giris, self.v_cikis, self.v_ayar = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.v_alt = tk.BooleanVar(value=False)
        self.v_birlestir = tk.BooleanVar(value=False)
        ttk.Label(f, text="TIFF klasörü:").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v_giris).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Klasör seç…", command=self._giris_sec).grid(row=0, column=2)
        ttk.Label(f, text="DXF çıktı klasörü:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v_cikis).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Klasör seç…", command=lambda: self._klasor_sec(self.v_cikis)).grid(row=1, column=2)
        ttk.Label(f, text="Ayar dosyası (isteğe bağlı):").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v_ayar).grid(row=2, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Dosya seç…", command=lambda: self._dosya_sec(self.v_ayar, [("YAML", "*.yaml *.yml")])).grid(row=2, column=2)
        r = ttk.Frame(f)
        r.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        ttk.Checkbutton(r, text="Alt klasörleri de tara", variable=self.v_alt, command=self._say).pack(side="left")
        ttk.Checkbutton(r, text="Klasörleri birleştir (her klasör tek DXF, adet dosya adından)", variable=self.v_birlestir,
                        command=self._say).pack(side="left", padx=(12, 0))
        self.l_bulunan = ttk.Label(r, text="")
        self.l_bulunan.pack(side="left", padx=16)
        self.b_durdur = ttk.Button(r, text="Durdur", command=self._durdur, state="disabled")
        self.b_durdur.pack(side="right")
        self.b_basla = ttk.Button(r, text="Dönüştürmeyi başlat", command=self._toplu_baslat)
        self.b_basla.pack(side="right", padx=6)
        self.pb = ttk.Progressbar(f, mode="determinate")
        self.pb.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 2))
        self.l_ilerleme = ttk.Label(f, text="Hazır. Bir TIFF klasörü seçin.")
        self.l_ilerleme.grid(row=5, column=0, columnspan=3, sticky="w")
        cols = ("durum", "sure", "aciklama")
        tv = ttk.Treeview(f, columns=cols, show="tree headings", height=10)
        tv.heading("#0", text="Dosya")
        tv.heading("durum", text="Durum")
        tv.heading("sure", text="Süre (sn)")
        tv.heading("aciklama", text="Açıklama")
        tv.column("#0", width=230)
        tv.column("durum", width=120, anchor="w")
        tv.column("sure", width=80, anchor="e")
        tv.column("aciklama", width=640)
        for k, c in RENK.items():
            tv.tag_configure(k, foreground=c)
        sb = ttk.Scrollbar(f, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        tv.grid(row=6, column=0, columnspan=2, sticky="nsew", pady=6)
        sb.grid(row=6, column=2, sticky="nsw", pady=6)
        tv.bind("<Double-1>", self._satir_ac)
        self.tv = tv
        f.rowconfigure(6, weight=3)
        lf = ttk.Frame(f)
        lf.grid(row=7, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(7, weight=2)
        self.listeler, self.l_liste = {}, {}
        for j, d in enumerate((BASARILI, HATALI, ONAY)):
            lf.columnconfigure(j, weight=1)
            lab = ttk.Label(lf, text=f"{DURUM_ADI[d]} (0)", foreground=RENK[d], font=("Segoe UI", 10, "bold"))
            lab.grid(row=0, column=j, sticky="w", padx=4)
            lb = tk.Listbox(lf, height=6, activestyle="none")
            lb.grid(row=1, column=j, sticky="nsew", padx=4)
            lb.bind("<Double-1>", lambda e, d=d: self._liste_ac(d))
            self.listeler[d], self.l_liste[d] = lb, lab
            self.listeler[d].kayit = []
        lf.rowconfigure(1, weight=1)
        alt = ttk.Frame(f)
        alt.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.l_ozet = ttk.Label(alt, text="", font=("Segoe UI", 11, "bold"))
        self.l_ozet.pack(side="left")
        self.b_rapor = ttk.Button(alt, text="Toplu raporu aç", state="disabled",
                                  command=lambda: ac(Path(self.son_ozet["cikis_klasoru"]) / "toplu_rapor.html"))
        self.b_rapor.pack(side="right")
        self.b_klasor = ttk.Button(alt, text="Çıktı klasörünü aç", state="disabled",
                                   command=lambda: ac(self.son_ozet["cikis_klasoru"]))
        self.b_klasor.pack(side="right", padx=6)

    def _giris_sec(self):
        d = filedialog.askdirectory(title="TIFF dosyalarının bulunduğu klasörü seçin")
        if d:
            self.v_giris.set(os.path.normpath(d))
            if not self.v_cikis.get():
                self.v_cikis.set(os.path.normpath(os.path.join(d, "DXF_cikti")))
            self._say()

    def _klasor_sec(self, var):
        d = filedialog.askdirectory(title="Klasör seçin")
        if d:
            var.set(os.path.normpath(d))

    def _dosya_sec(self, var, tipler):
        p = filedialog.askopenfilename(filetypes=tipler + [("Tüm dosyalar", "*.*")])
        if p:
            var.set(os.path.normpath(p))

    def _birimler(self, giris):
        if self.v_birlestir.get():
            return siparis_klasorleri(giris, self.v_cikis.get().strip() or os.path.join(giris, "DXF_cikti"))
        return tiff_bul(giris, self.v_alt.get())

    def _say(self):
        try:
            n = len(self._birimler(self.v_giris.get()))
            self.l_bulunan.configure(text=f"{n} {'sipariş klasörü' if self.v_birlestir.get() else 'TIFF dosyası'} bulundu")
        except Exception:
            self.l_bulunan.configure(text="")

    def _toplu_baslat(self):
        if self.calisiyor:
            return
        giris = self.v_giris.get().strip()
        if not giris or not os.path.isdir(giris):
            self._uyari("Klasör yok", "Lütfen TIFF dosyalarının bulunduğu klasörü seçin.")
            return
        cikis = self.v_cikis.get().strip() or os.path.join(giris, "DXF_cikti")
        self.v_cikis.set(cikis)
        ayar = self.v_ayar.get().strip() or None
        if ayar and not os.path.isfile(ayar):
            self._uyari("Ayar dosyası yok", ayar)
            return
        dosyalar = self._birimler(giris)
        if not dosyalar:
            self._uyari("TIFF bulunamadı", "Seçilen klasörde .tif / .tiff dosyası yok.")
            return
        self.tv.delete(*self.tv.get_children())
        for p in dosyalar:
            self.tv.insert("", "end", iid=str(p), text=str(p.relative_to(giris)) if p != Path(giris) else p.name,
                           values=("Bekliyor", "", ""),
                           tags=("bekliyor",))
        for d, lb in self.listeler.items():
            lb.delete(0, "end")
            lb.kayit = []
            self.l_liste[d].configure(text=f"{DURUM_ADI[d]} (0)")
        self.pb.configure(maximum=len(dosyalar), value=0)
        self.l_ozet.configure(text="")
        self.l_bulunan.configure(text=f"{len(dosyalar)} {'sipariş klasörü' if self.v_birlestir.get() else 'TIFF dosyası'} bulundu")
        self.calisiyor, self.durdur_istegi = True, False
        self.b_basla.configure(state="disabled")
        self.b_durdur.configure(state="normal")
        self.b_rapor.configure(state="disabled")
        self.b_klasor.configure(state="disabled")
        threading.Thread(target=self._toplu_is, args=(giris, cikis, ayar, self.v_alt.get(), self.v_birlestir.get()),
                         daemon=True).start()

    def _toplu_is(self, giris, cikis, ayar, alt, birlestir=False):
        try:
            oz = toplu_donustur(giris, cikis, ayar, alt, birlestir=birlestir,
                                ilerleme=lambda *a: self.q.put(("ilerleme",) + a),
                                durdur=lambda: self.durdur_istegi,
                                surec_al=lambda p: setattr(self, "aktif_surec", p))
            self.q.put(("toplu_bitti", oz))
        except Exception as e:
            self.q.put(("toplu_hata", repr(e)))

    def _durdur(self):
        self.durdur_istegi = True
        self.b_durdur.configure(state="disabled")
        self.l_ilerleme.configure(text="Durduruluyor… işlenen dosya bitince durulacak.")

    def _satir_ac(self, _e=None):
        sel = self.tv.selection()
        if sel:
            s = getattr(self, "_sonuc_by_iid", {}).get(sel[0])
            if s and s.rapor_html:
                ac(s.rapor_html)

    def _liste_ac(self, d):
        lb = self.listeler[d]
        sel = lb.curselection()
        if sel:
            s = lb.kayit[sel[0]]
            if s.rapor_html:
                ac(s.rapor_html)

    # ------------------------------------------------------------------ tekli
    def _tekli_sekme(self):
        f = self.f_tekli
        f.columnconfigure(1, weight=1)
        self.v_tif, self.v_dxf, self.v_ref, self.v_ayar1 = tk.StringVar(), tk.StringVar(), tk.StringVar(), tk.StringVar()
        satirlar = [("TIFF dosyası:", self.v_tif, self._tif_sec),
                    ("DXF çıktı dosyası:", self.v_dxf, self._dxf_sec),
                    ("Referans DXF (isteğe bağlı):", self.v_ref, lambda: self._dosya_sec(self.v_ref, [("DXF", "*.dxf")])),
                    ("Ayar dosyası (isteğe bağlı):", self.v_ayar1, lambda: self._dosya_sec(self.v_ayar1, [("YAML", "*.yaml *.yml")]))]
        for i, (t, v, cmd) in enumerate(satirlar):
            ttk.Label(f, text=t).grid(row=i, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=v).grid(row=i, column=1, sticky="ew", padx=6)
            ttk.Button(f, text="Seç…", command=cmd).grid(row=i, column=2)
        r = ttk.Frame(f)
        r.grid(row=4, column=0, columnspan=3, sticky="ew", pady=8)
        self.b_tekli = ttk.Button(r, text="Dönüştür", command=self._tekli_baslat)
        self.b_tekli.pack(side="left")
        self.l_tekli = ttk.Label(r, text="", font=("Segoe UI", 11, "bold"))
        self.l_tekli.pack(side="left", padx=12)
        self.b_t_rapor = ttk.Button(r, text="Kalite raporunu aç", state="disabled",
                                    command=lambda: ac(self.tekli_sonuc.rapor_html))
        self.b_t_rapor.pack(side="right")
        self.b_t_klasor = ttk.Button(r, text="DXF klasörünü aç", state="disabled",
                                     command=lambda: ac(os.path.dirname(self.v_dxf.get())))
        self.b_t_klasor.pack(side="right", padx=6)
        self.t_tekli = tk.Text(f, height=20, wrap="word", font=("Consolas", 10))
        self.t_tekli.grid(row=5, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(5, weight=1)

    def _tif_sec(self):
        p = filedialog.askopenfilename(filetypes=[("TIFF", "*.tif *.tiff *.TIF *.TIFF"), ("Tüm dosyalar", "*.*")])
        if p:
            self.v_tif.set(os.path.normpath(p))
            q = Path(p)
            self.v_dxf.set(os.path.normpath(str(q.parent / "DXF_cikti" / (q.stem + ".dxf"))))

    def _dxf_sec(self):
        p = filedialog.asksaveasfilename(defaultextension=".dxf", filetypes=[("DXF", "*.dxf")])
        if p:
            self.v_dxf.set(os.path.normpath(p))

    def _tekli_baslat(self):
        if self.calisiyor:
            return
        tif, dxf = self.v_tif.get().strip(), self.v_dxf.get().strip()
        if not os.path.isfile(tif):
            self._uyari("TIFF yok", "Lütfen dönüştürülecek TIFF dosyasını seçin.")
            return
        if not dxf:
            q = Path(tif)
            dxf = str(q.parent / "DXF_cikti" / (q.stem + ".dxf"))
            self.v_dxf.set(dxf)
        base = dxf[:-4] if dxf.lower().endswith(".dxf") else dxf
        self.calisiyor = True
        self.b_tekli.configure(state="disabled")
        self.b_t_rapor.configure(state="disabled")
        self.l_tekli.configure(text="İşleniyor…", foreground=RENK["isleniyor"])
        self.t_tekli.delete("1.0", "end")
        args = (tif, dxf, base + ".rapor.html", base + ".rapor.json", self.v_ayar1.get().strip() or None,
                self.v_ref.get().strip() or None)
        threading.Thread(target=lambda: self.q.put(("tekli_bitti", tek_dosya_isle(*args, surec_al=lambda p: setattr(self, "aktif_surec", p)))),
                         daemon=True).start()

    # ------------------------------------------------------------------ hakkinda
    def _hakkinda(self):
        from .settings import catalog_hash
        txt = (f"Paspas DXF {__version__}\n\n"
               "72 DPI kakma paspas TIFF tasarımlarını referans CorelDRAW DXF standardında DXF'e dönüştürür.\n\n"
               "• Toplu dönüştürme: klasördeki tüm .tif/.tiff dosyaları; her dosya ayrı süreçte işlenir, hata veren "
               "dosya diğerlerini durdurmaz.\n"
               "• Çıktı: <çıktı klasörü>\\<dosya adı>.dxf, kalite raporları <çıktı klasörü>\\raporlar\\, toplu rapor "
               "<çıktı klasörü>\\toplu_rapor.html.\n"
               "• Sınıflar: Başarılı (DXF üretildi) · Onay bekliyor (karar gereken çizgi ya da bekleyen parça; katalog dışı renkte DXF üretilir, etikette renk kodu) · "
               "Hatalı (girdi/tasarım hatası).\n\n"
               "Onaylı kurallar: K1–K19 (orantılı ölçek, döndürme yok, zemin sıfır ofset, kilitli renk kataloğu, "
               "okuma sırasını koruyan yerleşim, parçalar arası ≥ 1 mm).\n"
               f"Renk kataloğu (kilitli) sha256: {catalog_hash()[:16]}…\n"
               "Etiket fontu: Liberation Sans (SIL OFL 1.1).")
        ttk.Label(self.f_hak, text=txt, justify="left", wraplength=1000).pack(anchor="w")

    # ------------------------------------------------------------------ ortak
    def _uyari(self, baslik, mesaj):
        if self.test_modu:
            self._test_uyarilar = getattr(self, "_test_uyarilar", []) + [mesaj]
        else:
            messagebox.showwarning(baslik, mesaj)

    def _kuyruk(self):
        try:
            while True:
                m = self.q.get_nowait()
                getattr(self, "_m_" + m[0])(*m[1:])
        except queue.Empty:
            pass
        self.after(100, self._kuyruk)

    def _m_ilerleme(self, olay, i, n, veri):
        if olay == "basla":
            iid = str(veri)
            if self.tv.exists(iid):
                self.tv.item(iid, values=("İşleniyor…", "", ""), tags=("isleniyor",))
                self.tv.see(iid)
            self.l_ilerleme.configure(text=f"{i + 1} / {n} — {Path(veri).name} işleniyor…")
            return
        s = veri
        self._sonuc_by_iid = getattr(self, "_sonuc_by_iid", {})
        self._sonuc_by_iid[s.dosya] = s
        if self.tv.exists(s.dosya):
            self.tv.item(s.dosya, values=(DURUM_ADI[s.durum], s.sure_sn, s.aciklama), tags=(s.durum,))
        lb = self.listeler[s.durum]
        lb.insert("end", s.goreli)
        lb.itemconfigure("end", foreground=RENK[s.durum])
        lb.kayit.append(s)
        self.l_liste[s.durum].configure(text=f"{DURUM_ADI[s.durum]} ({lb.size()})")
        self.pb.configure(value=i + 1)
        self.l_ilerleme.configure(text=f"{i + 1} / {n} tamamlandı — son: {Path(s.dosya).name}: {DURUM_ADI[s.durum]}")

    def _m_toplu_bitti(self, oz):
        self.son_ozet = oz
        self.calisiyor = False
        self.b_basla.configure(state="normal")
        self.b_durdur.configure(state="disabled")
        self.b_rapor.configure(state="normal")
        self.b_klasor.configure(state="normal")
        ek = "  (durduruldu)" if oz["durduruldu"] else ""
        metin = (f"Toplam: {oz['toplam']}   ·   Başarılı: {oz['basarili']}   ·   Hatalı: {oz['hatali']}   ·   "
                 f"Onay bekleyen: {oz['onay_bekliyor']}{ek}")
        self.l_ozet.configure(text=metin)
        self.l_ilerleme.configure(text=f"Bitti ({oz['sure_sn']} sn). Çıktılar: {oz['cikis_klasoru']}")
        if not self.test_modu:
            messagebox.showinfo("Toplu dönüşüm bitti", metin.replace("   ·   ", "\n") +
                                f"\n\nÇıktı klasörü:\n{oz['cikis_klasoru']}")

    def _m_toplu_hata(self, mesaj):
        self.calisiyor = False
        self.b_basla.configure(state="normal")
        self.b_durdur.configure(state="disabled")
        self.l_ilerleme.configure(text=f"Hata: {mesaj}")
        if not self.test_modu:
            messagebox.showerror("Hata", mesaj)

    def _m_tekli_bitti(self, s):
        self.tekli_sonuc = s
        self.calisiyor = False
        self.b_tekli.configure(state="normal")
        self.b_t_rapor.configure(state="normal" if s.rapor_html else "disabled")
        self.b_t_klasor.configure(state="normal")
        self.l_tekli.configure(text=f"{DURUM_ADI[s.durum]} ({s.sure_sn} sn)", foreground=RENK[s.durum])
        lines = [f"Dosya: {s.dosya}", f"Sonuç: {DURUM_ADI[s.durum]} — {s.aciklama}"]
        if s.dxf:
            lines.append(f"DXF: {s.dxf}")
        try:
            rap = json.loads(Path(s.rapor_json).read_text(encoding="utf-8"))
            if rap.get("kapilar"):
                lines.append("\nDoğrulama kapıları:")
                lines += [f"  {g['durum']:6s} {g['ad']}: {g['ayrinti']}" for g in rap["kapilar"]]
            for g in rap.get("gruplar", []):
                lines.append(f"  grup {g['ad']}: {g['parca']} parça, {g['yerlesim_kutusu_mm'][0]} × "
                             f"{g['yerlesim_kutusu_mm'][1]} mm, min boşluk {g['min_bosluk_mm']} mm")
            re_ = rap.get("renk_eslesme") or {}
            if re_.get("notlar") or re_.get("belirsiz_bolgeler"):
                lines.append("\nRenk eşleşme:")
                lines += [f"  {n}" for n in re_.get("notlar", [])]
                if re_.get("belirsiz_bolgeler"):
                    lines.append(f"  {len(re_['belirsiz_bolgeler'])} belirsiz renk bölgesi (raporda)")
            k = rap.get("kenar_duzeltme")
            if k:
                lines.append(f"\nKenar düzeltme: {k['durum']} — {k['duzeltilen_sinir']} / {k['toplam_sinir']} sınır "
                             f"(kaynak geçiş bandı {k['kaynak_gecis_px']} px)")
        except Exception:
            pass
        self.t_tekli.insert("1.0", "\n".join(lines))

    def _kapat(self):
        if self.calisiyor and not self.test_modu:
            if not messagebox.askyesno("Çıkış", "Dönüşüm sürüyor. Çıkılsın mı? (İşlenen dosya yarıda kalır.)"):
                return
        try:
            if self.aktif_surec and self.aktif_surec.poll() is None:
                self.aktif_surec.kill()
        except Exception:
            pass
        self.destroy()


def _dpi_farkinda():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def calistir():
    _dpi_farkinda()
    App().mainloop()
    return 0


def oz_test(giris, cikis, sonuc_json):
    """Otomatik arayuz testi: toplu donusturmeyi pencereden baslatir, bitince tekli donusturme yapar,
    pencere iceriklerini sonuc_json'a yazar ve kapanir."""
    app = App(test_modu=True)
    app.v_giris.set(giris)
    app.v_cikis.set(cikis)
    app._say()
    sonuc = dict(bulunan=app.l_bulunan.cget("text"))
    app.update()
    app._toplu_baslat()
    t0 = time.time()
    while app.calisiyor and time.time() - t0 < 3600:
        app.update()
        time.sleep(0.05)
    sonuc.update(ozet=app.l_ozet.cget("text"), ilerleme=app.l_ilerleme.cget("text"),
                 listeler={d: list(app.listeler[d].get(0, "end")) for d in app.listeler},
                 satirlar={app.tv.item(i, "text"): app.tv.item(i, "values")[0] for i in app.tv.get_children()},
                 progress=[float(app.pb.cget("value")), float(app.pb.cget("maximum"))])
    basarili = [s.dosya for s in app.listeler[BASARILI].kayit]
    tifs = [Path(p) for p in basarili] or [p for p in sorted(Path(giris).iterdir()) if p.suffix.lower() in (".tif", ".tiff")]
    if tifs:                                     # tekli sekmesi: toplu islemde basarili olan ilk dosya
        app.v_tif.set(str(tifs[0]))
        app.v_dxf.set(str(Path(cikis) / "tekli" / (tifs[0].stem + ".dxf")))
        app._tekli_baslat()
        t0 = time.time()
        while app.calisiyor and time.time() - t0 < 1800:
            app.update()
            time.sleep(0.05)
        sonuc.update(tekli=app.l_tekli.cget("text"), tekli_metin=app.t_tekli.get("1.0", "end")[:2000],
                     tekli_dosya=str(tifs[0]), tekli_durum=app.tekli_sonuc.durum if app.tekli_sonuc else None,
                     tekli_dxf_var=bool(app.tekli_sonuc and app.tekli_sonuc.dxf and Path(app.tekli_sonuc.dxf).exists()))
    Path(sonuc_json).write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    app._kapat()
    return 0
