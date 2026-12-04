# Paspas DXF — 72 DPI TIFF → kakma paspas DXF

Logolu kakma paspas tasarımlarını (72 DPI, RGB TIFF) referans CorelDRAW DXF'lerinden öğrenilen üretim standardında DXF'e dönüştürür. Makineden bağımsızdır (K7). Doğrulama kapsamı 9 referans dosyadır: 4, 5, 6, 7, 8, 10, 11, 12, 13.

---

## 1. Windows'ta kullanım (son kullanıcı)

Python ya da komut satırı gerekmez.

### Kurulum
1. `PaspasDXF-windows.zip` dosyasını indirin: GitHub deposunun **Releases** bölümündeki son sürüm ya da **Actions → windows-exe → PaspasDXF-windows**. Zip'i istediğiniz bir klasöre açın (ör. `C:\Programlar\PaspasDXF`).
2. Klasördeki **`PaspasDXF.exe`** dosyasına çift tıklayın. İsterseniz sağ tık → *Gönder → Masaüstü (kısayol oluştur)*.
3. İlk açılışta Windows SmartScreen "Windows bilgisayarınızı korudu" diyebilir, çünkü uygulama imzalı değil. *Ek bilgi → Yine de çalıştır* ile açın.

Uygulamanın kendisi referans dosyalarına ihtiyaç duymaz. Renk kataloğu, kurallar ve font exe'nin içindedir. Referans DXF'ler yalnız isteğe bağlı karşılaştırma için kullanılır.

### Toplu dönüştürme (*Toplu dönüştürme* sekmesi)
1. **TIFF klasörü → Klasör seç…** ile TIFF'lerin bulunduğu klasörü seçin. Klasördeki tüm `.tif` / `.tiff` dosyaları (büyük/küçük harf fark etmez) otomatik bulunur ve sayısı gösterilir. Alt klasörler için *Alt klasörleri de tara* işaretlenebilir.
2. **DXF çıktı klasörü** kendiliğinden `<TIFF klasörü>\DXF_cikti` olur; isterseniz değiştirin.
3. **Dönüştürmeyi başlat**.
   - Her dosya onaylı üretim kurallarıyla (K1–K19) ve **ayrı bir süreçte** işlenir. Bir dosya hata verse ya da çökse bile diğerleri işlenmeye devam eder.
   - Tabloda dosya bazında durum görünür: *Bekliyor → İşleniyor… → Başarılı / Hatalı / Onay bekliyor*. Süre ve açıklama da yazılır; ilerleme çubuğu "3 / 9" gibi gösterir.
   - Alttaki üç listede **Başarılı**, **Hatalı** ve **Onay bekleyen** dosyalar ayrı ayrı yer alır.
   - Tabloda ya da listede bir satıra çift tıklarsanız o dosyanın kalite raporu açılır.
4. İşlem bitince toplam dosya sayısı, başarılı, hatalı ve onay bekleyen sayıları gösterilir. *Toplu raporu aç* ve *Çıktı klasörünü aç* düğmeleri etkinleşir.
5. **Durdur:** İşlenmekte olan dosya bitince durur. O ana kadarki sonuçlar raporlanır.

**Çıktılar:**
```
<çıktı klasörü>\<orijinal ad>.dxf               DXF (yalnız üretilebilenler)
<çıktı klasörü>\raporlar\<orijinal ad>.rapor.html  dosya başına kalite kontrol raporu (+ .json)
<çıktı klasörü>\toplu_rapor.html                   özet: sayılar, dosya listesi, rapor bağlantıları (+ .json)
```

**Sınıflar:**

| Sınıf | Anlamı | DXF |
|---|---|---|
| Başarılı | Bütün engelleyici doğrulama kapılarından geçti. Uyarılar raporda yazar. Katalogda olmayan (Belirsiz) renk de buradadır: etikette renk kodu (ör. `#000688`) yazar, açıklamada "Renk adi" uyarısı çıkar. | Var |
| Onay bekliyor | Orta çizgi onayı (K2/K10) ya da `pending_decisions.yaml`'da karar bekleyen parça (K9, ör. 10 numaradaki DES). | Bekleyen parça varsa DXF üretilir, o parçalar hariç tutulur. Çizgi onayı gerekiyorsa DXF yok. |
| Hatalı | DPI eksik/yanlış, fiziksel ölçü tam mm değil, tasarım kenara değiyor, bozuk dosya vb. Hata kalite raporunda yazar. | Yok |

### Klasörleri birleştirme: sipariş başına tek DXF (04.12.2026)
*Toplu dönüştürme* sekmesinde **Klasörleri birleştir** işaretlenirse TIFF içeren her klasör (seçilen klasör ve alt klasörleri) bir sipariştir ve **tek DXF** olur. DXF'in adı klasörün adıdır.
- **Adet dosya adından okunur:** `mark_euro_2adet_160x240cm_zemin_siyah.tif` → 2, `zafer_air_3ad_...` → 3, `logo 2 adet.tif` → 2. Adet yazmıyorsa 1.
- Her TIFF tek dosya dönüşümündeki bütün kurallar ve kapılarla ayrı ayrı dönüştürülür; her birinin kalite raporu `raporlar\<klasör>\` altındadır. Biri bile DXF üretemezse (hatalı ya da onay bekliyor) o klasörün DXF'i üretilmez.
- Düzen, elle yapılmış örneklerdeki gibidir:
  - **Zemin:** Bir tasarımın kopyaları alt alta, ortak kenarla bitişik çizilir. Aynı zemin rengindeki farklı tasarımlar yan yana, tek "zemin ..." etiketiyle (aralık `siparis.tasarim_araligi_mm`, 520). Zemin rengi farklıysa ayrı blok ve ayrı etiket; bloklar alt alta.
  - **Renk grupları:** Bütün tasarım ve kopyalardaki aynı renk tek grup, tek etiket. Her kopya kendi yerleşimiyle bir blok olur; bloklar tek sırada, kısa kenarları boyunca dizilir (aralık `siparis.kopya_araligi_mm`, 20).
- Birleşik sayfa ayrıca denetlenir: zemin ve parça sayısı adetle tutuyor mu, dönüşüm yalnız öteleme mi, parça boşluğu, çakışma, çift kontur, kapalılık, dosya yapısı (zemin sayısı kadar sınır).

```
<çıktı klasörü>\<klasör adı>.dxf                       siparişin tek DXF'i
<çıktı klasörü>\raporlar\<klasör adı>.rapor.html        sipariş raporu: tasarımlar, adetler, gruplar, kapılar
<çıktı klasörü>\raporlar\<klasör adı>\<tif adı>.rapor.html  her tasarımın kalite raporu
```

### Tekli dönüştürme (*Tekli dönüştürme* sekmesi)
TIFF dosyasını seçin. DXF yolu kendiliğinden `...\DXF_cikti\<ad>.dxf` olur. İsteğe bağlı olarak referans DXF (karşılaştırma için) ve ayar dosyası seçebilirsiniz. **Dönüştür**'e basın; sonuç, 12 doğrulama kapısı ve grup özetleri pencerede görünür. *Kalite raporunu aç* ile ayrıntılı HTML rapor açılır.

### Ayar dosyası (isteğe bağlı)
K8 varsayılanlarını iş bazında değiştirmek için bir `.yaml` dosyası seçilebilir:
```yaml
etiket: {em_mm: 150, mesafe_mm: 200}
yerlesim: {grup_araligi_mm: 500}
vektor: {kenar_duzeltme: kapali}   # bulanık kaynakta kenar düzeltmeyi kapatır (varsayılan: otomatik)
```

### Komut satırı (isteğe bağlı, exe ile)
```
PaspasDXF.exe tasarim.tif cikti.dxf [--rapor r.html] [--json r.json] [--ayar a.yaml] [--referans ref.dxf]
PaspasDXF.exe --klasor C:\TIFFler [--cikis C:\DXF] [--alt-klasorler] [--birlestir] [--ayar a.yaml]
PaspasDXF.exe --siparis C:\TIFFler\siparis1 cikti.dxf [--rapor r.html] [--json r.json] [--ayar a.yaml]
```
**Çıkış kodları:**
- Tekli ve sipariş: 0 üretildi · 3 kapı kaldı / onay gerekli · 2 girdi ya da tasarım hatası · 1 beklenmeyen hata.
- Toplu: 0 hepsi başarılı · 5 hatalı ya da onay bekleyen dosya var · 2 klasör yok.

---

## 2. Exe'yi derleme ve temiz Windows testi (geliştirici)

**Yol A — GitHub Actions (önerilen, gerçek temiz Windows):** `main` dalına her gönderimde otomatik çalışır; testler geçerse exe zip'i **Releases**'e de konur.
- `.github/workflows/windows-exe.yml` her çalıştığında sıfırdan kurulan bir `windows-latest` makinesinde `PaspasDXF.exe`'yi derler.
- Ardından ikinci bir temiz makinede, Python'u PATH'ten çıkarıp `paketleme/temiz_windows_testi.ps1` ile şunları test eder:
  - toplu dönüştürme (örnek klasör: 3 başarılı — biri katalog dışı renkli —, 2 hatalı);
  - tekli dönüştürme;
  - pencereli arayüz öz-testi;
  - `refdata/` varsa 9 referans (beklenen: 8 başarılı, 10 numara onay bekliyor).
- Çıktı: *PaspasDXF-windows* adlı zip artifact.

**Yol B — Windows bilgisayarda:**
1. Python 3.12'yi (64 bit) yalnız derleme makinesine kurun.
2. `paketleme\build_windows.bat` çalıştırın. Çıktı: `dist\PaspasDXF\PaspasDXF.exe` ve `dist\PaspasDXF-windows.zip`.
3. Test: `powershell -ExecutionPolicy Bypass -File paketleme\temiz_windows_testi.ps1 -Exe dist\PaspasDXF\PaspasDXF.exe -Referanslar refdata`.

**Bağımlılıklar:** `requirements.txt` (sürümler sabit: numpy, opencv-python-headless, scikit-image, shapely, ezdxf, tifffile, imagecodecs, pyclipper, scipy, fonttools, PyYAML); derleme için ayrıca `requirements-build.txt` (PyInstaller). Arayüz tkinter kullanır; Python'un Windows dağıtımında hazır gelir.

**Referans dosyaları:**
- Testler `refdata/{n}.tif` ve `refdata/{n}.dxf` (n = 4, 5, 6, 7, 8, 10, 11, 12, 13) bekler. Bunlar şirket dosyası olduğu için pakette yoktur; testten önce bu klasöre koyun.
- Exe'nin çalışması için gerekmez.
- Örnek (sentetik) TIFF'ler: `ornekler/tiff/` (`ornekler/olustur.py` ile yeniden üretilir).

---

## 3. Kaynak koddan kullanım (Python)
```
pip install -r requirements.txt
python -m paspas_dxf                                  # pencereli uygulama
python -m paspas_dxf tasarim.tif cikti.dxf            # tekli
python -m paspas_dxf --klasor TIFF_klasoru            # toplu
```

## 4. Çıktı standardı (referanslardan)
- **Dosya:** AC1018, ANSI_1254, mm (INSUNITS 4), tek katman "Katman 1". Tüm nesneler ByLayer, yani siyah (K5).
- **Sınır:** TIFF ölçüsünden kenar payı çıkarılarak bulunur; kapalı LWPOLYLINE, kalınlık 20.
- **Ölçek:** tek ve orantılı `s`; tasarım ortalanır (K1). Döndürme yok (K3).
- **Geometri:** her kontur kapalı kübik Bezier SPLINE (kalınlık 9).
- **Kenar düzeltme (bulanık / büyütülmüş kaynak):**
  - Düşük çözünürlüklü bir logodan büyütülmüş TIFF'lerde kenarlar dalgalı olur. Program her sınırda renk geçiş bandının genişliğini ölçer: keskin kaynakta ~1–2 px, büyütülmüş kaynakta 3 px ve üstü.
  - Bulanık sınırlarda neredeyse düz kenarlar dümdüz çizgiye, yuvarlanmış köşeler keskin köşeye, eğriler az düğümlü pürüzsüz eğriye çevrilir. Yatay/dikeye çok yakın kenarlar tam yatay/dikey yapılır.
  - Güvenlik: düzeltilmiş kenar ham sınırdan fazla uzaklaşırsa ya da bölgeler birbirini keserse (ör. dar bir yarık kapanırsa) o kenar eski yöntemle çizilir.
  - Raporda "Kenar düzeltme" satırı ölçülen geçiş bandını ve düzeltilen sınır sayısını gösterir.
  - Kapatmak için ayar: `vektor: {kenar_duzeltme: kapali}`. Eşikler: `duzeltme_esik_px`, `duzeltme_goruntu_esik_px`, `duzeltme_alt_esik_px`, `duzeltme_eksen_derece`.
- **Dalgalı çizgi düzeltmesi (keskin kaynak, 04.12.2026):**
  - Kenar yumuşatmasız TIFF'te sınır piksel merdivenini izler; 72 DPI'da 0,35 mm'lik basamaklar kesimde dalga olarak görünür. Bu sınırlar da düzeltilir: merdiven 4 px'lik belirsizlik bandı sayılır (`vektor: {keskin_kenar_px: 4.0}`, 0: kapalı).
  - Harf gövdesi gibi uzun düz bölümler eğri içinde de dümdüz çizgi olur; kaynaktaki 1 px'lik kayma basamak bırakmaz. Eğriler az düğümlü pürüzsüz eğriye çevrilir; eğri toleransı sınırın ölçülen pürüzüne göredir (temiz kenarda standart 0,6 px, daire yuvarlak kalır).
  - Küçük şekiller (göz, nokta) boyutlarının 0,12 katından fazla yumuşatılmaz ve alanlarını %6'dan fazla değiştiremez. Ham sınırdan sapma en fazla 3 px; geçemeyen sınır daha az yumuşatmayla yeniden denenir, yine geçemezse eski yöntemle çizilir.
  - Referanslarda dalga (1 mm'de bir örneklenen konturda büküm/m) insan çizimine yaklaştı: 11'de 106 → 32 (insan 12), 8'de 237 → 18 (insan 49), ACİL DÖNER'de 182 → 33.
- **Küçük leke silme (04.12.2026):** alanı 5 mm²'den küçük leke ve delikler (ör. 1 mm'lik kırmızı nokta, zemindeki 1 mm'lik delik) kendiliğinden çevre renge katılır; parça olarak kesilmez. Referanslarda elle tutulan en küçük kontur 6,0 mm². Raporda "Temizlenen kırıntı / dikiş / küçük leke" satırı. Ayar: `renk: {kucuk_leke_sil_mm2: 5.0}` (0: kapalı).
- **Zemin:** zemine değen parçaların yuvalarıyla, sıfır ofsetle, çift kontur olmadan çizilir (K4).
- **Renk grupları:**
  - Kilitli katalogdan adlandırılır (`data/catalog.yaml`, K6/K11). Belirsiz renge ad uydurulmaz.
  - Katalog dışı renk (04.12.2026 kararı): DXF yine üretilir; o grubun etiketine katalog adı yerine renk kodu yazılır (ör. `#000688`, zeminde `zemin #...`). Raporda "Renk adi" uyarısı nedeni ve en yakın katalog rengini gösterir; malzemeyi kesimden önce kontrol edin. Eski davranış (onay bekliyor, DXF yok) için ayar: `katalog_eslesme: {belirsiz_renkte_uret: false}`.
  - Renk eşleşmesi (CIE Lab / CIEDE2000, 27.11.2026):
    - Baskın renkler tam RGB sayımıyla değil Lab yoğunluğuyla bulunur; gürültülü ya da JPEG'li kaynakta renk kaybolmaz.
    - Aynı katalog rengine giren tonlar (ör. `#FF0000` ve `#DE0000`) tek renk grubu olur; raporda "tek grup" notu çıkar. Farklı katalog renkleri asla birleşmez.
    - Tolerans renk başınadır: `catalog.yaml` içindeki `eslesme_toleransi` bloğu (yoksa otomatik: 0,8 × en yakın başka renge uzaklık, 10–12 dE arası).
    - Yakın renkler arasındaki kararsız bölge ayrıca hesaplanır: ikinci aday en az 5 dE uzak ve d1 ≤ 0,7 × d2 olmalı. Örneğin orta mavi koyu maviye doğru en fazla 2,6 dE, kırmızı turuncuya doğru en fazla 3,6 dE kabul edilir.
    - Kararsız ton (iki renk arasında ya da hiçbir rengin toleransında değil) zorla atanmaz: ayrı grup olur, etikette renk kodu yazar, neden raporda uyarı olarak çıkar.
    - Palete girmeyecek kadar küçük ama dolu, başka renkteki alanlar komşu renge katılır ve "belirsiz renk bölgesi" olarak raporlanır.
    - Ayarlar: `katalog_eslesme` (`kesin_dE`, `yuksek_dE`, `tolerans_ust_dE`, `tolerans_kat`, `ikinci_aday_fark_min`, `goreli_oran_max`) ve `renk: {belirsiz_bolge_min_px}`.
  - Yerleşim sıralıdır (K13–K19): harfler okuma sırasında; noktalar harfiyle; halka içi ve süsler tasarımdaki düzende. Önce alan, sonra kareye yakınlık. Yalnız öteleme; boşluk ≥ 1 mm. Eski serbest NFP nesting için ayar: `nesting: {mod: serbest}`.
  - Sıkı yerleşim (K20–K22):
    - K20: İ/Ö noktası ve Ş/Ç çengeli harfine dik yönde 1 mm'ye yaklaşır; harfin yanındaki nokta ("T.") yerinde kalır.
    - K21: Satırdaki kelimeler harf tabanına göre hizalanır; çengel kelimeyi yukarı kaldırmaz.
    - K22: Süs kümeleri (yaprak, sepet, kuyruklu çizgi; "4K" gibi büyük harf ikilileri) kademeli büzülmeyle merkezlerine doğru 1 mm'ye sıkışır. Yakın küçük parçalar (sepetin hız çizgileri, tekerlekleri) komşusuyla birlikte hareket eder; halka ve deliğindekiler sabit kalır.
    - Harf aralığı geniş yazı ("I S T A N B U L") tek kelime sayılır ve 1 mm aralıkla dizilir; büyük harflere nokta gibi bağlanmaz.
    - Kaydırma adım adımdır: ince konturlu bir harf başka harfin boşluğuna atlayamaz.
    - Ayarlar: `nesting: {sirali_isaret_yaklastir: false}` ya da `{sirali_kume_sikistir: false}` ile kapatılabilir.
  - Çizim blokları (K23 önerisi, 02.12.2026):
    - Başka renkteki parçalara değen ya da çok yakın duran (en fazla 10 mm ve küçük parçanın yarısı) parçalar aynı çizimin parçasıdır. Örnek: aşçı figürünün beyaz çizgileri ile kırmızı çember yayları, fular, havlu ve düğmeler.
    - En az 3 parçalı çizim, o renk grubunda tasarımdaki haliyle tek blok yerleşir; K22 büzülmesi uygulanmaz. İki parçalı bağlar (yazının dış çizgisi ile noktası) K22 ile sıkışmaya devam eder.
    - Yazı harfleri köprü olmaz: bant üzerindeki harfler bandı yakındaki başka bir şekle bağlamaz.
    - Çizimin içinde yan yana durduğu için yazı satırı sanılan parçalar (aşçının gövde çizgileri) çizime katılır.
    - Ayarlar: `nesting: {sirali_cizim_blogu: false}`, `sirali_renkler_arasi_mm`, `sirali_cizim_min_parca`.
  - Yazı ölçeği grubun en büyük parçasından değil yazı satırlarından hesaplanır: grupta büyük bir simge (çember) olsa da küçük satır ("Kebap Salonu") yazı sayılır; küçük harfler büyük harflerin noktası sanılmaz.
  - Gruplar tek sırada dizilir: alan azalan, 611 mm aralık, zemin merkezine hizalı.
  - Etiketler: küçük harf, em 170 mm, grubun 190 mm üstünde, kontur spline (Liberation Sans, OFL).
- **Bekleyen kararlar:** `data/pending_decisions.yaml` dosyasındaki parçalar onay gelene kadar üretilmez (K9; örneğin 10 numaradaki DES harfleri).

## 5. Testler
`python -m pytest tests -q` (referanslar `refdata/` altında olmalı).
- Adım 1–6: ölçüm, ölçek, renk, vektör, ince çizgi, topoloji.
- Adım 7: yerleşim. Adım 8: DXF yapısı. Adım 9: doğrulama kapıları ve rapor. Adım 10: uçtan uca regresyon.
- Adım 11: toplu dönüştürme (sınıflar, hata yalıtımı, ad koruma, raporlar, tekli kipin korunması).
- Adım 12: bulanık kaynakta kenar düzeltme. Adım 13: CIE Lab renk eşleşmesi. Adım 14: keskin kaynakta dalgalı çizgi düzeltmesi ve küçük leke silme. Adım 15: sipariş klasörü → tek DXF (adet).

Ayrıntılı durum, kararlar ve sapmalar `PROGRESS.md` dosyasında.
