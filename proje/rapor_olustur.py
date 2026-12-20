"""outputs/results.json ve outputs/ altındaki şekil/tablolardan proje raporunu (DOCX) üretir.
Önce `python analiz.py` çalıştırılmalıdır."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
R = json.load(open(OUT / "results.json", encoding="utf-8"))

AUTHOR = "Eren Gövdeli"
DOWNLOAD_DATE = "2026-12-14"  # verinin UCI'den indirildiği gün
REPORT_DATE = "20 Aralık 2026"

GUN = {"Monday": "Pazartesi", "Tuesday": "Salı", "Wednesday": "Çarşamba", "Thursday": "Perşembe",
       "Friday": "Cuma", "Saturday": "Cumartesi", "Sunday": "Pazar"}
AY = {1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan", 5: "Mayıs"}


def f(x, n=2):
    """Türkçe ondalık gösterim."""
    return f"{x:,.{n}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, n=1):
    return f"-%{f(abs(x), n)}" if x < 0 else f"%{f(x, n)}"


def degisim(x):
    """İyileşme yüzdesini yön belirterek yazar."""
    return f"{pct(abs(x))} iyileşti" if x >= 0 else f"{pct(abs(x))} kötüleşti"


def tarih(s):
    d = pd.Timestamp(s)
    return f"{d.day} {['', 'Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık'][d.month]} {d.year}"


doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)


def H(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return h


def P(text, bold_prefix=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(6)
    return p


def B(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def T(df, widths=None, size=8.5, header_fill=True):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(c))
        run.bold = True
        run.font.size = Pt(size)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def FIGURE(name, finding, meaning, width=16):
    doc.add_picture(str(FIG / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(finding, bold_prefix="Bulgu: ")
    P(meaning, bold_prefix="Operasyonel anlamı: ")


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# Kısa adlar
S = R["split"]
TM = R["test_metrics"]
N1 = R["test_naive1"]
N7 = R["test_naive7"]
R7 = R["test_roll7_ref"]
CONST = R["test_const_ref"]
CH = R["chosen"]
ts = R["target_stats"]
wk = R["weekday_vs_weekend"]
summ = pd.DataFrame(R["experiment_summary"])
base_name = "geçen haftanın aynı günü (lag_7)" if "lag_7" in R["baseline_choice"] else "önceki gün (lag_1)"
model_tr = {"HistGradientBoosting": "HistGradientBoostingRegressor", "Ridge": "Ridge", "ElasticNet": "ElasticNet",
            "RandomForest": "RandomForestRegressor"}
chosen_name = model_tr[CH["model"]]
set_tr = {"A_takvim_gecmis": "A (takvim + geçmiş tüketim)", "B_takvim_gecmis_hava": "B (A + önceki gün hava/aydınlatma)",
          "C_B_arti_ayni_gun_hava": "C (B + aynı gün gerçekleşen dış hava)"}
monthly_bias_kwh = TM["bias"] * 30
monthly_total = R["test_mean_actual"] * 30

# ---------------------------------------------------------------- Kapak
def centered(text, size, bold=False, color=None, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    return p


def add_page_field(paragraph):
    run = paragraph.add_run()
    for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


# Alt bilgi: kapakta yok, diğer sayfalarda ad + sayfa numarası
sec = doc.sections[0]
sec.different_first_page_header_footer = True
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run(f"{AUTHOR}  |  Akıllı Ofis Enerji Tahmini  |  Sayfa ")
fr.font.size = Pt(8.5)
add_page_field(fp)

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
for _ in range(5):
    doc.add_paragraph()
centered("AkademiQ", 13, color=RGBColor(0x55, 0x55, 0x55), space_after=30)
centered("Akıllı Ofis Enerji Planlama ve", 24, bold=True, color=NAVY, space_after=0)
centered("Tüketim Tahmin Sistemi", 24, bold=True, color=NAVY, space_after=14)
centered("Ertesi gün enerji tüketimi tahmini: proje raporu", 13, space_after=60)
centered("Hazırlayan", 11, color=RGBColor(0x55, 0x55, 0x55), space_after=2)
centered(AUTHOR, 18, bold=True, space_after=60)
centered("Veri seti: UCI Machine Learning Repository, Appliances Energy Prediction", 10, space_after=2)
centered("DOI: 10.24432/C5VC8G  ·  Lisans: CC BY 4.0", 10, space_after=40)
centered(REPORT_DATE, 11)
page_break()

# ---------------------------------------------------------------- 1
H("1. Yönetici özeti")
P(f"Bu çalışmada 10 dakikalık enerji ölçümleri günlük toplama çevrildi ve ertesi günün tüketimi tahmin edildi. "
  f"Ölçüm kapsamı %95'in altında kalan 2 gün (ilk ve son gün) çıkarıldıktan sonra {R['n_valid_days']} geçerli gün kaldı "
  f"({tarih(R['valid_first'])} - {tarih(R['valid_last'])}). Gecikmeli özellikler için ilk 7 gün düşünce modelleme tablosu "
  f"{R['n_model_rows']} gün oldu. Günlük tüketim ortalaması {f(ts['mean'])} kWh, medyanı {f(ts['50%'])} kWh, "
  f"aralığı {f(ts['min'])}-{f(ts['max'])} kWh'dir.")
P("Ana sonuçlar:")
B([
    ("Geçmiş tüketimin sinyali zayıf. ", f"Önceki günün tüketimi ile ertesi gün arasındaki korelasyon {f(R['corr_lag1'])}, "
     f"bir hafta önceki gün ile {f(R['corr_lag7'])}. Tüketim günden güne büyük ölçüde düzensiz değişiyor."),
    ("Seçilen model: ", f"{chosen_name}, {set_tr[CH['set']]} özellikleriyle. Seçim, test verisine bakılmadan, "
     f"doğrulama ve zaman serisi çapraz doğrulama sonuçlarına göre yapıldı."),
    ("Final test (20 gün): ", f"MAE {f(TM['MAE'])} kWh, RMSE {f(TM['RMSE'])} kWh, WAPE {pct(TM['WAPE'] * 100)}. "
     f"Operasyonel baseline olan {base_name} yöntemine göre MAE {degisim(R['test_improve_vs_baseline_mae_%'])}, "
     f"RMSE {degisim(R['test_improve_vs_baseline_rmse_%'])}."),
    ("Yüksek tüketim günleri sistematik olarak düşük tahmin ediliyor. ",
     f"Doğrulama ve testteki {R['valtest_high_n']} yüksek tüketim gününün tamamında tahmin gerçeğin altında kaldı; "
     f"ortalama hata {f(R['valtest_high_bias'])} kWh."),
    ("Hava ve aydınlatma ölçümleri ", "önceki günden alındığında doğruluğu artırmadı. Aynı günün gerçekleşen hava değerleri "
     "doğrusal modelde sınırlı bir iyileşme sağladı, ancak bu bilgi tahmin anında ancak hava tahmini olarak elde edilebilir."),
])
P(f"Sonuç olarak model, gün bazında kesin bir sayı vermekten çok ortalama seviyeyi ve olası aralığı göstermek için uygundur. "
  f"Haftalık ve aylık bütçe için kullanılabilir (testte ortalama sapma günde {f(TM['bias'])} kWh, 30 güne yayıldığında yaklaşık "
  f"{f(monthly_bias_kwh, 0)} kWh, yani aylık tüketimin yaklaşık {pct(abs(monthly_bias_kwh) / monthly_total * 100, 0)}'ü). "
  f"Yoğun tüketim günlerini önceden yakalamak için tek başına yeterli değildir.")

# ---------------------------------------------------------------- 2
H("2. İş problemi, kullanıcı ve karar bağlamı")
P("Kullanıcı, binanın enerji operasyon ekibi ve tesis yöneticisidir. Ekip, ertesi günün elektrik tüketimini önceden görmek "
  "ister. Böylece enerji bütçesini, klima ve aydınlatma planını ve yoğun günlere hazırlığı daha iyi yönetebilir.")
B([
    ("Karar: ", "Ertesi gün için hazırlık seviyesi (normal gün / yoğun gün hazırlığı) ve bütçe takibi."),
    ("Tahmin zamanı: ", "D gününün tahmini, D-1 günü bittikten sonra (gece yarısı) üretilir. D gününe ait hiçbir ölçüm kullanılmaz."),
    ("Çıktı: ", "Günlük toplam enerji (kWh) için nokta tahmini ve %80 aralık."),
    ("Kapsam dışı: ", "Sistem ekipmanı otomatik kontrol etmez, mali karar vermez. Tahmin, yöneticinin kararını destekleyen bir bilgidir."),
])
P("Önemli not: Veri seti bir ofis binasından değil, Belçika'da bulunan düşük enerjili bir evden toplanmıştır. "
  "Ödevin senaryosu ofis olsa da bulgular bu evin kullanım düzenini yansıtır. Ofiste hafta içi/hafta sonu farkı çok daha "
  "belirgin olacağı için sonuçlar doğrudan bir ofise taşınmamalıdır.", italic=True)

# ---------------------------------------------------------------- 3
H("3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi")
B([
    ("Kaynak: ", "UCI Machine Learning Repository, Appliances Energy Prediction. https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"),
    ("DOI: ", "10.24432/C5VC8G"),
    ("Atıf: ", "Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. "
     "İlgili makale: Candanedo, L. M., Feldheim, V., Deramaix, D. (2017). Data driven prediction models of energy use of "
     "appliances in a low-energy house. Energy and Buildings, 140, 81-97."),
    ("Lisans: ", "Creative Commons Attribution 4.0 International (CC BY 4.0). Atıf verilerek kullanılabilir."),
    ("İndirme: ", f"{tarih(DOWNLOAD_DATE)}, dosya appliances+energy+prediction.zip; içinden çıkan "
     f"energydata_complete.csv kullanıldı (SHA-256: 2820bf71...52a25d)."),
    ("Zaman aralığı: ", f"{R['first_ts']} - {R['last_ts']}, 10 dakikada bir, {R['raw_shape'][0]:,} satır, {R['raw_shape'][1]} kolon.".replace(",", ".")),
])
P("Veri sözleşmesi (bu çalışmanın beklediği yapı):", bold_prefix=None)
contract = pd.DataFrame([
    ["date", "zaman damgası", "YYYY-MM-DD HH:MM:SS", "10 dk adım, tekrar yok"],
    ["Appliances", "tam sayı", "Wh / 10 dk", "> 0; hedefin kaynağı"],
    ["lights", "tam sayı", "Wh / 10 dk", ">= 0"],
    ["T1-T5, T7-T9", "ondalık", "°C", "iç ortam sıcaklıkları, 10-35 arası beklenir"],
    ["T6, RH_6", "ondalık", "°C, %", "binanın dışı (kuzey cephe)"],
    ["RH_1-RH_9", "ondalık", "%", "0-100"],
    ["T_out, RH_out, Tdewpoint", "ondalık", "°C, %, °C", "Chièvres hava istasyonu"],
    ["Press_mm_hg, Windspeed, Visibility", "ondalık", "mm Hg, m/s, km", "hava istasyonu"],
    ["rv1, rv2", "ondalık", "-", "rastgele değişken; kullanılmadı"],
], columns=["Kolon", "Tip", "Birim", "Kural / not"])
T(contract, widths=[4.2, 2.2, 3.2, 6.8])
P("Veride çalışan sayısı, doluluk oranı, gelir ya da cihaz çalışma süresi gibi bilgiler yoktur ve eklenmemiştir. "
  "Kaynak makaleye göre dış hava değerleri yakındaki havaalanının saatlik ölçümlerinden 10 dakikaya enterpole edilmiştir.")

# ---------------------------------------------------------------- 4
H("4. Veri kalite raporu")
qrows = [
    ["Boyut", f"{R['raw_shape'][0]} satır x {R['raw_shape'][1]} kolon"],
    ["Veri tipleri", "date: metin -> datetime; Appliances, lights: int64; diğer 26 kolon: float64"],
    ["En erken / en geç zaman", f"{R['first_ts']} / {R['last_ts']}"],
    ["Yinelenen zaman damgası", str(R["dup_timestamps"])],
    ["Yinelenen satır", str(R["dup_rows"])],
    ["10 dakikadan farklı adım", str(R["irregular_steps"])],
    ["Eksik değer (tüm kolonlar)", str(R["missing_total"])],
    ["Appliances <= 0", str(R["appliances_nonpositive"])],
    ["Appliances 10'un katı değil", str(R["appliances_not_multiple_of_10"])],
    ["Appliances en yüksek", f"{R['appliances_stats']['max']:.0f} Wh / 10 dk (ortalama {f(R['appliances_max_kw'])} kW güç)"],
    ["Appliances %99,9 üstü", f"{R['appliances_above_p999']} ölçüm (> {R['appliances_p999']:.0f} Wh)"],
    ["Nem 0-100 dışı", str(R["rh_out_of_0_100"])],
    ["Çiy noktası > dış sıcaklık", str(R["dewpoint_above_temp"])],
    ["lights = 0 oranı", pct(R["lights_zero_share"] * 100)],
    ["rv1 = rv2", "Evet, iki kolon birebir aynı" if R["rv1_equals_rv2"] else "Hayır"],
]
T(pd.DataFrame(qrows, columns=["Kontrol", "Sonuç"]), widths=[5.5, 11])
P("Yorum: Veride eksik değer, tekrar ya da zaman boşluğu yoktur. Appliances ölçümü 10 Wh çözünürlüklüdür ve hiç sıfır ya da "
  f"negatif değer içermez. En yüksek değer olan {R['appliances_stats']['max']:.0f} Wh / 10 dk, yaklaşık {f(R['appliances_max_kw'])} kW "
  "ortalama güce karşılık gelir; fırın, çamaşır makinesi ve ısıtıcı aynı anda çalışan bir ev için fiziksel olarak mümkündür. "
  "Bu yüzden yüksek değerler hata kabul edilip silinmedi, gerçek tüketim zirvesi olarak bırakıldı.")
rg = R["ranges"]
in_min = min(rg[c][0] for c in ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"])
in_max = max(rg[c][1] for c in ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"])
P(f"Sıcaklık ve nem aralıkları: İç ortam sıcaklıkları {f(in_min, 1)}-{f(in_max, 1)} °C, dış hava (T_out) {f(rg['T_out'][0], 1)}-"
  f"{f(rg['T_out'][1], 1)} °C, bina dışı sensör T6 {f(rg['T6'][0], 1)}-{f(rg['T6'][1], 1)} °C aralığındadır. İç nem %{f(rg['RH_2'][0], 0)}-"
  f"%{f(rg['RH_5'][1], 0)}, dış nem %{f(rg['RH_out'][0], 0)}-%{f(rg['RH_out'][1], 0)}. RH_5 (banyo) %96'ya kadar çıkıyor; bu duş "
  "kullanımıyla uyumludur. RH_6'nın %1'e inmesi şüphelidir, ancak bu kolon modelde kullanılmadı.")
P("Eksik değerlerin zaman bazında dağılımı: Hiç eksik değer olmadığı için zamana göre dağılım da boştur. Asıl kapsama sorunu, "
  "veri setinin ilk ve son gününün yarım olmasıdır (Bölüm 5).")

# ---------------------------------------------------------------- 5
H("5. Günlük toplulaştırma ve birim dönüşümü")
P("Appliances kolonu, her 10 dakikalık aralıkta cihazların harcadığı enerjiyi Wh cinsinden verir. Günlük hedef şöyle hesaplandı:")
P("daily_energy_kwh = (gün içindeki tüm Appliances değerlerinin toplamı, Wh) / 1000", italic=True)
P("Örnek: Tam bir günde 144 ölçüm vardır. Ortalama ölçüm 97,7 Wh ise günlük toplam 144 x 97,7 = 14.069 Wh = 14,07 kWh olur. "
  "Kod içinde günlük toplamların genel toplamı ile ham verinin toplamı karşılaştırıldı ve birebir aynı çıktı (assert).")
P(f"Ölçüm kapsaması = günlük ölçüm sayısı / 144. {R['n_calendar_days']} takvim gününün "
  f"{R['n_valid_days']}'ında kapsama %100'dür. Kapsaması düşük iki gün:")
pdays = pd.DataFrame([[tarih(p["date"]), p["n_obs"], pct(p["coverage"] * 100), f(p["kwh_observed"]),
                       f(R["partial_scaled_kwh"][p["date"]])] for p in R["partial_days"]],
                     columns=["Gün", "Ölçüm", "Kapsama", "Gözlenen kWh", "144'e ölçeklenmiş kWh"])
T(pdays)
P("Karar: Bu iki gün tablodan çıkarıldı; sıfırla doldurulmadı, ölçeklenmedi. Gerekçe: 11 Ocak sadece 17:00'den sonrasını, "
  "27 Mayıs ise 18:00'e kadarını içeriyor. Tüketimin akşam saatlerinde yoğunlaştığı (Şekil 6) düşünülürse basit oranlama "
  "yanıltıcı olur. Etkisi: Veri bir gün baştan, bir gün sondan kısaldı; kalan günler kesintisiz ardışıktır "
  f"({'kontrol edildi' if R['valid_contiguous'] else 'ardışık DEĞİL'}), bu yüzden gecikmeli özelliklerde boşluk oluşmadı. "
  f"Geçerli gün sayısı {R['n_valid_days']}, 90 gün şartının üzerindedir.")
P(f"Günlük tabloda hedefin yanında aydınlatma (lights_kwh = lights toplamı / 1000), dış sıcaklığın ortalama/min/maks/aralığı, "
  "iç ortam ortalama sıcaklığı (T1-T5, T7-T9 ortalaması; T6 bina dışında olduğu için hariç), nem ortalama ve standart sapmaları, "
  "rüzgâr, basınç, görüş ve çiy noktası ortalamaları yer alır.")

# ---------------------------------------------------------------- 6
H("6. Keşifsel analiz ve iş bulguları")
qd = R["target_quartiles"]
P(f"Günlük hedefin özeti: ortalama {f(ts['mean'])}, standart sapma {f(ts['std'])}, Ç1 {f(qd['0.25'])}, medyan {f(qd['0.5'])}, "
  f"Ç3 {f(qd['0.75'])} kWh. Çarpıklık {f(R['target_skew'])} (sağa çarpık). IQR kuralına göre üst sınır "
  f"{f(R['outlier_fences'][1])} kWh; bu sınırı aşan {len(R['outlier_days'])} gün var: "
  + ", ".join(f"{tarih(o['date'])} {GUN[o['weekday']]} ({f(o['kwh'])} kWh)" for o in R["outlier_days"]) +
  ". Bu günler ölçüm hatası değil, gerçek yüksek kullanım günleri olarak tutuldu.")

FIGURE("fig01_zaman_serisi.png",
       "Günlük tüketim 5,4 ile 27,2 kWh arasında sıçrıyor. 7 günlük ortalama yaklaşık 10,5-17 kWh bandında kalıyor; dört buçuk ay boyunca "
       "belirgin bir yükselen ya da düşen trend yok. Tatil günleri diğer günlerden belirgin biçimde farklı değil.",
       "Uzun vadeli seviye istikrarlı olduğu için aylık bütçe tahmini güvenilir yapılabilir. Ancak tek tek günler çok oynak; "
       "günlük plan nokta tahmine değil aralığa dayanmalı.")
FIGURE("fig02_hedef_dagilimi.png",
       f"Dağılım sağa çarpık. Günlerin yarısı {f(qd['0.25'])}-{f(qd['0.75'])} kWh aralığında; birkaç gün 24 kWh'nin üzerine çıkıyor.",
       "Normal bir gün için 11-16 kWh beklemek makul. 20 kWh üzeri günler seyrek ama gerçek; bu günler bütçede ayrı bir pay "
       "olarak düşünülmeli.", width=15)
FIGURE("fig03_olcum_kapsamasi.png",
       "Yalnızca ilk ve son gün eksik; aradaki tüm günlerde 144 ölçümün tamamı var.",
       "Canlı kullanımda kapsama %95'in altına düşen bir gün olursa o günün toplamı ve ertesi günün tahmini yayınlanmamalı.")
dt = pd.DataFrame(R["dow_table"])
dt["count"] = dt["count"].astype(int)
dt = dt.rename(columns={"gun": "Gün", "count": "Gün sayısı", "mean": "Ortalama", "median": "Medyan", "std": "Std"})
for c in ["Ortalama", "Medyan", "Std"]:
    dt[c] = dt[c].map(lambda v: f(v))
FIGURE("fig04_haftanin_gunleri.png",
       f"Pazartesi ({f(R['dow_table'][0]['mean'])} kWh) ve Cumartesi ({f(R['dow_table'][5]['mean'])} kWh) ortalamaları en yüksek; "
       f"Salı-Perşembe 12,5-13 kWh civarında. Hafta içi ortalaması {f(wk['hafta_ici']['mean'])}, hafta sonu "
       f"{f(wk['hafta_sonu']['mean'])} kWh. Fark küçük ve dağılımlar büyük ölçüde örtüşüyor; Cuma ve Pazartesi'nin yayılımı en geniş.",
       "Bu bir ev olduğu için hafta sonu tüketimi düşmüyor. Pazartesi ve Cuma günleri yüksek tüketim riski daha yüksek; "
       "bu günlerde tahmin aralığının üst ucu dikkate alınmalı.", width=13)
T(dt, size=8)
P(f"Hafta içi / hafta sonu karşılaştırması: hafta içi {int(wk['hafta_ici']['count'])} gün, ortalama {f(wk['hafta_ici']['mean'])}, "
  f"medyan {f(wk['hafta_ici']['median'])} kWh; hafta sonu {int(wk['hafta_sonu']['count'])} gün, ortalama {f(wk['hafta_sonu']['mean'])}, "
  f"medyan {f(wk['hafta_sonu']['median'])} kWh. Resmi tatil günlerinin ortalaması {f(R['holiday_mean'])} kWh ile genel ortalamaya yakındır.")
P("Ay bazında ortalamalar: " + ", ".join(f"{AY[int(k)]} {f(v['mean'])} kWh" for k, v in R["month_table"].items()) +
  ". Aylar arasında anlamlı bir fark görülmüyor.")
sc = R["same_day_corr"]
FIGURE("fig05_hava_tuketim.png",
       f"Aynı günün dış sıcaklığı (ρ = {f(sc['t_out_mean'])}) ve nemi (ρ = {f(sc['rh_out_mean'])}) ile tüketim arasında neredeyse ilişki yok. "
       f"Aydınlatma ile orta düzeyde pozitif ilişki var (ρ = {f(sc['lights_kwh'])}).",
       "Aydınlatma evde birinin olduğunu gösteren dolaylı bir işaret gibi davranıyor: ışık çok yanan günlerde cihaz tüketimi de "
       "yüksek. Ancak bu bilgi gün bitmeden bilinmez. Bu veri ve dönem kapsamında dış hava, günlük cihaz tüketimini açıklamada zayıf kalıyor.")
FIGURE("fig06_saatlik_profil.png",
       f"Tüketim gece 01-05 arası saatte yaklaşık {f(R['night_mean_wh_per_h'], 0)} Wh seviyesinde. Akşam 17-20 arası ortalama "
       f"{f(R['evening_mean_wh_per_h'], 0)} Wh'ye çıkıyor, zirve saat {R['peak_hour_weekday']}:00. Hafta sonu gün ortasında da yüksek.",
       "Günlük toplamı belirleyen asıl dönem akşam saatleri. Yoğun gün hazırlığı yapılacaksa akşam saatlerine odaklanılmalı; "
       "ayrıca eksik veri kontrolü akşam saatlerini mutlaka kapsamalı.", width=13)

H("İş soruları 1 ve 2", level=2)
P(f"Tüketim ne zaman ve hangi koşullarda yükseliyor? Yükselişler en çok Pazartesi, Cuma ve Cumartesi günlerinde ve akşam "
  f"saatlerinde görülüyor. Aydınlatmanın yüksek olduğu günlerle birlikte hareket ediyor. Sıcaklık, nem veya ay ile tutarlı bir "
  f"ilişki bulunmadı. En yüksek dört günün üçü Cuma, biri Pazartesi.", bold_prefix="1. ")
P(f"Geçmiş gün tüketimi ne kadar güçlü bir sinyal? Zayıf. Önceki günle Pearson korelasyonu {f(R['corr_lag1'])}, bir hafta öncesiyle "
  f"{f(R['corr_lag7'])}, son 7 gün ortalamasıyla {f(R['corr_roll7'])} (Şekil 8). Son 7 günün ortalaması ile ilişkinin hafif negatif "
  "olması, yoğun bir haftanın ardından tüketimin normale döndüğünü gösteriyor. Geçmiş tüketim, ertesi günün kesin seviyesini değil, "
  "ortalama seviyeyi ve oynaklığı anlatıyor.", bold_prefix="2. ")
FIGURE("fig08_gecikme_iliskisi.png",
       "Noktalar köşegen etrafında toplanmıyor, geniş bir bulut oluşturuyor. Dünün yüksek olması bugünün de yüksek olacağı anlamına gelmiyor.",
       "\"Dün çok harcadık, bugün de harcarız\" varsayımı bu veride geçerli değil. Basit kopyalama yöntemi zirveleri bir gün "
       "geç tekrarlayarak büyük hatalar üretir.", width=14)

# ---------------------------------------------------------------- 7
H("7. Özellik mühendisliği")
P("Tahmin, D-1 günü bittiğinde yapılıyor. Bu nedenle tüm geçmiş tüketim özellikleri önce shift(1) ile bir gün kaydırıldı, "
  "pencere hesapları bu kaydırılmış seri üzerinde yapıldı. Hava ve aydınlatma özellikleri D-1 gününden alındı (prev_ önekli). "
  "shift(-1) gibi geleceği geçmişe taşıyan hiçbir işlem kullanılmadı.")
fd = pd.DataFrame([
    ["dow", "date", "haftanın günü (0=Pzt)", "kategori", "Evet (takvim)"],
    ["is_weekend", "date", "dow >= 5", "0/1", "Evet"],
    ["month", "date", "ay numarası", "1-5", "Evet"],
    ["is_holiday", "date + Belçika 2016 tatil listesi", "tarih listede mi", "0/1", "Evet (önceden bilinir)"],
    ["is_off_day", "is_weekend, is_holiday", "ikisinden biri 1 ise 1", "0/1", "Evet"],
    ["lag_1", "daily_energy_kwh", "y(D-1)", "kWh", "Evet"],
    ["lag_7", "daily_energy_kwh", "y(D-7)", "kWh", "Evet"],
    ["roll3_mean", "daily_energy_kwh", "ort(y(D-3..D-1))", "kWh", "Evet"],
    ["roll7_mean", "daily_energy_kwh", "ort(y(D-7..D-1))", "kWh", "Evet"],
    ["roll7_std", "daily_energy_kwh", "std(y(D-7..D-1))", "kWh", "Evet"],
    ["roll7_max", "daily_energy_kwh", "maks(y(D-7..D-1))", "kWh", "Evet"],
    ["prev_t_out_mean/min/max/range", "T_out", "D-1 günlük ort/min/maks/maks-min", "°C", "Evet"],
    ["prev_rh_out_mean, prev_rh_out_std", "RH_out", "D-1 ort, std", "%", "Evet"],
    ["prev_rh_in_mean, prev_rh_in_std", "RH_1-5,7-9", "D-1 iç nem ort, std", "%", "Evet"],
    ["prev_t_in_mean", "T1-5, T7-9", "D-1 iç sıcaklık ort.", "°C", "Evet"],
    ["prev_t_in_out_diff", "T_in, T_out", "D-1 iç ort - dış ort", "°C", "Evet"],
    ["prev_lights_kwh", "lights", "D-1 toplam / 1000", "kWh", "Evet"],
    ["prev_hdd18", "T_out", "D-1 ort(max(0, 18 - T_out))", "°C·gün", "Evet"],
    ["prev_wind_mean, prev_dewpoint_mean", "Windspeed, Tdewpoint", "D-1 ortalama", "m/s, °C", "Evet"],
    ["oracle_t_out_*, oracle_rh_out_mean, oracle_hdd18, oracle_wind_mean", "T_out, RH_out, Windspeed",
     "D gününün kendi değerleri", "°C, %, m/s", "HAYIR: yalnızca deney (hava tahmini vekili)"],
], columns=["Özellik", "Kaynak kolon", "Formül", "Birim", "Tahmin anında mevcut mu?"])
T(fd, widths=[4.3, 3.3, 4.2, 1.7, 3.2], size=7.5)
P("Fiziksel gerekçeli türetilmiş değişkenler:", bold_prefix=None)
B([
    ("Isıtma derece değeri (hdd18): ", "Dış sıcaklık 18 °C'nin altına indikçe binanın ısı kaybı artar. Her 10 dakika için "
     "max(0, 18 - T_out) hesaplanıp gün içinde ortalaması alındı. Isıtma ihtiyacının basit bir ölçüsüdür."),
    ("İç-dış sıcaklık farkı (t_in_out_diff): ", "Duvarlardan geçen ısı akışı bu farkla orantılıdır. Fark büyüdükçe ısıtma yükü artar."),
])
P(f"Sızıntı kontrolü: Her tarih için geçmiş özellikler, yalnızca o tarihten önceki günlerin hedef değerleri kullanılarak "
  f"ikinci kez, bağımsız bir döngüyle hesaplandı ve tablodaki değerlerle karşılaştırıldı. {R['leak_check_features']} gecikmeli "
  f"özellik x {R['n_model_rows']} gün için uyuşmazlık sayısı {R['leak_check_mismatches']}. Ayrıca herhangi bir özelliğin hedefle "
  f"mutlak korelasyonu en fazla {f(R['max_abs_corr_any_feature'])}; hedefi \"kopyalayan\" şüpheli bir özellik yok. "
  f"Gecikmeler nedeniyle ilk {R['n_dropped_for_lags']} gün düştü; modelleme tablosu {R['n_model_rows']} gün "
  f"({tarih(R['model_first'])} - {tarih(R['model_last'])}).")
FIGURE("fig07_korelasyon.png",
       "Hedefle en güçlü ilişkiler bile ±0,2 civarında. Geçmiş tüketim özellikleri kendi aralarında güçlü ilişkili (roll3, roll7 ortalamaları).",
       "Tek bir değişken tüketimi açıklamıyor. Birbirine çok benzeyen özellikler için düzenlileştirilmiş (Ridge) ya da sığ ağaç modeller tercih edilmeli.",
       width=13)

# ---------------------------------------------------------------- 8
H("8. Zaman bazlı doğrulama tasarımı")
sp = pd.DataFrame([[k_tr, v["n"], pct(v["share"] * 100), tarih(v["start"]), tarih(v["end"]), f(v["mean_kwh"]), v["off_days"]]
                   for k_tr, v in zip(["Eğitim", "Doğrulama", "Final test"], [S["train"], S["val"], S["test"]])],
                  columns=["Bölüm", "Gün", "Pay", "Başlangıç", "Bitiş", "Ort. kWh", "Hafta sonu/tatil"])
T(sp)
B([
    "Bölme kronolojiktir; dönemler çakışmaz (kod içinde assert ile kontrol edildi). Rastgele bölme kullanılmadı.",
    "Hiperparametre araması: her aday eğitim döneminde fit edildi, doğrulama döneminde ölçüldü.",
    "Doğrulama dönemi yalnızca 21 gün olduğundan, ek kontrol olarak eğitim + doğrulama dönemi üzerinde genişleyen pencereli "
    "TimeSeriesSplit (5 katman, her katman 8 gün) uygulandı. Model seçimi bu iki sonucun ortalamasıyla yapıldı.",
    f"Yüksek / düşük tüketim eşikleri yalnızca eğitim döneminden belirlendi: yüksek gün >= {f(R['high_threshold'])} kWh (Ç3), "
    f"düşük gün <= {f(R['low_threshold'])} kWh (Ç1).",
    "Ön işleme (eksik değer doldurma: medyan, ölçekleme: StandardScaler, haftanın günü için one-hot) scikit-learn Pipeline içinde "
    "yapıldı; her fit çağrısında yalnızca o anki eğitim verisinden öğrenildi.",
    "Seçimden sonra model aynı ayarlarla eğitim + doğrulama dönemine yeniden fit edildi ve test seti yalnızca bir kez tahmin edildi.",
])

# ---------------------------------------------------------------- 9
H("9. Baseline ve model karşılaştırması")
P("Kurulan modeller ve özellik setleri:")
B([
    ("Naif baseline'lar: ", "önceki günün değeri (lag_1) ve geçen haftanın aynı günü (lag_7). Doğrulamada daha iyi olan "
     f"{base_name} operasyonel baseline olarak seçildi (doğrulama MAE {f(R['baseline_val_mae'])} kWh)."),
    ("Ridge ve ElasticNet: ", "alpha (ve ElasticNet için l1_ratio) aranarak düzenlileştirilmiş doğrusal modeller."),
    ("HistGradientBoostingRegressor ve RandomForestRegressor: ", "sığ ağaçlarla doğrusal olmayan ilişkiler."),
    ("Özellik setleri: ", "A = takvim + geçmiş tüketim; B = A + önceki gün hava/aydınlatma; C = B + aynı günün gerçekleşen dış havası "
     "(yalnızca \"iyi bir hava tahmini olsaydı\" sorusu için)."),
])
P(f"Arama alanları bilerek küçük tutuldu (toplam {R['n_experiments']} deney). Gerekçe: eğitim döneminde yalnızca {S['train']['n']} gün var. "
  "Ridge için alpha 0,3-100 arası 6 değer; ElasticNet için 3 alpha x 3 l1_ratio; HistGradientBoosting için öğrenme oranı (0,03 / 0,1), "
  "derinlik (2 / 3) ve yaprak başına en az gün (5 / 10); RandomForest için derinlik (3 / 6) ve yaprak büyüklüğü (3 / 6). Az veride derin "
  "ağaçlar ezber yapacağı için derinlik 2-6 ile sınırlandı. Ridge'de en iyi alpha değerlerinin büyük çıkması (A setinde 100), modelin katsayıları "
  "sıfıra yakın tutmayı, yani ortalamaya yakın tahmin vermeyi tercih ettiğini gösteriyor. Bu da sinyalin zayıf olduğunu doğruluyor.")
st_ = summ.copy()
st_["Model"] = st_["model"].map(lambda m: model_tr.get(m, m))
st_["Set"] = st_["ozellik_seti"].map(lambda s: s.split("_")[0] if s != "-" else "-")
tbl = pd.DataFrame({
    "Model": st_["Model"], "Set": st_["Set"],
    "Hiperparametre": st_["en_iyi_hiperparametre"].str.replace('"', "").str.replace("learning_rate", "lr")
    .str.replace("min_samples_leaf", "msl").str.replace("max_depth", "md").str.replace("l2_regularization", "l2")
    .str.replace("n_estimators", "n").str.replace("max_features", "mf").str.replace("max_iter", "it"),
    "Süre (s)": st_["egitim_suresi_s"].map(lambda v: f(v, 3)),
    "Val MAE": st_["val_MAE"].map(f), "Val RMSE": st_["val_RMSE"].map(f), "Val WAPE": st_["val_WAPE_%"].map(lambda v: pct(v)),
    "Yüksek gün MAE": st_["val_MAE_yuksek"].map(f), "TSCV MAE": st_["tscv_MAE"].map(f),
    "Baseline'a göre": st_["val_iyilesme_%"].map(lambda v: pct(v)),
})
P("Deney tablosu (her model / özellik seti için doğrulamada en iyi ayar; tüm denemeler outputs/tables/deney_tablosu_tum.csv dosyasında):")
T(tbl, size=7, widths=[3.2, 0.8, 4.4, 1.2, 1.2, 1.2, 1.3, 1.4, 1.2, 1.4])
FIGURE("fig12_model_karsilastirma.png",
       "C setindeki doğrusal modeller tek doğrulama döneminde en iyi görünüyor, ama zaman serisi çapraz doğrulamada (turuncu) bu fark "
       "büyük ölçüde kayboluyor. Üretimde kullanılabilen setler (A, B) içinde HistGradientBoosting-A her iki ölçütte de önde. "
       "Naif yöntemler TSCV'de belirgin biçimde daha kötü (3,8-4,0 kWh).",
       "Modeller arasındaki farklar küçük (0,1-0,3 kWh). Tek bir 21 günlük dönemle karar vermek yanıltıcı olabilirdi; "
       "bu yüzden iki ölçütün ortalaması kullanıldı.", width=14)
cr = pd.DataFrame(R["candidate_ranking"])
P(f"Seçim kuralı (test öncesinde belirlendi): {R['selection_rule']}. Sıralamada ilk aday "
  f"{model_tr[R['selection_top']['model']]} ({R['selection_top']['set'].split('_')[0]}) skor {f(R['selection_top']['skor'], 3)}; "
  f"en iyi doğrusal model {R['selection_best_linear']['model']} ({R['selection_best_linear']['set'].split('_')[0]}) skor "
  f"{f(R['selection_best_linear']['skor'], 3)}. Doğrusal model %3 sınırının dışında kaldığı için "
  f"{chosen_name} seçildi. Ayarları: " + ", ".join(f"{k}={v}" for k, v in CH["params"].items()) + ".")
P("Açıklanabilirlik ve kullanılabilirlik açısından: Seçilen model 2 seviyeli sığ ağaçlardan oluşuyor ve yalnızca takvim ile geçmiş "
  "tüketimi kullanıyor. Hava verisine bağımlı olmaması, bir sensör ya da hava servisi arızasında bile çalışabilmesi demek. "
  "Eğitimi saniyenin altında sürüyor.")
H("İş soruları 3 ve 4", level=2)
q3 = R["q3_table"]
P(f"Hava ve aydınlatma doğruluğu artırıyor mu? Önceki günün hava ve aydınlatma değerleri eklendiğinde (B seti) TSCV MAE dört modelin "
  f"dördünde de kötüleşti (ör. Ridge {f(q3['tscv_MAE|A_takvim_gecmis']['Ridge'])} -> {f(q3['tscv_MAE|B_takvim_gecmis_hava']['Ridge'])}, "
  f"HistGradientBoosting {f(q3['tscv_MAE|A_takvim_gecmis']['HistGradientBoosting'])} -> {f(q3['tscv_MAE|B_takvim_gecmis_hava']['HistGradientBoosting'])} kWh). "
  f"Aynı günün gerçek hava değerleri (C seti) Ridge'de doğrulama MAE'yi {f(q3['val_MAE|B_takvim_gecmis_hava']['Ridge'])}'ten "
  f"{f(q3['val_MAE|C_B_arti_ayni_gun_hava']['Ridge'])}'e indirdi, ama TSCV'de iyileşme küçük ({f(q3['tscv_MAE|B_takvim_gecmis_hava']['Ridge'])} -> "
  f"{f(q3['tscv_MAE|C_B_arti_ayni_gun_hava']['Ridge'])}). Bu veri kapsamında hava bilgisi sınırlı katkı sağlıyor; katkı ancak güvenilir "
  "bir hava tahmini servisiyle ve daha uzun veriyle tekrar test edilmeli.", bold_prefix="3. ")
P(f"Makine öğrenmesi baseline'a göre anlamlı fayda sağlıyor mu? Doğrulamada seçilen model baseline ile aynı MAE'yi verdi, "
  f"TSCV'de ise {f(R['chosen']['tscv_MAE'])} kWh'ye karşı {f(summ.loc[summ['model'].str.contains('lag_7'), 'tscv_MAE'].iloc[0])} kWh "
  "ile daha iyiydi. Final testte sonuç karışık çıktı (Bölüm 10): MAE'de fayda yok, RMSE'de var. Genel cevap: fayda sınırlıdır; "
  "asıl kazanç büyük hataları azaltmaktır.", bold_prefix="4. ")

# ---------------------------------------------------------------- 10
H("10. Final test sonuçları")
P(f"Test dönemi: {tarih(S['test']['start'])} - {tarih(S['test']['end'])}, {S['test']['n']} gün, ortalama gerçek tüketim "
  f"{f(R['test_mean_actual'])} kWh. Hata = tahmin - gerçek olarak tanımlandı; pozitif hata fazla tahmin, negatif hata eksik tahmindir.")
mt = pd.DataFrame([
    ["MAE (kWh)", f(TM["MAE"]), f(N7["MAE"]), f(N1["MAE"]), f(R7["MAE"]), f(CONST["MAE"])],
    ["RMSE (kWh)", f(TM["RMSE"]), f(N7["RMSE"]), f(N1["RMSE"]), f(R7["RMSE"]), f(CONST["RMSE"])],
    ["WAPE", pct(TM["WAPE"] * 100), pct(N7["WAPE"] * 100), pct(N1["WAPE"] * 100), pct(R7["WAPE"] * 100), pct(CONST["WAPE"] * 100)],
    ["Ortalama hata (kWh)", f(TM["bias"]), f(N7["bias"]), f(N1["bias"]), f(R7["bias"]), f(CONST["bias"])],
    [f"Yüksek günler MAE (n={TM['n_high']})", f(TM["MAE_high"]), f(N7["MAE_high"]), f(N1["MAE_high"]), f(R7["MAE_high"]), f(CONST["MAE_high"])],
    [f"Yüksek günler ort. hata", f(TM["bias_high"]), f(N7["bias_high"]), f(N1["bias_high"]), f(R7["bias_high"]), f(CONST["bias_high"])],
    [f"Düşük günler MAE (n={TM['n_low']})", f(TM["MAE_low"]), f(N7["MAE_low"]), f(N1["MAE_low"]), f(R7["MAE_low"]), f(CONST["MAE_low"])],
    [f"Düşük günler ort. hata", f(TM["bias_low"]), f(N7["bias_low"]), f(N1["bias_low"]), f(R7["bias_low"]), f(CONST["bias_low"])],
], columns=["Metrik", f"Seçilen model", "Baseline lag_7", "lag_1", "7 gün ort.*", "Sabit ort.*"])
T(mt, size=8, widths=[4.4, 2.4, 2.4, 2.0, 2.2, 2.2])
P("* Son iki kolon yalnızca bilgi amaçlıdır; model seçiminde kullanılmadı. \"Sabit ort.\" eğitim + doğrulama döneminin ortalamasını her gün için tahmin eder.", size=9, italic=True)
B([
    f"Baseline'a (lag_7) göre: MAE {degisim(R['test_improve_vs_baseline_mae_%'])}, RMSE {degisim(R['test_improve_vs_baseline_rmse_%'])}. "
    f"Önceki gün yöntemine (lag_1) göre MAE {degisim(R['test_improve_vs_naive1_mae_%'])}.",
    "WAPE seçildi, çünkü günlük tüketim hiçbir zaman sıfıra yakın değil (en düşük 5,4 kWh) ama MAPE tek tek düşük günlerde yüzdeyi "
    "şişirir. WAPE = toplam mutlak hata / toplam gerçek tüketim; bütçe açısından doğrudan \"toplam tüketimin yüzde kaçı kadar yanıldık\" sorusunu cevaplar.",
    f"Ortalama hata {f(TM['bias'])} kWh: model testte genel olarak hafifçe fazla tahmin etti. Bu, test döneminin ilk yarısında "
    f"(+{f(R['test_bias_first_half'])} kWh) belirgin, ikinci yarısında ise tersine dönüyor ({f(R['test_bias_second_half'])} kWh).",
    f"Doğrulama artıklarından hesaplanan %80 aralık [tahmin {f(R['pi80'][0])}, tahmin +{f(R['pi80'][1])}] kWh; testte gerçek değerlerin "
    f"yalnızca {pct(R['test_pi80_coverage'] * 100, 0)}'i bu aralığa düştü. Test dönemi önceki dönemlerden daha oynak; aralık canlı kullanımda genişletilmeli.",
    f"Bilgi amaçlı: Testte basit bir sabit ortalama ({f(CONST['MAE'])} kWh) ve doğrulamada zayıf görünen Ridge-A ({f([o for o in R['test_other_models'] if o['model'] == 'Ridge' and o['ozellik_seti'].startswith('A')][0]['test_MAE'])} kWh) "
    "seçilen modelden daha düşük MAE verdi. Bu sonuç model seçimini değiştirmek için kullanılmadı (test yalnızca bir kez kullanılır), "
    "ama 20 günlük bir testte modeller arasındaki sıralamanın kolayca değişebildiğini gösteriyor.",
])
top5 = pd.DataFrame([[tarih(e["date"]), GUN[e["gun"]], f(e["gercek"]), f(e["tahmin"]), f(e["hata"]),
                      "Evet" if e["tatil_hs"] else "Hayır"] for e in R["top5_errors"]],
                    columns=["Tarih", "Gün", "Gerçek", "Tahmin", "Hata", "Hafta sonu/tatil"])
P("En büyük beş mutlak hata (kWh):")
T(top5)
FIGURE("fig09_gercek_tahmin.png",
       "Model tahminleri 10-18 kWh bandında, gerçek değerler ise 9-24 kWh arasında dalgalanıyor. Naif yöntem (gri) zirveleri bir hafta sonra "
       "kopyalıyor (örneğin 13 Mayıs'taki zirve 20 Mayıs'ta tekrar ediliyor ama o gün tüketim düşük).",
       "Model ortalamaya yakın, temkinli tahminler veriyor. Bu, sıradan günlerde iyi; ancak ani zirveler önceden görülemiyor.")
FIGURE("fig10_zaman_icinde_hata.png",
       f"Test döneminin ilk haftasında model sürekli fazla tahmin etmiş; sonraki günlerde hatalar iki yöne dağılmış. Büyük eksik tahminler "
       f"(kırmızı) tek tek zirve günlerinde. Hafta sonu/tatil günlerinde ortalama hata {f(R['test_bias_offdays'])}, iş günlerinde {f(R['test_bias_workdays'])} kWh.",
       "Arka arkaya birkaç gün aynı yönde hata görülürse (ör. 4-5 gün fazla tahmin) bu bir seviye değişikliğidir; model yeniden "
       "değerlendirilmeli.")
FIGURE("fig11_hata_dagilimi.png",
       f"Hata ile gerçek tüketim arasında güçlü negatif ilişki var (korelasyon {f(R['test_corr_error_actual'])}): düşük günlerde fazla, "
       f"yüksek günlerde eksik tahmin. Doğrulama ve testteki {R['valtest_high_n']} yüksek günün tamamında hata negatif.",
       "Bu, ortalamaya çekilme etkisidir: sinyal zayıf olduğunda model uçlara gitmekten kaçınır. Yüksek tüketim riski taşıyan günlerde "
       "tahminin üstüne bir güvenlik payı eklenmeli.")

# ---------------------------------------------------------------- 11
H("11. Hata analizi ve vaka incelemeleri")
H("İş soruları 5, 6 ve 7", level=2)
P(f"Yüksek tüketimli günlerde sistematik düşük tahmin var mı? Evet. Testte {TM['n_high']} yüksek günün {R['test_high_underpredicted']}'ünde "
  f"de eksik tahmin yapıldı, ortalama hata {f(TM['bias_high'])} kWh. Doğrulama + testte bu sayı {R['valtest_high_n']} günde "
  f"{pct(R['valtest_high_under_share'] * 100, 0)}. Düşük günlerde ise tersine ortalama {f(TM['bias_low'])} kWh fazla tahmin var. "
  "Naif yöntemlerde de aynı yön görülüyor, yani sorun modele özgü değil, verideki zayıf sinyalden kaynaklanıyor.", bold_prefix="5. ")
P(f"Hata seviyesi kabul edilebilir mi? Planlama düzeyine bağlı. Günlük düzeyde ortalama {f(TM['MAE'])} kWh (toplamın yaklaşık "
  f"{pct(TM['WAPE'] * 100, 0)}'i) hata, tek bir günün hazırlığı için yüksek. Haftalık ve aylık düzeyde hatalar büyük ölçüde birbirini "
  f"götürüyor: test boyunca ortalama sapma günde {f(TM['bias'])} kWh, bu da aylık toplamda yaklaşık {pct(abs(monthly_bias_kwh) / monthly_total * 100, 0)} "
  "sapma demek. Bu nedenle model aylık bütçe takibi için kabul edilebilir, gün bazında yoğunluk alarmı için yetersizdir.", bold_prefix="6. ")
P("Model ne zaman kullanılmamalı veya insan incelemesi gerektirir?", bold_prefix="7. ")
B([
    "Son 7 günden herhangi birinde ölçüm kapsaması %95'in altındaysa (gecikmeli özellikler bozulur).",
    "Son 7 gün içinde çok uç bir gün varsa (ör. 24 kWh üstü): lag_7 ve roll7_max üzerinden ertesi haftaya yanlış bir yükselme taşınabilir (20 Mayıs vakası).",
    "Tatil, bayram, misafir, tadilat gibi verinin görmediği özel günler.",
    "Kış dışı dönemler: veri yalnızca Ocak-Mayıs'ı kapsıyor; yaz klima yükü hiç görülmedi.",
    "Arka arkaya 5 veya daha fazla gün aynı yönde ve aralık dışında hata görülmesi (seviye kayması).",
])
H("Vaka incelemeleri", level=2)
ov = R["case_overlap_note"]
if ov["en_dusuk_tuketim_ayni_zamanda_en_buyuk_pozitif_hata"]:
    P("Not: Testte en düşük tüketimli gün aynı zamanda en büyük pozitif hatanın olduğu gün çıktı. Dört ayrı gün incelemek için "
      "pozitif hata vakasında ikinci sıradaki gün alındı.", italic=True, size=9.5)
lbl = {"en_yuksek_tuketim": "En yüksek tüketimli gün", "en_dusuk_tuketim": "En düşük tüketimli gün",
       "en_buyuk_negatif_hata": "En büyük negatif hata (eksik tahmin)", "en_buyuk_pozitif_hata": "En büyük pozitif hata (fazla tahmin)"}
cs = pd.DataFrame([[lbl[k], f"{tarih(c['date'])} {GUN[c['gun']]}", f(c["gercek"]), f(c["tahmin"]), f(c["hata"]), f(c["lag_1"]),
                    f(c["lag_7"]), f(c["roll7_mean"]), f(c["roll7_max"]),
                    "; ".join(f"{kk} {'+' if vv >= 0 else ''}{f(vv)}" for kk, vv in c["yerel_etki_top4"].items())]
                   for k, c in R["cases"].items()],
                  columns=["Vaka", "Tarih", "Gerçek", "Tahmin", "Hata", "lag_1", "lag_7", "roll7 ort", "roll7 maks", "Tahmine en çok etki eden (kWh)"])
T(cs, size=7, widths=[2.8, 2.4, 1.1, 1.1, 1.1, 1.0, 1.0, 1.1, 1.1, 4.3])
P("Son kolondaki \"etki\": ilgili özellik, eğitim + doğrulama dönemindeki medyan değerine çekildiğinde tahminin ne kadar değiştiğidir. "
  "Pozitif değer, o özelliğin o gün tahmini yükselttiği anlamına gelir. Bu basit bir yerel açıklamadır, nedensellik göstermez.",
  size=9, italic=True)
c = R["cases"]
P(f"{tarih(c['en_yuksek_tuketim']['date'])} (Cuma, {f(c['en_yuksek_tuketim']['gercek'])} kWh): Önceki hafta sakin geçmişti (son 7 gün "
  f"ortalaması {f(c['en_yuksek_tuketim']['roll7_mean'])}, en yüksek {f(c['en_yuksek_tuketim']['roll7_max'])} kWh). Model düşük geçen bir haftanın "
  f"ardından bir miktar yükseliş bekledi ({f(c['en_yuksek_tuketim']['tahmin'])} kWh) ama gerçekleşen sıçramanın yarısını bile yakalayamadı. "
  "Geçmiş tüketimde bu sıçramayı haber veren bir işaret yok.", bold_prefix="En yüksek gün. ")
P(f"{tarih(c['en_dusuk_tuketim']['date'])} (Cuma, {f(c['en_dusuk_tuketim']['gercek'])} kWh): Tam bir hafta önce 13 Mayıs'taki zirve "
  f"(lag_7 = {f(c['en_dusuk_tuketim']['lag_7'])}) vardı. Model bu değeri görüp tahmini {f(c['en_dusuk_tuketim']['tahmin'])} kWh'ye çıkardı; "
  "tahmini en çok lag_7 yükseltti. Gerçekte gün sakin geçti. Bu, \"geçen hafta aynı gün yüksekti\" bilgisinin bu veride tekrar etmediğinin "
  "açık bir örneği.", bold_prefix="En düşük gün ve en büyük fazla tahmin. ")
P(f"{tarih(c['en_buyuk_negatif_hata']['date'])} (Perşembe, gerçek {f(c['en_buyuk_negatif_hata']['gercek'])}, tahmin "
  f"{f(c['en_buyuk_negatif_hata']['tahmin'])} kWh): Önceki günler ortalama seviyedeydi, lag_7 düşüktü "
  f"({f(c['en_buyuk_negatif_hata']['lag_7'])} kWh). Hiçbir özellik yükseliş göstermiyordu; tüm özellik etkileri 1 kWh'nin altında. "
  "Zirve tamamen modelin göremediği bir kullanımdan kaynaklanıyor. Ertesi gün ölçümü yarım kalan son gündür.", bold_prefix="En büyük eksik tahmin. ")
P(f"{tarih(c['en_buyuk_pozitif_hata']['date'])} (Pazar, gerçek {f(c['en_buyuk_pozitif_hata']['gercek'])}, tahmin "
  f"{f(c['en_buyuk_pozitif_hata']['tahmin'])} kWh): Son 7 gün düşük ve sakindi (std {f(c['en_buyuk_pozitif_hata']['roll7_std'])}). "
  "Model düşük bir haftanın ardından tüketimin ortalamaya döneceğini öngördü (roll7_mean etkisi pozitif), ancak hafta sonu tüketim düşük kaldı.",
  bold_prefix="Pozitif hata (ikinci sıradaki). ")
FIGURE("fig14_vakalar.png", "İncelenen dört gün test serisi üzerinde işaretli. İki büyük hata, birer haftalık arayla birbirine bağlı (13 ve 20 Mayıs).",
       "Bir zirve günü sadece o gün için değil, bir hafta sonrası için de risk yaratıyor; zirve sonrası haftada tahminler insan tarafından kontrol edilmeli.")

# ---------------------------------------------------------------- 12
H("12. Özellik etkisi ve model yorumu")
pt = pd.DataFrame(R["perm_importance_trainval"][:8])
pt["onem"] = pt["onem"].map(lambda v: f(v, 3))
pt2 = pd.DataFrame(R["perm_importance"][:8])
P("Küresel özellik etkisi permutation importance ile ölçüldü: bir özellik rastgele karıştırıldığında MAE ne kadar artıyor. "
  "İki dönemde hesaplandı: eğitim + doğrulama (modelin öğrendiği ilişki) ve test (ilişkinin yeni dönemde ne kadar geçerli olduğu).")
both_tbl = pd.DataFrame({
    "Sıra": range(1, 9),
    "Eğitim+doğrulama: özellik": pt["ozellik"], "MAE artışı": pt["onem"],
    "Test: özellik": pt2["ozellik"], "MAE artışı ": pt2["onem_mae_artisi"].map(lambda v: f(v, 3)),
})
T(both_tbl, size=8)
FIGURE("fig13_ozellik_onemi.png",
       "Eğitim döneminde model en çok lag_7, son 7 gün ortalaması ve son 7 günün oynaklığına dayanıyor. Testte ise bu özelliklerin etkisi "
       "sıfıra yakın ve hata çubukları sıfırı kesiyor; bazı özelliklerde karıştırma hatayı azaltıyor bile.",
       "Modelin eğitimde öğrendiği ilişkiler test döneminde zayıf kaldı. Bu, ilişkilerin kalıcı olmadığını ve modelin düzenli yeniden "
       "değerlendirilmesi gerektiğini gösteriyor.", width=13)
P("Yorum: Bu veri ve model kapsamında son 7 günün ortalaması düşükken model daha yüksek tahmin veriyor (ortalamaya dönüş), son 7 gün "
  "oynak olduğunda ise tahmini aşağı çekiyor. Haftanın günü ve tatil göstergesinin etkisi küçük. Bu açıklamalar modelin hangi bilgiye "
  "baktığını gösterir; \"geçen hafta yüksek tüketim olduğu için bu hafta tüketim düşer\" gibi bir neden-sonuç ilişkisi kanıtlamaz.")

# ---------------------------------------------------------------- 13
H("13. Operasyonel öneri ve sınırlılıklar")
H("Tesis yöneticisi için bir sayfalık özet", level=2)
lo, hi = R["pi80"]
P(f"Ertesi gün tahmini nasıl okunur? Her gün gece yarısından sonra bir sayı ve bir aralık yayınlanır. Örnek: \"Yarın: 14 kWh "
  f"(muhtemel aralık {f(14 + lo, 0)}-{f(14 + hi, 0)} kWh)\". Sayı, beklenen ortalama tüketimdir. Aralık, geçmiş hatalara göre günlerin "
  "kabaca 10'unda 8'inin düşmesi beklenen bölgedir. Test döneminde gerçek oran daha düşük çıktığı için aralığın kenarlarına yakın günler "
  "de olağan kabul edilmelidir.", bold_prefix="1. ")
P(f"Beklenen hata ne anlama gelir? Ortalama mutlak hata yaklaşık {f(TM['MAE'], 1)} kWh. Ortalama bir günün tüketimi 14 kWh olduğuna göre "
  f"tek bir günde ±4 kWh sapma normaldir. Buna karşılık bir ay boyunca hatalar birbirini büyük ölçüde götürür; aylık toplamdaki sapma "
  f"testte yaklaşık {pct(abs(monthly_bias_kwh) / monthly_total * 100, 0)} oldu. Tahmin aylık bütçe için güvenilir, tek bir günün kesin miktarı için değildir.",
  bold_prefix="2. ")
P(f"Yüksek tüketim beklenen günlerde ne yapılır? Model yüksek günleri sistematik olarak düşük tahmin ettiği için şu kontroller önerilir: "
  f"(a) Tahminin üst ucu {f(R['high_threshold'], 0)} kWh'yi geçiyorsa gün \"olası yoğun gün\" olarak işaretlenir. "
  "(b) Pazartesi ve Cuma günleri, ayrıca bir zirve gününden tam bir hafta sonraki gün ayrıca gözden geçirilir. "
  "(c) Bu günlerde akşam 17:00-21:00 arası tüketim gün içinde takip edilir ve bütçeye bir güvenlik payı eklenir. "
  "Ekipmanla ilgili bütün kararlar tesis ekibine aittir; model otomatik bir işlem başlatmaz.", bold_prefix="3. ")
P("Hangi durumlarda tahmin yayınlanmaz?", bold_prefix="4. ")
B([
    "Önceki günün ölçüm kapsaması %95'in altındaysa veya son 7 günden herhangi biri eksikse.",
    "Ölçümlerde yinelenen zaman damgası, negatif ya da sıfır tüketim, 10 Wh çözünürlüğe uymayan değerler veya 1.080 Wh/10 dk üstü değerler varsa (önce veri ekibi kontrol eder).",
    "Sensörden gelen veri 2 saatten uzun süre aynı değerde takılı kalmışsa.",
    "Tahmin, geçmişte görülen aralığın (5-27 kWh) dışında çıkarsa.",
])
P("Model ne sıklıkla yeniden değerlendirilir? Her hafta sonunda son 7 günün MAE'si ve ortalama hatası hesaplanır. Haftalık MAE iki "
  "hafta üst üste 5 kWh'yi geçerse veya 5 gün arka arkaya aynı yönde hata görülürse model yeniden eğitilir. Bunun dışında ayda bir "
  "yeniden eğitim ve mevsim geçişlerinde (özellikle yaz öncesi) tam değerlendirme yapılır.", bold_prefix="5. ")
H("Sınırlılıklar", level=2)
B([
    "Veri bir evden geliyor; senaryo ofis. Ofiste mesai düzeni ve doluluk tüketimi çok daha güçlü belirler.",
    "Sadece yaklaşık 4,5 ay ve tek bir mevsim geçişi var. Yaz, klima yükü ve yıllık döngü görülmedi.",
    f"Final test 20 gün; metriklerin belirsizliği yüksek. Tek bir zirve günü MAE'yi 0,4 kWh kadar oynatabiliyor.",
    "Veride doluluk, takvim etkinliği veya cihaz bazında ölçüm yok. Tüketim sıçramalarının nedeni bu veriyle açıklanamıyor.",
    "Aynı gün hava etkisi \"mükemmel hava tahmini\" varsayımıyla ölçüldü; gerçek hava tahmini hataları sonucu kötüleştirir.",
    "Bulgular ilişkiseldir, nedensellik iddiası taşımaz.",
])

# ---------------------------------------------------------------- 14
H("14. Sonuç ve sonraki adımlar")
P(f"{R['n_valid_days']} günlük temizlenmiş veriyle kurulan ertesi gün tahmin sistemi, sızıntısız ve kronolojik bir doğrulamayla test edildi. "
  "Bu evdeki günlük cihaz tüketimi büyük ölçüde günlük kullanım alışkanlıklarına bağlı ve geçmiş tüketimden ya da havadan güçlü biçimde "
  "tahmin edilemiyor. Seçilen model sıradan günlerde makul, aylık toplamda tutarlı, ama zirve günlerinde yetersiz. Bu sonucu dürüstçe "
  "kabul etmek, karmaşık bir modelin ürettiği yanıltıcı bir güven hissinden daha faydalıdır.")
P("Sonraki adımlar:")
B([
    "Doluluk veya takvim bilgisi (mesai, toplantı, etkinlik) eklemek; bu verideki en büyük eksik bilgi bu.",
    "Hava tahmini servisinden gelen ertesi gün tahminlerini özellik olarak denemek.",
    "En az bir tam yıl veriyle yeniden eğitmek ve mevsim etkisini ölçmek.",
    "Nokta tahmin yerine doğrudan aralık tahmini veren yöntemler (quantile regression) denemek.",
    "Saatlik tahmin modeli kurup akşam zirvesini ayrıca tahmin etmek.",
])

# ---------------------------------------------------------------- Son soru
page_break()
H("Son değerlendirme sorusu: Tahmin modelinden agent sistemine geçiş planı")
P("Hedef, her gün kendi kendine veriyi kontrol eden, tahmin üreten, olağandışı durumları fark eden ve tesis yöneticisine gerekçeli "
  "öneri sunan, ancak kritik bir kararı insan onayı olmadan uygulamayan bir sistem kurmaktır.")
P("Agent'ın üstleneceği görevler: (1) Yeni ölçümleri her 10 dakikada okuyup veri sözleşmesine uygunluğunu kontrol etmek; (2) gün sonunda "
  "günlük tabloyu ve kapsama oranını hesaplamak; (3) tahmin modelini çalıştırıp ertesi gün için sayı ve aralık üretmek; (4) gün içinde "
  "anomali aramak (ör. gece tüketiminin normalin 2 katına çıkması, akşam zirvesinin kaybolması, sensör takılması); (5) bulguları "
  "\"ne gördüm, neye dayanıyor, ne öneriyorum, ne kadar eminim\" formatında yöneticiye yazmak; (6) haftalık performans raporu hazırlamak.",
  bold_prefix="Görevler. ")
P("İnsan onayında kalanlar: ekipman ayarlarının değiştirilmesi, bütçe ve satın alma kararları, alarm eşiklerinin değiştirilmesi, "
  "modelin yeni sürümünün devreye alınması, veri düzeltme ya da veri silme işlemleri.", bold_prefix="İnsan onayı. ")
P("Veri kaynakları ve araçlar: enerji sayacı ve sensör akışı (bu veri setindeki kolonlar), hava tahmini servisi, bina takvimi "
  "(mesai, tatil, etkinlik), bakım kayıtları. Araçlar: zamanlanmış görevler, bir zaman serisi veritabanı, model kayıt sistemi "
  "(versiyonlu), kontrol panosu ve bildirim kanalı (e-posta/mesaj). Agent'ın bu araçlara erişimi yalnızca okuma ve rapor yazma ile sınırlı olur.",
  bold_prefix="Kaynaklar. ")
P("Modelin rolü: Model karar verici değil, agent'ın kullandığı araçlardan biridir. Agent modelin sayısını olduğu gibi aktarmaz; "
  "veri kalitesi, son haftanın hata durumu ve takvim bilgisiyle birlikte yorumlar. Model kötü durumdaysa agent bunu söyler ve basit "
  "yöntemle (ör. son 7 gün ortalaması) yedek tahmin verdiğini belirtir.", bold_prefix="Model. ")
P("İzleme: Veri tarafında günlük kapsama, eksik/tekrar/aralık dışı değer sayıları ve sensör takılmaları izlenir. Model tarafında "
  "haftalık MAE, ortalama hata yönü, aralık kapsama oranı ve özellik dağılımlarının eğitim dönemine göre kayması takip edilir. "
  "Eşik aşıldığında agent yeniden eğitim önerir, ama yeni modeli insan onaylar.", bold_prefix="İzleme. ")
P("Yanlış önerilere karşı kontroller: Her öneri kaynak veriye ve kurala bağlanır (\"neden\" alanı zorunlu); kesinlik seviyesi yazılır; "
  "önerilerin uygulanıp uygulanmadığı ve sonucu kayıt altına alınır; aynı konuda kısa sürede çok sayıda öneri üretilirse agent susturulur; "
  "agent'ın yazma ve kontrol yetkisi teknik olarak kapalıdır; düzenli olarak rastgele önerilerin insan tarafından denetimi yapılır.",
  bold_prefix="Güvenlik. ")
P("Öneri üretmemesi gereken durumlar: veri kapsaması %95'in altında, sensör arızası şüphesi, model haftalık performans eşiğinin dışında, "
  "verinin hiç görmediği koşullar (ör. yeni mevsim, tadilat, olağan dışı etkinlik), girdilerin geçmiş aralığın dışında olması. "
  "Bu durumlarda agent yalnızca \"tahmin yayınlanmadı, sebebi şu\" bildirimini gönderir.", bold_prefix="Susma koşulları. ")
P("Geçiş aşamaları: (1) Gölge mod, 1-2 ay: agent çalışır ama yalnızca kayıt tutar; çıktılar gerçek sonuçlarla karşılaştırılır. "
  "(2) Danışman mod: öneriler yöneticiye gider, her biri onay/ret ile işaretlenir; ret gerekçeleri kurallara geri beslenir. "
  "(3) Sınırlı üretim: düşük riskli bildirimler (veri kalitesi uyarısı, haftalık rapor) otomatik gönderilir; operasyonel öneriler hâlâ onaylıdır. "
  "(4) Tam üretim: izleme panosu, versiyonlu model, periyodik denetim ve acil durdurma düğmesiyle sürekli çalışma. "
  "Her aşamaya geçiş, önceden belirlenmiş başarı ölçütlerine (öneri kabul oranı, yanlış alarm oranı, kaçırılan anomali sayısı) bağlıdır.",
  bold_prefix="Aşamalar. ")

# ---------------------------------------------------------------- Ekler
page_break()
H("Ek A. Yeniden üretim talimatı")
P("Klasör yapısı:")
P("proje/\n  analiz.py               # tüm analiz (notebook olarak da çalışır)\n  enerji_tahmin.ipynb     # analiz.py'den üretilmiş, çalıştırılmış notebook\n"
  "  rapor_olustur.py        # bu raporu üretir\n  requirements.txt\n  data/raw/energydata_complete.csv\n"
  "  outputs/figures/*.png, outputs/tables/*.csv, outputs/results.json", size=9)
P("Adımlar:")
B([
    "Python 3.12 kurulu bir ortamda: pip install -r requirements.txt",
    "Veriyi indir: https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip; zip içindeki energydata_complete.csv dosyasını data/raw/ altına koy.",
    "python analiz.py  (yaklaşık 30-40 saniye; tüm şekil ve tabloları outputs/ altına yazar)",
    "python rapor_olustur.py  (bu DOCX raporunu üretir)",
    "İsteğe bağlı: jupyter notebook enerji_tahmin.ipynb",
], style="List Number")
v = R["versions"]
P("Paket sürümleri: " + ", ".join(f"{k} {vv}" for k, vv in v.items()) + ". Rastgelelik içeren modellerde random_state = 42.")

H("Ek B. Tüm tarih aralıkları")
dr = pd.DataFrame([
    ["Ham veri", R["first_ts"], R["last_ts"], R["raw_shape"][0], "10 dk ölçüm"],
    ["Geçerli günlük tablo", R["valid_first"], R["valid_last"], R["n_valid_days"], "kapsama >= %95"],
    ["Modelleme tablosu", R["model_first"], R["model_last"], R["n_model_rows"], "ilk 7 gün gecikmeler için düştü"],
    ["Eğitim", S["train"]["start"], S["train"]["end"], S["train"]["n"], ""],
    ["Doğrulama", S["val"]["start"], S["val"]["end"], S["val"]["n"], ""],
    ["Final test", S["test"]["start"], S["test"]["end"], S["test"]["n"], ""],
], columns=["Dönem", "Başlangıç", "Bitiş", "Kayıt", "Not"])
T(dr)

H("Ek C. Veri sözlüğü (günlük tablo)")
dd = pd.DataFrame([
    ["date", "gün (index)", "-"], ["n_obs", "o gündeki 10 dk ölçüm sayısı", "adet"],
    ["coverage", "n_obs / 144", "oran"], ["appliances_wh", "Appliances günlük toplamı", "Wh"],
    ["daily_energy_kwh", "HEDEF: appliances_wh / 1000", "kWh"], ["lights_kwh", "lights günlük toplamı / 1000", "kWh"],
    ["t_out_mean/min/max/range", "T_out günlük ort/min/maks/maks-min", "°C"], ["t_in_mean", "T1-5, T7-9 ortalaması", "°C"],
    ["t_in_out_diff", "t_in_mean - t_out_mean", "°C"], ["rh_out_mean/std", "RH_out ort/std", "%"],
    ["rh_in_mean/std", "RH_1-5, 7-9 ort/std", "%"], ["wind_mean", "Windspeed ort.", "m/s"],
    ["press_mean", "Press_mm_hg ort.", "mm Hg"], ["visibility_mean", "Visibility ort.", "km"],
    ["dewpoint_mean", "Tdewpoint ort.", "°C"], ["hdd18", "ort(max(0, 18 - T_out))", "°C·gün"],
    ["dow, is_weekend, month, is_holiday, is_off_day", "takvim özellikleri (Bölüm 7)", "-"],
], columns=["Alan", "Tanım", "Birim"])
T(dd, widths=[5.5, 8, 2.5])
P("Modelleme tablosundaki özellikler Bölüm 7'deki tabloda listelenmiştir. Tüm tablolar outputs/tables/ altında CSV olarak bulunur.")

# ---------------------------------------------------------------- Son sayfa
page_break()
H("Kaynakça")
REFS = [
    "Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G",
    "Candanedo, L. M., Feldheim, V., Deramaix, D. (2017). Data driven prediction models of energy use of appliances in a "
    "low-energy house. Energy and Buildings, 140, 81-97. https://doi.org/10.1016/j.enbuild.2017.01.083",
    "Pedregosa, F. ve diğerleri (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
    "McKinney, W. (2010). Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference, 56-61.",
    "Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering, 9(3), 90-95.",
]
for i, ref in enumerate(REFS, 1):
    rp = P(ref, bold_prefix=f"[{i}] ")
    rp.paragraph_format.left_indent = Cm(0.8)
    rp.paragraph_format.first_line_indent = Cm(-0.8)
for _ in range(6):
    doc.add_paragraph()
centered("Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi", 13, bold=True, color=NAVY, space_after=4)
centered("Proje raporu", 11, space_after=30)
centered("Hazırlayan", 10, color=RGBColor(0x55, 0x55, 0x55), space_after=2)
centered(AUTHOR, 15, bold=True, space_after=30)
centered(f"Teslim tarihi: {REPORT_DATE}", 10, space_after=2)
centered("Ekler: enerji_tahmin.ipynb, analiz.py, rapor_olustur.py, notebook_olustur.py, requirements.txt, outputs/", 9,
         color=RGBColor(0x55, 0x55, 0x55))

out = ROOT / "Akilli_Ofis_Enerji_Tahmini_Rapor.docx"
doc.save(out)
print("Rapor yazıldı:", out)
