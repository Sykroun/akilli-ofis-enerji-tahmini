# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

**Hazırlayan:** Eren Gövdeli

Ertesi günün elektrik tüketimini tahmin eden ve sonuçları operasyonel açıdan yorumlayan bir proje çalışması.

- 📄 **Rapor (PDF):** [Akilli_Ofis_Enerji_Tahmini_Rapor.pdf](Akilli_Ofis_Enerji_Tahmini_Rapor.pdf)
- 📝 **Rapor (Word):** [Akilli_Ofis_Enerji_Tahmini_Rapor.docx](Akilli_Ofis_Enerji_Tahmini_Rapor.docx)
- 📓 **Notebook:** [proje/enerji_tahmin.ipynb](proje/enerji_tahmin.ipynb)

## Özet

| | |
|---|---|
| Veri | UCI Appliances Energy Prediction, 10 dakikalık ölçümler |
| Günlük kayıt | 136 geçerli gün (12 Ocak - 26 Mayıs 2016), modellemede 129 gün |
| Bölme | Kronolojik: eğitim 88 / doğrulama 21 / test 20 gün |
| Modeller | Naif baseline (lag_1, lag_7), Ridge, ElasticNet, RandomForest, HistGradientBoosting |
| Seçilen model | HistGradientBoostingRegressor (takvim + geçmiş tüketim özellikleri) |
| Final test | MAE 3,92 kWh · RMSE 4,74 kWh · WAPE %28,6 |

## Klasör yapısı

```
Akilli_Ofis_Enerji_Tahmini_Rapor.pdf / .docx   proje raporu
proje/
  analiz.py               tüm analiz (veri kalitesi, özellikler, modeller, grafikler)
  enerji_tahmin.ipynb     analiz.py'den üretilmiş, çalıştırılmış notebook
  rapor_olustur.py        raporu (DOCX) üretir
  notebook_olustur.py     notebook'u üretir ve çalıştırır
  requirements.txt        paket sürümleri
  data/raw/energydata_complete.csv
  outputs/figures/        14 şekil
  outputs/tables/         deney tabloları, günlük tablo, test tahminleri
  outputs/results.json    raporda kullanılan tüm sayılar
```

## Yeniden üretim

Python 3.12 ile:

```bash
cd proje
pip install -r requirements.txt
python analiz.py          # ~30-40 sn, outputs/ altını yeniden üretir
python rapor_olustur.py   # raporu yeniden üretir
```

## Veri kaynağı ve lisans

Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository.
DOI: [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) · Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Veri dosyası (`energydata_complete.csv`) bu lisans kapsamında, atıf verilerek değiştirilmeden eklenmiştir.
