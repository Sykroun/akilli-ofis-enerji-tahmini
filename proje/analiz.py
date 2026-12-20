# %% [markdown]
# # Akıllı Ofis Enerji Tahmini - analiz
# Veri: UCI Appliances Energy Prediction (DOI 10.24432/C5VC8G), dosya `energydata_complete.csv`.
# Bu dosya hem düz Python betiği olarak (`python analiz.py`) hem de notebook'a
# dönüştürülerek çalıştırılabilir. Tüm çıktılar `outputs/` altına yazılır.

# %%
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW = ROOT / "data" / "raw" / "energydata_complete.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 42
EXPECTED_PER_DAY = 144  # 24 saat x 6 ölçüm (10 dakikada bir)
MIN_COVERAGE = 0.95  # bunun altındaki günler hedefe alınmaz
R = {}  # raporda kullanılacak bütün sayılar burada toplanır

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, bbox_inches="tight")
    plt.close()


# %% [markdown]
# ## 1. Ham veri ve kalite kontrolleri

# %%
raw = pd.read_csv(RAW)
R["raw_shape"] = list(raw.shape)
R["raw_columns"] = list(raw.columns)
R["raw_dtypes"] = {c: str(t) for c, t in raw.dtypes.items()}
raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d %H:%M:%S")
raw = raw.sort_values("date").reset_index(drop=True)

R["first_ts"] = str(raw["date"].min())
R["last_ts"] = str(raw["date"].max())
R["dup_timestamps"] = int(raw["date"].duplicated().sum())
R["dup_rows"] = int(raw.duplicated().sum())
steps = raw["date"].diff().dropna()
R["irregular_steps"] = int((steps != pd.Timedelta("10min")).sum())
R["missing_by_column"] = {c: int(v) for c, v in raw.isna().sum().items()}
R["missing_total"] = int(raw.isna().sum().sum())
R["rv1_equals_rv2"] = bool((raw["rv1"] == raw["rv2"]).all())

# Fiziksel kontroller
INDOOR_T = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]  # T6 bina dışı (kuzey cephe)
INDOOR_RH = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]
rh_cols = [c for c in raw.columns if c.startswith("RH")]
app = raw["Appliances"]
R["appliances_stats"] = app.describe().round(2).to_dict()
R["appliances_nonpositive"] = int((app <= 0).sum())
R["appliances_not_multiple_of_10"] = int((app % 10 != 0).sum())
R["appliances_p999"] = float(app.quantile(0.999))
R["appliances_above_p999"] = int((app > app.quantile(0.999)).sum())
R["appliances_max_kw"] = round(app.max() * 6 / 1000, 2)  # 10 dk'da Wh -> ortalama kW
R["lights_stats"] = raw["lights"].describe().round(2).to_dict()
R["lights_zero_share"] = round(float((raw["lights"] == 0).mean()), 3)
R["rh_out_of_0_100"] = int(((raw[rh_cols] < 0) | (raw[rh_cols] > 100)).sum().sum())
ranges = {}
for c in INDOOR_T + ["T6", "T_out", "Tdewpoint"] + rh_cols + ["Press_mm_hg", "Windspeed", "Visibility"]:
    ranges[c] = [round(float(raw[c].min()), 2), round(float(raw[c].max()), 2)]
R["ranges"] = ranges
R["dewpoint_above_temp"] = int((raw["Tdewpoint"] > raw["T_out"] + 0.05).sum())

quality = pd.DataFrame({
    "kolon": raw.columns,
    "tip": [str(t) for t in raw.dtypes],
    "eksik": raw.isna().sum().values,
    "min": [raw[c].min() if c != "date" else raw[c].min() for c in raw.columns],
    "max": [raw[c].max() if c != "date" else raw[c].max() for c in raw.columns],
})
quality.to_csv(TAB / "ham_veri_kolonlar.csv", index=False)

# %% [markdown]
# ## 2. Günlük toplulaştırma ve birim dönüşümü
# `Appliances` her 10 dakikalık aralıkta harcanan enerjidir (Wh).
# Günlük enerji (kWh) = gün içindeki 144 değerin toplamı / 1000.

# %%
r = raw.set_index("date")
r["T_in"] = r[INDOOR_T].mean(axis=1)
r["RH_in"] = r[INDOOR_RH].mean(axis=1)
r["hdd_inst"] = (18.0 - r["T_out"]).clip(lower=0)  # anlık ısıtma derece değeri

daily = pd.DataFrame({
    "n_obs": r["Appliances"].resample("D").count(),
    "appliances_wh": r["Appliances"].resample("D").sum(),
    "lights_wh": r["lights"].resample("D").sum(),
    "t_out_mean": r["T_out"].resample("D").mean(),
    "t_out_min": r["T_out"].resample("D").min(),
    "t_out_max": r["T_out"].resample("D").max(),
    "t_in_mean": r["T_in"].resample("D").mean(),
    "rh_out_mean": r["RH_out"].resample("D").mean(),
    "rh_out_std": r["RH_out"].resample("D").std(),
    "rh_in_mean": r["RH_in"].resample("D").mean(),
    "rh_in_std": r["RH_in"].resample("D").std(),
    "wind_mean": r["Windspeed"].resample("D").mean(),
    "press_mean": r["Press_mm_hg"].resample("D").mean(),
    "visibility_mean": r["Visibility"].resample("D").mean(),
    "dewpoint_mean": r["Tdewpoint"].resample("D").mean(),
    "hdd18": r["hdd_inst"].resample("D").mean(),
})
daily["coverage"] = daily["n_obs"] / EXPECTED_PER_DAY
daily["daily_energy_kwh"] = daily["appliances_wh"] / 1000.0
daily["lights_kwh"] = daily["lights_wh"] / 1000.0
daily["t_out_range"] = daily["t_out_max"] - daily["t_out_min"]
daily["t_in_out_diff"] = daily["t_in_mean"] - daily["t_out_mean"]
daily.index.name = "date"

# Dönüşüm doğrulaması: toplam enerji iki yoldan aynı çıkmalı
assert abs(daily["appliances_wh"].sum() - raw["Appliances"].sum()) < 1e-6
assert abs(daily["daily_energy_kwh"].sum() * 1000 - raw["Appliances"].sum()) < 1e-6

R["n_calendar_days"] = int(len(daily))
partial = daily[daily["coverage"] < MIN_COVERAGE]
R["partial_days"] = [{"date": str(d.date()), "n_obs": int(x.n_obs), "coverage": round(float(x.coverage), 3),
                      "kwh_observed": round(float(x.daily_energy_kwh), 2)} for d, x in partial.iterrows()]
R["coverage_counts"] = daily["n_obs"].value_counts().sort_index().to_dict()
R["coverage_counts"] = {int(k): int(v) for k, v in R["coverage_counts"].items()}

valid = daily[daily["coverage"] >= MIN_COVERAGE].copy()
R["n_valid_days"] = int(len(valid))
R["valid_first"] = str(valid.index.min().date())
R["valid_last"] = str(valid.index.max().date())
R["valid_contiguous"] = bool((valid.index.to_series().diff().dropna() == pd.Timedelta("1D")).all())
assert R["n_valid_days"] >= 90, "90 günden az geçerli kayıt var"

# Kısmi günleri 144 ölçüme ölçekleseydik ne olurdu? (etki analizi, kullanılmıyor)
R["partial_scaled_kwh"] = {str(d.date()): round(float(x.daily_energy_kwh / x.coverage), 2)
                           for d, x in partial.iterrows()}

y_all = valid["daily_energy_kwh"]
q = y_all.quantile([0.25, 0.5, 0.75])
iqr = q[0.75] - q[0.25]
R["target_stats"] = {k: round(float(v), 3) for k, v in y_all.describe().items()}
R["target_quartiles"] = {str(k): round(float(v), 3) for k, v in q.items()}
R["target_skew"] = round(float(y_all.skew()), 3)
upper_fence = q[0.75] + 1.5 * iqr
lower_fence = q[0.25] - 1.5 * iqr
R["outlier_fences"] = [round(float(lower_fence), 3), round(float(upper_fence), 3)]
out_days = y_all[(y_all > upper_fence) | (y_all < lower_fence)]
R["outlier_days"] = [{"date": str(d.date()), "weekday": d.day_name(), "kwh": round(float(v), 2)}
                     for d, v in out_days.items()]

# %% [markdown]
# ## 3. Takvim ve tatil bilgisi
# Veri Belçika'da (Stambruges, Mons) toplanmıştır. Tatil göstergesi, veri dönemine düşen
# Belçika resmi tatilleri elle girilerek oluşturuldu (kaynak: Belçika resmi tatil takvimi 2016).
# 1 Mayıs 2016 Pazar gününe denk gelir.

# %%
BE_HOLIDAYS_2016 = {
    "2016-03-27": "Paskalya Pazarı",
    "2016-03-28": "Paskalya Pazartesisi",
    "2016-05-01": "İşçi Bayramı",
    "2016-05-05": "Göğe Yükseliş Günü",
    "2016-05-15": "Pentekost Pazarı",
    "2016-05-16": "Pentekost Pazartesisi",
}
valid["dow"] = valid.index.dayofweek  # 0 = Pazartesi
valid["weekday_name"] = valid.index.day_name()
valid["is_weekend"] = (valid["dow"] >= 5).astype(int)
valid["month"] = valid.index.month
valid["is_holiday"] = valid.index.strftime("%Y-%m-%d").isin(BE_HOLIDAYS_2016.keys()).astype(int)
valid["is_off_day"] = ((valid["is_weekend"] == 1) | (valid["is_holiday"] == 1)).astype(int)

wk = valid.groupby("is_weekend")["daily_energy_kwh"].agg(["count", "mean", "median", "std"])
R["weekday_vs_weekend"] = {("hafta_sonu" if k else "hafta_ici"): {kk: round(float(vv), 3) for kk, vv in v.items()}
                           for k, v in wk.iterrows()}
dow_tab = valid.groupby("dow")["daily_energy_kwh"].agg(["count", "mean", "median", "std"]).round(3)
dow_tab.index = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
dow_tab.to_csv(TAB / "haftanin_gunu_ozet.csv")
R["dow_table"] = dow_tab.reset_index().rename(columns={"index": "gun"}).to_dict(orient="records")
month_tab = valid.groupby("month")["daily_energy_kwh"].agg(["count", "mean", "median"]).round(3)
R["month_table"] = {int(k): v.to_dict() for k, v in month_tab.iterrows()}
hol = valid[valid["is_holiday"] == 1]["daily_energy_kwh"]
R["holiday_mean"] = round(float(hol.mean()), 3)
R["holiday_days"] = {str(d.date()): round(float(v), 2) for d, v in hol.items()}

corr_cols = ["t_out_mean", "t_out_min", "t_out_max", "t_out_range", "t_in_mean", "t_in_out_diff",
             "rh_out_mean", "rh_in_mean", "wind_mean", "press_mean", "visibility_mean",
             "dewpoint_mean", "hdd18", "lights_kwh"]
R["same_day_corr"] = {c: round(float(valid[c].corr(valid["daily_energy_kwh"], method="spearman")), 3)
                      for c in corr_cols}

# %% [markdown]
# ## 4. Keşifsel analiz görselleri

# %%
# Şekil 1: günlük zaman serisi
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(valid.index, valid["daily_energy_kwh"], color="#4C72B0", lw=1, marker="o", ms=2.5, label="Günlük tüketim")
ax.plot(valid.index, valid["daily_energy_kwh"].rolling(7, center=True).mean(), color="#C44E52", lw=2,
        label="7 günlük hareketli ortalama")
for d in BE_HOLIDAYS_2016:
    ax.axvline(pd.Timestamp(d), color="gray", ls=":", lw=1)
ax.set_ylabel("kWh / gün")
ax.set_title("Şekil 1 - Günlük enerji tüketimi (noktalı dikey çizgiler: resmi tatiller)")
ax.legend()
savefig("fig01_zaman_serisi.png")

# Şekil 2: hedef dağılımı
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 1]})
axes[0].hist(y_all, bins=25, color="#4C72B0", edgecolor="white")
for k, v in q.items():
    axes[0].axvline(v, color="#C44E52", ls="--", lw=1)
axes[0].set_xlabel("kWh / gün")
axes[0].set_ylabel("Gün sayısı")
axes[0].set_title("Günlük tüketim dağılımı (kesikli: Ç1, medyan, Ç3)")
axes[1].boxplot(y_all, vert=True, widths=0.5)
axes[1].set_ylabel("kWh / gün")
axes[1].set_xticks([])
axes[1].set_title("Kutu grafiği")
fig.suptitle("Şekil 2 - Hedef değişkenin dağılımı", y=1.02)
savefig("fig02_hedef_dagilimi.png")

# Şekil 3: ölçüm kapsaması
fig, ax = plt.subplots(figsize=(11, 3))
colors = np.where(daily["coverage"] >= MIN_COVERAGE, "#55A868", "#C44E52")
ax.bar(daily.index, daily["n_obs"], color=colors, width=0.9)
ax.axhline(EXPECTED_PER_DAY, color="black", ls="--", lw=1)
ax.set_ylabel("Ölçüm sayısı")
ax.set_title("Şekil 3 - Günlük ölçüm sayısı (beklenen 144; kırmızı: %95 altı, analiz dışı)")
savefig("fig03_olcum_kapsamasi.png")

# Şekil 4: haftanın günleri
fig, ax = plt.subplots(figsize=(8, 4))
labels = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
data = [valid.loc[valid["dow"] == i, "daily_energy_kwh"] for i in range(7)]
ax.boxplot(data, tick_labels=labels, widths=0.6)
ax.scatter(np.arange(1, 8), [d.mean() for d in data], color="#C44E52", zorder=3, label="Ortalama")
ax.set_ylabel("kWh / gün")
ax.set_title("Şekil 4 - Haftanın gününe göre günlük tüketim")
ax.legend()
savefig("fig04_haftanin_gunleri.png")

# Şekil 5: hava koşulları ve tüketim
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, col, lab in zip(axes, ["t_out_mean", "rh_out_mean", "lights_kwh"],
                        ["Dış sıcaklık ort. (°C)", "Dış nem ort. (%)", "Aydınlatma (kWh/gün)"]):
    ax.scatter(valid[col], valid["daily_energy_kwh"], c=valid["is_weekend"], cmap="coolwarm", s=18, alpha=0.8)
    z = np.polyfit(valid[col], valid["daily_energy_kwh"], 1)
    xs = np.linspace(valid[col].min(), valid[col].max(), 50)
    ax.plot(xs, np.polyval(z, xs), color="black", lw=1)
    ax.set_xlabel(lab)
    ax.set_title(f"Spearman ρ = {R['same_day_corr'][col]:+.2f}")
axes[0].set_ylabel("kWh / gün")
fig.suptitle("Şekil 5 - Aynı günün hava/aydınlatma değerleri ile tüketim (kırmızı: hafta sonu)", y=1.03)
savefig("fig05_hava_tuketim.png")

# Şekil 6: saatlik profil
prof = r.assign(hour=r.index.hour, wkend=(r.index.dayofweek >= 5)).groupby(["wkend", "hour"])["Appliances"].mean()
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(prof.loc[False].index, prof.loc[False].values * 6, marker="o", ms=3, label="Hafta içi")
ax.plot(prof.loc[True].index, prof.loc[True].values * 6, marker="o", ms=3, label="Hafta sonu")
ax.set_xlabel("Saat")
ax.set_ylabel("Ortalama güç (Wh/saat)")
ax.set_xticks(range(0, 24, 2))
ax.set_title("Şekil 6 - Gün içi tüketim profili")
ax.legend()
savefig("fig06_saatlik_profil.png")
R["peak_hour_weekday"] = int(prof.loc[False].idxmax())
R["peak_hour_weekend"] = int(prof.loc[True].idxmax())
R["night_mean_wh_per_h"] = round(float(prof.loc[False].loc[1:5].mean() * 6), 1)
R["evening_mean_wh_per_h"] = round(float(prof.loc[False].loc[17:20].mean() * 6), 1)

# %% [markdown]
# ## 5. Özellik mühendisliği
# Tahmin anı: D gününün tahmini, D-1 günü bittikten sonra (gece yarısı) üretilir.
# Bu yüzden D gününe ait hiçbir ölçüm (hava, aydınlatma, iç ortam) özellik olamaz.
# Hava/aydınlatma özellikleri D-1 gününden alınır (`prev_` ön eki). Takvim bilgisi önceden bilinir.

# %%
feat = valid[["daily_energy_kwh", "dow", "is_weekend", "month", "is_holiday", "is_off_day"]].copy()
y = feat["daily_energy_kwh"]
feat["lag_1"] = y.shift(1)
feat["lag_7"] = y.shift(7)
feat["roll3_mean"] = y.shift(1).rolling(3).mean()
feat["roll7_mean"] = y.shift(1).rolling(7).mean()
feat["roll7_std"] = y.shift(1).rolling(7).std()
feat["roll7_max"] = y.shift(1).rolling(7).max()

PREV_SRC = ["t_out_mean", "t_out_min", "t_out_max", "t_out_range", "rh_out_mean", "rh_out_std",
            "rh_in_mean", "rh_in_std", "t_in_mean", "t_in_out_diff", "lights_kwh", "hdd18",
            "wind_mean", "dewpoint_mean"]
for c in PREV_SRC:
    feat[f"prev_{c}"] = valid[c].shift(1)

# Yalnızca "hava tahmini mükemmel olsaydı" deneyi için: D gününün kendi dış hava değerleri.
# Üretimde bu değerler bilinmez; ana modelde KULLANILMAZ.
SAMEDAY_SRC = ["t_out_mean", "t_out_min", "t_out_max", "rh_out_mean", "hdd18", "wind_mean"]
for c in SAMEDAY_SRC:
    feat[f"oracle_{c}"] = valid[c]

n_before = len(feat)
feat = feat.dropna(subset=["lag_7", "roll7_std"]).copy()
R["n_model_rows"] = int(len(feat))
R["n_dropped_for_lags"] = int(n_before - len(feat))
R["model_first"] = str(feat.index.min().date())
R["model_last"] = str(feat.index.max().date())
assert len(feat) >= 90

# Sızıntı testleri: her geçmiş özellik, yalnızca hedef tarihten önceki günlerden yeniden hesaplanır.
leak_checks = {}
for d in feat.index:
    past = y[y.index < d]
    exp = {"lag_1": past.iloc[-1], "lag_7": past.iloc[-7], "roll3_mean": past.iloc[-3:].mean(),
           "roll7_mean": past.iloc[-7:].mean(), "roll7_std": past.iloc[-7:].std(),
           "roll7_max": past.iloc[-7:].max()}
    for k, v in exp.items():
        leak_checks.setdefault(k, 0)
        leak_checks[k] += int(not np.isclose(feat.at[d, k], v))
    for c in PREV_SRC:
        prev_day = d - pd.Timedelta("1D")
        leak_checks.setdefault(f"prev_{c}", 0)
        leak_checks[f"prev_{c}"] += int(not np.isclose(feat.at[d, f"prev_{c}"], valid.at[prev_day, c]))
R["leak_check_mismatches"] = int(sum(leak_checks.values()))
R["leak_check_features"] = len(leak_checks)
assert R["leak_check_mismatches"] == 0
# İkinci kontrol: hedefi kaydırınca (gelecek bilgisi) ilişki artmamalı; lag_1 korelasyonu "makul" olmalı.
R["corr_lag1"] = round(float(feat["lag_1"].corr(feat["daily_energy_kwh"])), 3)
R["corr_lag7"] = round(float(feat["lag_7"].corr(feat["daily_energy_kwh"])), 3)
R["corr_roll7"] = round(float(feat["roll7_mean"].corr(feat["daily_energy_kwh"])), 3)
R["max_abs_corr_any_feature"] = round(float(
    feat.drop(columns=["daily_energy_kwh"]).corrwith(feat["daily_energy_kwh"]).abs().max()), 3)

CAL = ["dow", "is_weekend", "is_holiday", "is_off_day", "month"]
LAG = ["lag_1", "lag_7", "roll3_mean", "roll7_mean", "roll7_std", "roll7_max"]
WX = [f"prev_{c}" for c in PREV_SRC]
ORACLE = [f"oracle_{c}" for c in SAMEDAY_SRC]
FEATURE_SETS = {
    "A_takvim_gecmis": CAL + LAG,
    "B_takvim_gecmis_hava": CAL + LAG + WX,
    "C_B_arti_ayni_gun_hava": CAL + LAG + WX + ORACLE,
}

# Korelasyon ısı haritası (ek şekil)
cm_cols = ["daily_energy_kwh"] + LAG + ["prev_t_out_mean", "prev_hdd18", "prev_lights_kwh", "prev_rh_out_mean",
                                        "prev_t_in_out_diff", "is_off_day"]
cm = feat[cm_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm_cols)))
ax.set_xticklabels(cm_cols, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(cm_cols)))
ax.set_yticklabels(cm_cols, fontsize=8)
for i in range(len(cm_cols)):
    for j in range(len(cm_cols)):
        ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
plt.colorbar(im, fraction=0.046)
ax.set_title("Şekil 7 - Özellikler ve hedef arasındaki Spearman korelasyonları")
savefig("fig07_korelasyon.png")

# Şekil 8: dün vs bugün
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(feat["lag_1"], feat["daily_energy_kwh"], s=16, alpha=0.75)
axes[0].set_xlabel("Önceki gün (kWh)")
axes[0].set_ylabel("Hedef gün (kWh)")
axes[0].set_title(f"lag_1, Pearson r = {R['corr_lag1']:.2f}")
axes[1].scatter(feat["lag_7"], feat["daily_energy_kwh"], s=16, alpha=0.75, color="#55A868")
axes[1].set_xlabel("7 gün önce (kWh)")
axes[1].set_title(f"lag_7, Pearson r = {R['corr_lag7']:.2f}")
for ax in axes:
    lim = [feat["daily_energy_kwh"].min() * 0.9, feat["daily_energy_kwh"].max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
fig.suptitle("Şekil 8 - Geçmiş tüketimin ertesi günü açıklama gücü", y=1.02)
savefig("fig08_gecikme_iliskisi.png")

# %% [markdown]
# ## 6. Kronolojik bölme

# %%
n = len(feat)
n_train = int(round(n * 0.68))
n_val = int(round(n * 0.16))
train = feat.iloc[:n_train]
val = feat.iloc[n_train:n_train + n_val]
test = feat.iloc[n_train + n_val:]
assert train.index.max() < val.index.min() < val.index.max() < test.index.min()
R["split"] = {name: {"n": int(len(df_)), "start": str(df_.index.min().date()), "end": str(df_.index.max().date()),
                     "share": round(len(df_) / n, 3), "mean_kwh": round(float(df_["daily_energy_kwh"].mean()), 3),
                     "off_days": int(df_["is_off_day"].sum())}
              for name, df_ in [("train", train), ("val", val), ("test", test)]}

# Yüksek / düşük tüketim eşikleri yalnızca eğitim döneminden
HIGH_THR = float(train["daily_energy_kwh"].quantile(0.75))
LOW_THR = float(train["daily_energy_kwh"].quantile(0.25))
R["high_threshold"] = round(HIGH_THR, 3)
R["low_threshold"] = round(LOW_THR, 3)


# %% [markdown]
# ## 7. Metrikler ve modeller

# %%
def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true  # pozitif = fazla tahmin
    out = {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(y_true))),
        "bias": float(np.mean(err)),
    }
    hi = y_true >= HIGH_THR
    lo = y_true <= LOW_THR
    out["MAE_high"] = float(np.mean(np.abs(err[hi]))) if hi.any() else np.nan
    out["bias_high"] = float(np.mean(err[hi])) if hi.any() else np.nan
    out["n_high"] = int(hi.sum())
    out["MAE_low"] = float(np.mean(np.abs(err[lo]))) if lo.any() else np.nan
    out["bias_low"] = float(np.mean(err[lo])) if lo.any() else np.nan
    out["n_low"] = int(lo.sum())
    return out


def make_pipeline(model, cols):
    num = [c for c in cols if c != "dow"]
    cat = [c for c in cols if c == "dow"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    return Pipeline([("pre", pre), ("model", model)])


experiments = []


def log_exp(name, fset, params, fit_s, m, extra=None):
    row = {"model": name, "ozellik_seti": fset, "n_ozellik": len(FEATURE_SETS.get(fset, [])),
           "hiperparametre": json.dumps(params, ensure_ascii=False), "egitim_suresi_s": round(fit_s, 4)}
    row.update({f"val_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    if extra:
        row.update(extra)
    experiments.append(row)


# Naif baseline'lar
for bname, col in [("Naive_dun (lag_1)", "lag_1"), ("Naive_gecen_hafta (lag_7)", "lag_7")]:
    t0 = time.perf_counter()
    pred = val[col].values
    log_exp(bname, "-", {}, time.perf_counter() - t0, metrics(val["daily_energy_kwh"], pred))
base_val = {e["model"]: e["val_MAE"] for e in experiments}
BASELINE_NAME = min(base_val, key=base_val.get)
R["baseline_choice"] = BASELINE_NAME
R["baseline_val_mae"] = round(base_val[BASELINE_NAME], 3)

# Sınırlı hiperparametre aramaları (yalnızca eğitim -> doğrulama)
GRIDS = {
    "Ridge": [{"alpha": a} for a in [0.3, 1, 3, 10, 30, 100]],
    "ElasticNet": [{"alpha": a, "l1_ratio": l} for a in [0.03, 0.1, 0.3] for l in [0.2, 0.5, 0.8]],
    "HistGradientBoosting": [{"learning_rate": lr, "max_depth": md, "min_samples_leaf": ml, "max_iter": 200,
                              "l2_regularization": 1.0}
                             for lr in [0.03, 0.1] for md in [2, 3] for ml in [5, 10]],
    "RandomForest": [{"n_estimators": 300, "max_depth": md, "min_samples_leaf": ml, "max_features": 0.5}
                     for md in [3, 6] for ml in [3, 6]],
}


def build(name, params):
    if name == "Ridge":
        return Ridge(**params)
    if name == "ElasticNet":
        return ElasticNet(max_iter=20000, **params)
    if name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(random_state=SEED, **params)
    return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)


best = {}
for fset, cols in FEATURE_SETS.items():
    for mname, grid in GRIDS.items():
        for params in grid:
            pipe = make_pipeline(build(mname, params), cols)
            t0 = time.perf_counter()
            pipe.fit(train[cols], train["daily_energy_kwh"])
            fit_s = time.perf_counter() - t0
            m = metrics(val["daily_energy_kwh"], pipe.predict(val[cols]))
            log_exp(mname, fset, params, fit_s, m)
            key = (mname, fset)
            if key not in best or m["MAE"] < best[key]["m"]["MAE"]:
                best[key] = {"params": params, "m": m, "fit_s": fit_s}

exp_df = pd.DataFrame(experiments)
exp_df["val_iyilesme_baseline_%"] = (1 - exp_df["val_MAE"] / base_val[BASELINE_NAME]) * 100
exp_df.to_csv(TAB / "deney_tablosu_tum.csv", index=False)

# Her model/özellik seti için en iyi ayar + genişleyen pencere (TimeSeriesSplit) kontrolü
trval = pd.concat([train, val])
tss = TimeSeriesSplit(n_splits=5, test_size=8)
summary_rows = []
for (mname, fset), b in best.items():
    cols = FEATURE_SETS[fset]
    cv_mae = []
    for tr_idx, te_idx in tss.split(trval):
        p = make_pipeline(build(mname, b["params"]), cols)
        p.fit(trval.iloc[tr_idx][cols], trval.iloc[tr_idx]["daily_energy_kwh"])
        cv_mae.append(np.mean(np.abs(p.predict(trval.iloc[te_idx][cols]) - trval.iloc[te_idx]["daily_energy_kwh"])))
    summary_rows.append({"model": mname, "ozellik_seti": fset, "en_iyi_hiperparametre": json.dumps(b["params"]),
                         "egitim_suresi_s": round(b["fit_s"], 4),
                         "val_MAE": round(b["m"]["MAE"], 3), "val_RMSE": round(b["m"]["RMSE"], 3),
                         "val_WAPE_%": round(b["m"]["WAPE"] * 100, 1), "val_bias": round(b["m"]["bias"], 3),
                         "val_MAE_yuksek": round(b["m"]["MAE_high"], 3), "val_bias_yuksek": round(b["m"]["bias_high"], 3),
                         "tscv_MAE": round(float(np.mean(cv_mae)), 3),
                         "val_iyilesme_%": round((1 - b["m"]["MAE"] / base_val[BASELINE_NAME]) * 100, 1)})
for e in experiments[:2]:
    cv_mae = []
    col = "lag_1" if "lag_1" in e["model"] else "lag_7"
    for _, te_idx in tss.split(trval):
        cv_mae.append(np.mean(np.abs(trval.iloc[te_idx][col] - trval.iloc[te_idx]["daily_energy_kwh"])))
    summary_rows.append({"model": e["model"], "ozellik_seti": "-", "en_iyi_hiperparametre": "-", "egitim_suresi_s": 0.0,
                         "val_MAE": round(e["val_MAE"], 3), "val_RMSE": round(e["val_RMSE"], 3),
                         "val_WAPE_%": round(e["val_WAPE"] * 100, 1), "val_bias": round(e["val_bias"], 3),
                         "val_MAE_yuksek": round(e["val_MAE_high"], 3), "val_bias_yuksek": round(e["val_bias_high"], 3),
                         "tscv_MAE": round(float(np.mean(cv_mae)), 3),
                         "val_iyilesme_%": round((1 - e["val_MAE"] / base_val[BASELINE_NAME]) * 100, 1)})
summary = pd.DataFrame(summary_rows).sort_values("val_MAE").reset_index(drop=True)
summary.to_csv(TAB / "deney_tablosu_ozet.csv", index=False)
R["experiment_summary"] = summary.to_dict(orient="records")
R["n_experiments"] = int(len(experiments))

# %% [markdown]
# ## 8. Model seçimi (test setine bakmadan)
# Kural: Ana adaylar üretimde bilinebilen özellik setleriyle (A, B) kurulan modellerdir.
# Önce doğrulama MAE ile TimeSeriesSplit MAE'nin ortalaması en düşük aday bulunur.
# Ridge/ElasticNet bu adaydan en fazla %3 kötüyse açıklanabilirlik için doğrusal model seçilir.
# C seti (aynı gün hava) yalnızca "hava tahmini değer katar mı" sorusu için raporlanır.

# %%
cand = summary[summary["ozellik_seti"].isin(["A_takvim_gecmis", "B_takvim_gecmis_hava"])].copy()
cand["skor"] = (cand["val_MAE"] + cand["tscv_MAE"]) / 2
cand = cand.sort_values("skor")
top = cand.iloc[0]
lin = cand[cand["model"].isin(["Ridge", "ElasticNet"])].iloc[0]
chosen = lin if lin["skor"] <= top["skor"] * 1.03 else top
R["selection_rule"] = "ortalama(val_MAE, tscv_MAE); doğrusal model en iyiden en fazla %3 kötüyse doğrusal tercih"
R["selection_top"] = {"model": top["model"], "set": top["ozellik_seti"], "skor": round(float(top["skor"]), 3)}
R["selection_best_linear"] = {"model": lin["model"], "set": lin["ozellik_seti"], "skor": round(float(lin["skor"]), 3)}
R["chosen"] = {"model": chosen["model"], "set": chosen["ozellik_seti"], "params": json.loads(chosen["en_iyi_hiperparametre"]),
               "val_MAE": float(chosen["val_MAE"]), "tscv_MAE": float(chosen["tscv_MAE"])}
R["candidate_ranking"] = cand[["model", "ozellik_seti", "val_MAE", "tscv_MAE", "skor"]].round(3).to_dict(orient="records")

# Hava/aydınlatma sorusu (Q3) için doğrulama karşılaştırması
q3 = summary[summary["ozellik_seti"] != "-"].pivot_table(index="model", columns="ozellik_seti",
                                                           values=["val_MAE", "tscv_MAE"])
q3.to_csv(TAB / "ozellik_seti_karsilastirma.csv")
R["q3_table"] = {f"{a}|{b}": {m: round(float(v), 3) for m, v in q3[(a, b)].items()} for a, b in q3.columns}

# Doğrulama artıklarından tahmin aralığı (eğitimle fit edilmiş seçilmiş model)
CH_COLS = FEATURE_SETS[R["chosen"]["set"]]
p_val = make_pipeline(build(R["chosen"]["model"], R["chosen"]["params"]), CH_COLS)
p_val.fit(train[CH_COLS], train["daily_energy_kwh"])
val_res = val["daily_energy_kwh"].values - p_val.predict(val[CH_COLS])
# TSCV artıkları da eklenir ki aralık 21 güne dayanmasın
cv_res = []
for tr_idx, te_idx in tss.split(trval):
    p = make_pipeline(build(R["chosen"]["model"], R["chosen"]["params"]), CH_COLS)
    p.fit(trval.iloc[tr_idx][CH_COLS], trval.iloc[tr_idx]["daily_energy_kwh"])
    cv_res.extend(trval.iloc[te_idx]["daily_energy_kwh"].values - p.predict(trval.iloc[te_idx][CH_COLS]))
pool = np.concatenate([val_res, np.array(cv_res)])
PI_LO, PI_HI = np.quantile(pool, [0.10, 0.90])
R["pi80"] = [round(float(PI_LO), 3), round(float(PI_HI), 3)]
R["pi_residual_n"] = int(len(pool))

# %% [markdown]
# ## 9. Final test (tek sefer)
# Seçilen model, seçilen hiperparametrelerle eğitim + doğrulama dönemine yeniden fit edilir
# (ön işleme dahil, test verisi görülmeden). Ardından test seti bir kez tahmin edilir.

# %%
final = make_pipeline(build(R["chosen"]["model"], R["chosen"]["params"]), CH_COLS)
t0 = time.perf_counter()
final.fit(trval[CH_COLS], trval["daily_energy_kwh"])
R["final_fit_s"] = round(time.perf_counter() - t0, 4)
test_pred = final.predict(test[CH_COLS])
yt = test["daily_energy_kwh"].values

m_test = metrics(yt, test_pred)
m_n1 = metrics(yt, test["lag_1"].values)
m_n7 = metrics(yt, test["lag_7"].values)
base_test = m_n1 if BASELINE_NAME.startswith("Naive_dun") else m_n7
R["test_metrics"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m_test.items()}
R["test_naive1"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m_n1.items()}
R["test_naive7"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m_n7.items()}
R["test_improve_vs_baseline_mae_%"] = round((1 - m_test["MAE"] / base_test["MAE"]) * 100, 1)
R["test_improve_vs_baseline_rmse_%"] = round((1 - m_test["RMSE"] / base_test["RMSE"]) * 100, 1)
R["test_improve_vs_naive1_mae_%"] = round((1 - m_test["MAE"] / m_n1["MAE"]) * 100, 1)
R["test_improve_vs_naive7_mae_%"] = round((1 - m_test["MAE"] / m_n7["MAE"]) * 100, 1)
R["test_mean_actual"] = round(float(yt.mean()), 3)
# Ek referans (seçimde kullanılmadı): son 7 günün ortalaması ve eğitim+doğrulama ortalaması (sabit)
m_r7 = metrics(yt, test["roll7_mean"].values)
m_const = metrics(yt, np.full(len(yt), trval["daily_energy_kwh"].mean()))
R["test_roll7_ref"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m_r7.items()}
R["test_const_ref"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m_const.items()}
R["val_roll7_ref_mae"] = round(float(np.mean(np.abs(val["roll7_mean"] - val["daily_energy_kwh"]))), 3)
R["test_pi80_coverage"] = round(float(np.mean((yt >= test_pred + PI_LO) & (yt <= test_pred + PI_HI))), 3)

# Kıyas için: diğer en iyi modellerin testteki sonuçları (seçimi değiştirmez, yalnızca bilgi)
others = []
for (mname, fset), b in best.items():
    if fset == "C_B_arti_ayni_gun_hava":
        continue
    cols = FEATURE_SETS[fset]
    p = make_pipeline(build(mname, b["params"]), cols)
    p.fit(trval[cols], trval["daily_energy_kwh"])
    mm = metrics(yt, p.predict(test[cols]))
    others.append({"model": mname, "ozellik_seti": fset, "test_MAE": round(mm["MAE"], 3), "test_RMSE": round(mm["RMSE"], 3),
                   "test_WAPE_%": round(mm["WAPE"] * 100, 1)})
pd.DataFrame(others).to_csv(TAB / "test_bilgi_amacli_diger_modeller.csv", index=False)
R["test_other_models"] = others

res = test[["daily_energy_kwh", "lag_1", "lag_7", "roll7_mean", "dow", "is_off_day", "is_holiday",
            "prev_t_out_mean", "prev_lights_kwh"]].copy()
res["tahmin"] = test_pred
res["hata"] = res["tahmin"] - res["daily_energy_kwh"]
res["mutlak_hata"] = res["hata"].abs()
res["naive_tahmin"] = test["lag_1"] if BASELINE_NAME.startswith("Naive_dun") else test["lag_7"]
res["pi_alt"] = res["tahmin"] + PI_LO
res["pi_ust"] = res["tahmin"] + PI_HI
res.round(3).to_csv(TAB / "test_tahminleri.csv")
top5 = res.sort_values("mutlak_hata", ascending=False).head(5)
R["top5_errors"] = [{"date": str(d.date()), "gun": d.day_name(), "gercek": round(float(x.daily_energy_kwh), 2),
                     "tahmin": round(float(x.tahmin), 2), "hata": round(float(x.hata), 2),
                     "tatil_hs": int(x.is_off_day)} for d, x in top5.iterrows()]
# Yüksek tüketim günleri dönemsel olarak
res["yuksek"] = res["daily_energy_kwh"] >= HIGH_THR
R["test_high_days"] = int(res["yuksek"].sum())
R["test_high_underpredicted"] = int((res.loc[res["yuksek"], "hata"] < 0).sum())
R["test_corr_error_actual"] = round(float(np.corrcoef(res["hata"], res["daily_energy_kwh"])[0, 1]), 3)
half = len(res) // 2
R["test_bias_first_half"] = round(float(res["hata"].iloc[:half].mean()), 3)
R["test_bias_second_half"] = round(float(res["hata"].iloc[half:].mean()), 3)
R["test_bias_offdays"] = round(float(res.loc[res["is_off_day"] == 1, "hata"].mean()), 3)
R["test_bias_workdays"] = round(float(res.loc[res["is_off_day"] == 0, "hata"].mean()), 3)
R["test_n_offdays"] = int(res["is_off_day"].sum())

# Doğrulama döneminde de yüksek günler hatası (iş sorusu 5 için daha fazla örnek)
val_pred_full = p_val.predict(val[CH_COLS])
both = pd.DataFrame({"y": np.concatenate([val["daily_energy_kwh"].values, yt]),
                     "p": np.concatenate([val_pred_full, test_pred])})
both["e"] = both["p"] - both["y"]
hi = both["y"] >= HIGH_THR
R["valtest_high_n"] = int(hi.sum())
R["valtest_high_bias"] = round(float(both.loc[hi, "e"].mean()), 3)
R["valtest_high_under_share"] = round(float((both.loc[hi, "e"] < 0).mean()), 3)

# %% [markdown]
# ## 10. Hata grafikleri

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
ax = axes[0]
ax.plot(res.index, res["daily_energy_kwh"], marker="o", ms=4, label="Gerçek")
ax.plot(res.index, res["tahmin"], marker="s", ms=4, label=f"Tahmin ({R['chosen']['model']})")
ax.plot(res.index, res["naive_tahmin"], ls=":", color="gray", label="Naif baseline")
ax.fill_between(res.index, res["pi_alt"], res["pi_ust"], color="#DD8452", alpha=0.2, label="%80 aralık")
ax.axhline(HIGH_THR, color="#C44E52", ls="--", lw=1, label="Yüksek tüketim eşiği")
ax.set_ylabel("kWh / gün")
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5)
ax.tick_params(axis="x", rotation=30)
ax.set_title("Test dönemi: gerçek ve tahmin")
ax = axes[1]
ax.scatter(res["daily_energy_kwh"], res["tahmin"], s=25)
lim = [min(res["daily_energy_kwh"].min(), res["tahmin"].min()) * 0.9,
       max(res["daily_energy_kwh"].max(), res["tahmin"].max()) * 1.05]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("Gerçek (kWh)")
ax.set_ylabel("Tahmin (kWh)")
ax.set_title("Gerçek - tahmin")
fig.suptitle("Şekil 9 - Final test: actual-versus-predicted", y=1.02)
savefig("fig09_gercek_tahmin.png")

fig, ax = plt.subplots(figsize=(11, 3.6))
cols_ = np.where(res["hata"] >= 0, "#4C72B0", "#C44E52")
ax.bar(res.index, res["hata"], color=cols_)
ax.axhline(0, color="black", lw=1)
ax.axhline(res["hata"].mean(), color="gray", ls="--", lw=1, label=f"Ortalama hata = {res['hata'].mean():+.2f} kWh")
for d in res.index[res["is_off_day"] == 1]:
    ax.axvspan(d - pd.Timedelta("12h"), d + pd.Timedelta("12h"), color="gray", alpha=0.12)
ax.set_ylabel("Tahmin - gerçek (kWh)")
ax.set_title("Şekil 10 - Zaman içinde hata (mavi: fazla tahmin, kırmızı: eksik tahmin; gri bant: hafta sonu/tatil)")
ax.legend()
savefig("fig10_zaman_icinde_hata.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
all_err = np.concatenate([val_pred_full - val["daily_energy_kwh"].values, res["hata"].values])
axes[0].hist(res["hata"], bins=10, color="#4C72B0", edgecolor="white", alpha=0.8, label="Test")
axes[0].axvline(0, color="black", lw=1)
axes[0].set_xlabel("Tahmin - gerçek (kWh)")
axes[0].set_ylabel("Gün sayısı")
axes[0].set_title("Test hata dağılımı")
axes[1].scatter(both["y"], both["e"], s=20, c=np.r_[np.zeros(len(val)), np.ones(len(res))], cmap="coolwarm")
axes[1].axhline(0, color="black", lw=1)
axes[1].axvline(HIGH_THR, color="#C44E52", ls="--", lw=1)
axes[1].set_xlabel("Gerçek tüketim (kWh)")
axes[1].set_ylabel("Hata (kWh)")
axes[1].set_title("Hata ve tüketim seviyesi (mavi: doğrulama, kırmızı: test)")
fig.suptitle("Şekil 11 - Hata dağılımı", y=1.02)
savefig("fig11_hata_dagilimi.png")

# Doğrulama karşılaştırma grafiği
plot_s = summary.copy()
plot_s["etiket"] = plot_s["model"] + " | " + plot_s["ozellik_seti"].str.split("_").str[0]
plot_s = plot_s.sort_values("val_MAE", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5.5))
yy = np.arange(len(plot_s))
ax.barh(yy - 0.2, plot_s["val_MAE"], height=0.4, label="Doğrulama MAE")
ax.barh(yy + 0.2, plot_s["tscv_MAE"], height=0.4, label="TimeSeriesSplit MAE")
ax.set_yticks(yy)
ax.set_yticklabels(plot_s["etiket"], fontsize=8)
ax.set_xlabel("MAE (kWh)")
ax.set_title("Şekil 12 - Doğrulama sonuçları\n(A: takvim+geçmiş, B: +önceki gün hava, C: +aynı gün hava)")
ax.legend(loc="lower right")
savefig("fig12_model_karsilastirma.png")

# %% [markdown]
# ## 11. Özellik etkisi ve vaka incelemeleri

# %%
pi = permutation_importance(final, test[CH_COLS], yt, n_repeats=50, random_state=SEED,
                            scoring="neg_mean_absolute_error")
imp = pd.DataFrame({"ozellik": CH_COLS, "onem_mae_artisi": pi.importances_mean, "std": pi.importances_std})
imp = imp.sort_values("onem_mae_artisi", ascending=False)
imp.round(4).to_csv(TAB / "permutation_importance.csv", index=False)
R["perm_importance"] = imp.head(10).round(3).to_dict(orient="records")
# Eğitim+doğrulama üzerinde de (daha çok gün) - yorum için ikinci görüş
pi2 = permutation_importance(final, trval[CH_COLS], trval["daily_energy_kwh"], n_repeats=30, random_state=SEED,
                             scoring="neg_mean_absolute_error")
imp2 = pd.DataFrame({"ozellik": CH_COLS, "onem": pi2.importances_mean}).sort_values("onem", ascending=False)
R["perm_importance_trainval"] = imp2.head(10).round(3).to_dict(orient="records")

fig, ax = plt.subplots(figsize=(8, 5))
top_imp = imp.head(12).iloc[::-1]
ax.barh(top_imp["ozellik"], top_imp["onem_mae_artisi"], xerr=top_imp["std"], color="#4C72B0")
ax.set_xlabel("Karıştırıldığında MAE artışı (kWh)")
ax.set_title("Şekil 13 - Permutation importance (test dönemi)")
savefig("fig13_ozellik_onemi.png")

coef_info = None
model_obj = final.named_steps["model"]
if hasattr(model_obj, "coef_"):
    names = final.named_steps["pre"].get_feature_names_out()
    coef = pd.DataFrame({"ozellik": [n.split("__", 1)[1] for n in names], "katsayi": model_obj.coef_})
    coef["mutlak"] = coef["katsayi"].abs()
    coef = coef.sort_values("mutlak", ascending=False)
    coef.round(4).to_csv(TAB / "model_katsayilari.csv", index=False)
    R["coefficients"] = coef.head(15)[["ozellik", "katsayi"]].round(3).to_dict(orient="records")
    R["intercept"] = round(float(model_obj.intercept_), 3)
    coef_info = coef

# Vakalar
# Aynı gün iki vakaya düşerse sıradaki gün alınır (4 ayrı gün incelenir)
orders = [
    ("en_yuksek_tuketim", res["daily_energy_kwh"].sort_values(ascending=False).index),
    ("en_dusuk_tuketim", res["daily_energy_kwh"].sort_values().index),
    ("en_buyuk_negatif_hata", res["hata"].sort_values().index),
    ("en_buyuk_pozitif_hata", res["hata"].sort_values(ascending=False).index),
]
cases, used = {}, set()
for label, idx in orders:
    d = next(x for x in idx if x not in used)
    cases[label] = d
    used.add(d)
R["case_overlap_note"] = {
    "en_dusuk_tuketim_ayni_zamanda_en_buyuk_pozitif_hata": bool(res["daily_energy_kwh"].idxmin() == res["hata"].idxmax()),
    "en_yuksek_tuketim_ayni_zamanda_en_buyuk_negatif_hata": bool(res["daily_energy_kwh"].idxmax() == res["hata"].idxmin()),
}

# Yerel açıklama: her özelliği eğitim+doğrulama medyanına çekince tahmin ne kadar değişiyor?
med = trval[CH_COLS].median()


def local_effect(row_df):
    base_pred = final.predict(row_df)[0]
    eff = {}
    for c in CH_COLS:
        alt = row_df.copy()
        alt[c] = med[c]
        eff[c] = base_pred - final.predict(alt)[0]
    return pd.Series(eff).sort_values(key=np.abs, ascending=False)


case_out = {}
Xt = final.named_steps["pre"].transform(test[CH_COLS])
names = [n.split("__", 1)[1] for n in final.named_steps["pre"].get_feature_names_out()]
for label, d in cases.items():
    row = res.loc[d]
    info = {"date": str(d.date()), "gun": d.day_name(), "gercek": round(float(row.daily_energy_kwh), 2),
            "tahmin": round(float(row.tahmin), 2), "hata": round(float(row.hata), 2),
            "lag_1": round(float(row.lag_1), 2), "lag_7": round(float(row.lag_7), 2),
            "roll7_mean": round(float(row.roll7_mean), 2), "is_off_day": int(row.is_off_day),
            "is_holiday": int(row.is_holiday), "prev_t_out_mean": round(float(row.prev_t_out_mean), 1),
            "prev_lights_kwh": round(float(row.prev_lights_kwh), 3)}
    if coef_info is not None:
        i = test.index.get_loc(d)
        contrib = pd.Series(Xt[i] * model_obj.coef_, index=names).sort_values(key=np.abs, ascending=False)
        info["katki_top4"] = {k: round(float(v), 2) for k, v in contrib.head(4).items()}
    info["yerel_etki_top4"] = {k: round(float(v), 2) for k, v in local_effect(test.loc[[d], CH_COLS]).head(4).items()}
    info["roll7_max"] = round(float(test.at[d, "roll7_max"]), 2)
    info["roll7_std"] = round(float(test.at[d, "roll7_std"]), 2)
    case_out[label] = info
R["trval_medians"] = {c: round(float(med[c]), 2) for c in CH_COLS}
R["cases"] = case_out

# Vaka şekli: test dönemi, vakalar işaretli
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(res.index, res["daily_energy_kwh"], marker="o", ms=3, label="Gerçek")
ax.plot(res.index, res["tahmin"], marker="s", ms=3, label="Tahmin")
mk = {"en_yuksek_tuketim": ("^", "En yüksek tüketim"), "en_dusuk_tuketim": ("v", "En düşük tüketim"),
      "en_buyuk_pozitif_hata": ("P", "En büyük fazla tahmin"), "en_buyuk_negatif_hata": ("X", "En büyük eksik tahmin")}
for k, d in cases.items():
    ax.scatter([d], [res.at[d, "daily_energy_kwh"]], s=140, marker=mk[k][0], zorder=4, label=mk[k][1])
ax.set_ylabel("kWh / gün")
ax.legend(fontsize=8, ncol=3)
ax.set_title("Şekil 14 - Vaka incelemesi yapılan günler")
savefig("fig14_vakalar.png")

# %% [markdown]
# ## 12. Kayıt

# %%
daily.round(4).to_csv(TAB / "gunluk_tablo_tum_gunler.csv")
feat.round(4).to_csv(TAB / "model_tablosu.csv")
R["generated_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
import sklearn, matplotlib as mpl  # noqa: E402
R["versions"] = {"python": __import__("sys").version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                 "scikit-learn": sklearn.__version__, "matplotlib": mpl.__version__}
with open(ROOT / "outputs" / "results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
print("Tamamlandı. Geçerli gün:", R["n_valid_days"], "| Model satırı:", R["n_model_rows"],
      "| Seçilen:", R["chosen"]["model"], R["chosen"]["set"], "| Test MAE:", R["test_metrics"]["MAE"])
