from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index

from param import H, VIT, load_raw, patient_table, state_flags

Path("eda_out").mkdir(exist_ok=True)
raw = load_raw()

STATIC = ["Age", "Gender", "HospAdmTime", "Unit1", "Unit2"]
NOT_VARS = ["patient_id", "hospital", "SepsisLabel", "ICULOS"] + STATIC
VARS = [c for c in raw.columns if c not in NOT_VARS]

# таблица пациентов
pat = patient_table(raw)
for c in STATIC:
    pat[c] = raw.groupby("patient_id")[c].first()

print("Время до события")
summ = pat.groupby("hospital").agg(
    n=("event", "size"),
    events=("event", "sum"),
    event_rate=("event", "mean"),
    median_stay_h=("n_hours", "median"),
    max_stay_h=("n_hours", "max"),
)
print(summ.round(3))

print("\nРаспределение (0 - до выписки без сепсиса, 1 - до первой метки сепсиса)")
print(pat.groupby("event")["duration"].describe(percentiles=[.1, .25, .5, .75, .9]).round(1))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for h, dd in pat.groupby("hospital"):
    ax[0].hist(dd["n_hours"].clip(upper=200), bins=50, alpha=.5, label=h)
    KaplanMeierFitter().fit(dd["duration"], dd["event"], label=h).plot_cumulative_density(ax=ax[2])
ax[0].set_title("Длительность пребывания, ч (до 200 ч)")
ax[0].legend()
ax[1].hist(pat.loc[pat["event"] == 1, "duration"].clip(upper=200), bins=50)
ax[1].set_title("Время до первой метки сепсиса, ч")
ax[2].set_title("Накопленная вероятность сепсиса (KM)")
ax[2].set_xlabel("Часы с поступления в ICU")
fig.tight_layout()
fig.savefig(Path("eda_out") / "time_to_event.png", dpi=130)
plt.close(fig)

print("\nСвязи и корреляции\n")

# доля часов с измерением (крайние значения)
miss = raw[VARS].notna().mean().sort_values()
print("10 самых редких переменных (доля часов с измерением):")
print(miss.head(10).round(3).to_string())
print("\n10 самых частых переменных:")
print(miss.tail(10).iloc[::-1].round(3).to_string())

# топ-15 коррелирующих пар
samp = raw[VARS].sample(min(300_000, len(raw)), random_state=0)
corr = samp.corr(method="spearman", min_periods=200)
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
top = upper.reindex(upper.abs().sort_values(ascending=False).index).head(15)
print("\n15 коррелирующих пар переменных:")
print(top.round(3).to_string())

# связь признаков за первые H часов с временем до сепсиса (без утечки из будущего)
at_risk = pat.index[pat["duration"] > H]
lm = pat.loc[at_risk].copy()
lm["t"] = lm["duration"] - H
win = raw[(raw["ICULOS"] <= H) & raw["patient_id"].isin(at_risk)]
feat = win.groupby("patient_id")[VARS].mean()
for c in STATIC:
    feat[c] = lm[c]

rows = []
for v in feat.columns:
    x = feat[v].reindex(lm.index)
    ok = x.notna()
    n_ev = int(lm.loc[ok, "event"].sum())
    if ok.sum() < 500 or n_ev < 30:
        continue
    c = concordance_index(lm.loc[ok, "t"], -x[ok], lm.loc[ok, "event"])
    rows.append((v, ok.mean(), n_ev, c, abs(c - 0.5)))

uni = pd.DataFrame(rows, columns=["variable", "share_known", "events", "c_index", "strength"])
uni = uni.sort_values("strength", ascending=False)
print(
    f"\n15 признаков за первые {H} ч по связи со временем до сепсиса "
    f"(риск-группа: {len(lm)}, событий: {lm['event'].sum()}):"
)
print(uni.head(15).round(3).to_string(index=False))

# время до состояний
print("\nВремя до состояний")
vit = VIT
d = raw[["patient_id", "ICULOS"] + vit].copy()
d[vit] = d.groupby("patient_id")[vit].ffill(limit=6)
d = d.merge(pat[["duration", "event"]], left_on="patient_id", right_index=True)
d = d[d["ICULOS"] < d["duration"] + (1 - d["event"])].reset_index(drop=True)

flags = state_flags(d)

fig, ax = plt.subplots(figsize=(7, 5))
out = []
for s in flags.columns:
    fh = d.loc[flags[s], :].groupby("patient_id")["ICULOS"].min().reindex(pat.index)
    ev = fh.notna().astype(int)
    tm = fh.fillna(pat["duration"])
    kmf = KaplanMeierFitter().fit(tm, ev, label=s)
    kmf.plot_cumulative_density(ax=ax)
    out.append((s, ev.mean(), kmf.median_survival_time_))

ax.set_xlim(0, 100)
ax.set_xlabel("Часы с поступления в ICU")
ax.set_title("Время до первого входа в состояние")
fig.tight_layout()
fig.savefig(Path("eda_out") / "time_to_state.png", dpi=130)
plt.close(fig)

tab = pd.DataFrame(out, columns=["state", "share_ever_reached", "median_time_h"])
print(tab.round(3).to_string(index=False))