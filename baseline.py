import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import cumulative_dynamic_auc, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv
from param import T

times = np.arange(1, T)
N_BOOT = 200
store = {}

lm = pd.read_pickle("landmark.pkl")
X_ti = pd.read_pickle("X_ti.pkl")
X_beh = pd.read_pickle("X_beh.pkl")
X_counts = pd.read_pickle("X_counts.pkl")
X_petri = pd.read_pickle("X_petri.pkl")
X_ptime = pd.read_pickle("X_petri_time.pkl")

tr = (lm["split"] == "train").to_numpy()
y = Surv.from_arrays(event=lm["event_T"].astype(bool).to_numpy(), time=lm["time"].to_numpy())
y_tr, y_te = y[tr], y[~tr]
print("train: %d пациентов, %d событий\ntest: %d пациентов, %d событий" %
      (tr.sum(), y_tr["event"].sum(), (~tr).sum(), y_te["event"].sum()))

# для Cox убираем почти константные и линейно зависимые столбцы
cox_drop = ["hours_hypoxemia", "tfirst_hypoxemia", "hours_state0", "share_state0",
            "share_state1", "share_state2", "share_state3"]
X_beh_cox = X_beh.drop(columns=cox_drop)


def sf_from_model(model, X):
    """Матрица S(t | x) на сетке times (число пациентов, len(times))"""
    return np.vstack([fn(np.clip(times, fn.domain[0], fn.domain[1]))
                      for fn in model.predict_survival_function(X)])


def metrics(sf, risk, idx=None):
    yt = y_te if idx is None else y_te[idx]
    s = sf if idx is None else sf[idx]
    ibs = integrated_brier_score(y_tr, yt, s, times)
    if risk is None:
        return ibs, np.nan
    r = risk if idx is None else risk[idx]
    return ibs, cumulative_dynamic_auc(y_tr, yt, r, times)[1]


def report(name, sf, risk):
    store[name] = (sf, risk)
    point = metrics(sf, risk)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y_te), len(y_te))
        try:
            boots.append(metrics(sf, risk, idx))
        except ValueError:
            continue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
    row = {"model": name, "IBS": point[0], "IBS_lo": lo[0], "IBS_hi": hi[0],
           "IAUC": point[1], "IAUC_lo": lo[1], "IAUC_hi": hi[1]}
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    return row


rows = []

# KM без признаков
t_km, s_km = kaplan_meier_estimator(y_tr["event"], y_tr["time"])
s_at = np.array([s_km[np.searchsorted(t_km, t, side="right") - 1] if t >= t_km[0] else 1.0
                 for t in times])
rows.append(report("KM", np.tile(s_at, (int((~tr).sum()), 1)), None))

# CoxPH и RSF на каждой группе отдельно
sets = {
    "ti": (X_ti, X_ti),
    "beh": (X_beh_cox, X_beh),
    "counts": (X_counts, X_counts),
    "petri": (X_petri, X_petri),
    "ptime": (X_ptime, X_ptime)
}

for gname, (Xc, Xr) in sets.items():
    sc = StandardScaler().fit(Xc[tr])
    Xtr, Xte = sc.transform(Xc[tr]), sc.transform(Xc[~tr])
    cox = CoxPHSurvivalAnalysis(alpha=10.0).fit(Xtr, y_tr)
    rows.append(report("Cox_" + gname, sf_from_model(cox, Xte), cox.predict(Xte)))

    rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=100, max_features="sqrt",
                               n_jobs=-1, random_state=0).fit(Xr[tr], y_tr)
    rows.append(report("RSF_" + gname, sf_from_model(rsf, Xr[~tr]), rsf.predict(Xr[~tr])))

res = pd.DataFrame(rows)
res.to_csv("baselines.csv", index=False)
print(res.round(6).to_string(index=False))

with open("baselines.pkl", "wb") as f:
    pickle.dump({"times": times, "y_tr": y_tr, "y_te": y_te,
                 "sf": {k: v[0] for k, v in store.items()}}, f)


def paired(a, b, n_boot=1000):
    """Разность метрик моделей на одних и тех же бутстреп-выборках пациентов теста"""
    sfa, ra = store[a]
    sfb, rb = store[b]
    rng = np.random.default_rng(1)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_te), len(y_te))
        try:
            ma, mb = metrics(sfa, ra, idx), metrics(sfb, rb, idx)
        except ValueError:
            continue
        d.append((mb[0] - ma[0], mb[1] - ma[1]))
    d = np.array(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(d, axis=0)
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
    print("%-10s - %-10s | dIBS %+.6f [%+.6f, %+.6f] | dIAUC %+.4f [%+.4f, %+.4f]" %
          (b, a, m[0], lo[0], hi[0], m[1], lo[1], hi[1]))


print("\nПарные разности:")
for a, b in [
    ("KM", "Cox_ti"), ("KM", "Cox_beh"), ("KM", "RSF_beh"),
    ("Cox_ti", "Cox_beh"), ("RSF_ti", "RSF_beh"), ("Cox_beh", "RSF_beh"),
    ("Cox_ti", "Cox_petri"), ("Cox_beh", "Cox_petri"),
    ("RSF_ti", "RSF_petri"), ("RSF_beh", "RSF_petri"),
    ("Cox_counts", "Cox_petri"), ("RSF_counts", "RSF_petri"),
    ("Cox_petri", "Cox_ptime"), ("RSF_petri", "RSF_ptime"),
    ("Cox_beh", "Cox_ptime"), ("RSF_beh", "RSF_ptime"),
]:
    paired(a, b)