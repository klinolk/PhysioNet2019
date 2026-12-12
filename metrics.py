"""
метрики survivors + average precision на горизонте с бутстреп-ДИ и парными разностями
"""
import pickle
import warnings

import numpy as np
import pandas as pd
import survivors.constants as cnt
import survivors.metrics as metr
from sklearn.metrics import average_precision_score
from sksurv.nonparametric import CensoringDistributionEstimator

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

N_BOOT = 300
SEED = 0

with open("baselines.pkl", "rb") as f:
    d = pickle.load(f)
times = np.asarray(d["times"], dtype=float)


def to_surv(y):
    out = np.empty(len(y), dtype=[(cnt.CENS_NAME, bool), (cnt.TIME_NAME, float)])
    out[cnt.CENS_NAME] = y["event"]
    out[cnt.TIME_NAME] = y["time"]
    return out


y_tr, y_te = to_surv(d["y_tr"]), to_surv(d["y_te"])

# событие до часа t с IPCW-весами
t = times[-1]
G = CensoringDistributionEstimator().fit(d["y_tr"])
case = y_te[cnt.CENS_NAME] & (y_te[cnt.TIME_NAME] <= t)
ctrl = y_te[cnt.TIME_NAME] > t
used = case | ctrl # учтены через веса цензурированные до t
w = np.zeros(len(y_te))
w[case] = 1 / G.predict_proba(y_te[cnt.TIME_NAME][case])
w[ctrl] = 1 / G.predict_proba(np.array([t]))[0]

METRIC_NAMES = ["IBS", "IPA", "IAUC", "AP", "surv_AUPRC", "surv_AUPRC_event"]


def eval_one(sf, idx=None):
    yt = y_te if idx is None else y_te[idx]
    s = sf if idx is None else sf[idx]
    c = case if idx is None else case[idx]
    u = used if idx is None else used[idx]
    wi = w if idx is None else w[idx]

    try:
        ibs = float(metr.ibs(y_tr, yt, s, times))
        ipa = float(metr.ipa(y_tr, yt, s, times))
        iauc = float(metr.iauc(y_tr, yt, 1 - s, times))
        s_auprc = float(metr.auprc(y_tr, yt, s, times))
        ev_auprc = float(metr.event_auprc(y_tr, yt, s, times))
        if u.sum() == 0 or c[u].sum() == 0:
            ap = np.nan
        else:
            ap = float(average_precision_score(c[u], 1 - s[u, -1], sample_weight=wi[u]))
        return np.array([ibs, ipa, iauc, ap, s_auprc, ev_auprc], dtype=float)
    except Exception:
        return np.full(len(METRIC_NAMES), np.nan, dtype=float)


# общие бутстреп-индексы для всех моделей
rng = np.random.default_rng(SEED)
boot_idx = [rng.integers(0, len(y_te), len(y_te)) for _ in range(N_BOOT)]

point_scores = {}
boot_scores = {}
rows = []

for name, sf in d["sf"].items():
    pt = eval_one(sf)
    bt = np.vstack([eval_one(sf, idx) for idx in boot_idx])
    point_scores[name] = pt
    boot_scores[name] = bt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(bt, [2.5, 97.5], axis=0)

    row = {"model": name}
    for i, m in enumerate(METRIC_NAMES):
        row[m] = pt[i]
        row[f"{m}_lo"] = lo[i]
        row[f"{m}_hi"] = hi[i]
    rows.append(row)

res = pd.DataFrame(rows)
res.to_csv("metrics.csv", index=False)

MAIN = [("IBS", "IBS", 6), ("IAUC", "IAUC", 4), ("surv_AUPRC", "AUPRC", 6)]
EXTRA = [("surv_AUPRC_event", "evAUPRC", 5), ("AP", "AP", 4), ("IPA", "IPA", 4)]


def table(title, cols):
    print("\n" + title)
    for r in rows:
        cells = [f"{label} {r[m]:.{k}f} [{r[m + '_lo']:.{k}f}, {r[m + '_hi']:.{k}f}]" for m, label, k in cols]
        print(f"{r['model']:11s} | " + " | ".join(cells))


table("Метрики (IBS: меньше лучше; IAUC, AUPRC: больше лучше):", MAIN)
table("Дополнительные метрики:", EXTRA)
print("\nвзвешенная доля событий до %d ч (ориентир для AP): %.4f"
      % (t, np.average(case[used], weights=w[used])))
for name, bt in boot_scores.items():
    failed = int(np.isnan(bt).all(axis=1).sum())
    if failed:
        print(f"{name}: не посчитались {failed} из {N_BOOT} бутстреп-выборок")

# парные разности
pairs = [
    ("KM", "Cox_ti"), ("KM", "Cox_beh"), ("KM", "RSF_beh"),
    ("Cox_ti", "Cox_beh"), ("RSF_ti", "RSF_beh"), ("Cox_beh", "RSF_beh"),
    ("Cox_ti", "Cox_petri"), ("Cox_beh", "Cox_petri"),
    ("RSF_ti", "RSF_petri"), ("RSF_beh", "RSF_petri"),
    ("Cox_counts", "Cox_petri"), ("RSF_counts", "RSF_petri"),
    ("Cox_petri", "Cox_ptime"), ("RSF_petri", "RSF_ptime"),
    ("Cox_beh", "Cox_ptime"), ("RSF_beh", "RSF_ptime"),
]

pair_rows = []
for a, b in pairs:
    if a not in boot_scores or b not in boot_scores:
        print(f"пропущена пара {b} - {a}: нет прогнозов модели")
        continue
    d_pt = point_scores[b] - point_scores[a]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(boot_scores[b] - boot_scores[a], [2.5, 97.5], axis=0)
    row = {"pair": f"{b} - {a}"}
    for m, label, _ in MAIN + EXTRA:
        i = METRIC_NAMES.index(m)
        row.update({f"d{label}": d_pt[i], f"d{label}_lo": lo[i], f"d{label}_hi": hi[i]})
    pair_rows.append(row)


def paired_table(title, cols):
    print("\n" + title)
    for r in pair_rows:
        cells = []
        for _, label, k in cols:
            v, l, h = r[f"d{label}"], r[f"d{label}_lo"], r[f"d{label}_hi"]
            mark = "*" if l > 0 or h < 0 else " "
            cells.append(f"d{label} {v:+.{k}f} [{l:+.{k}f}, {h:+.{k}f}]{mark}")
        print(f"{r['pair']:23s} | " + " | ".join(cells))


paired_table("Парные разности b - a, метрики (IBS < 0; IAUC, AUPRC > 0, * = ДИ без нуля):", MAIN)
paired_table("Парные разности b - a, дополнительные метрики > 0:", EXTRA)
pd.DataFrame(pair_rows).to_csv("metrics_paired.csv", index=False)