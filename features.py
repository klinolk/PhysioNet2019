"""
признаки на окне истории для landmark-выборки
time-invariant (X_ti.pkl)
агрегаты поведения по состояниям (X_beh.pkl)
"""
import numpy as np
import pandas as pd

from param import H, LANDMARK_PATH, load_raw, window_flags

raw = load_raw()
lm = pd.read_pickle(LANDMARK_PATH)
ids = lm.index
train_mask = (lm["split"] == "train").to_numpy()

# time-invariant
stat = raw.groupby("patient_id")[["Age", "Gender", "HospAdmTime", "Unit1", "Unit2"]].first().reindex(ids)
stat["unit"] = np.select([stat["Unit1"] == 1, stat["Unit2"] == 1], ["unit1", "unit2"], "unknown")
stat["hospital"] = lm["hospital"]
for c in ["Age", "HospAdmTime"]:
    stat[c] = stat[c].fillna(stat.loc[train_mask, c].median())      # медиана только по train
stat["Gender"] = stat["Gender"].fillna(stat.loc[train_mask, "Gender"].mode()[0])
X_ti = pd.get_dummies(stat[["Age", "Gender", "HospAdmTime", "hospital", "unit"]],
                      columns=["hospital", "unit"], drop_first=True).astype(float)

# агрегаты поведения
w, flags, n_meas = window_flags(raw, ids)
agg = pd.DataFrame(index=ids)
for s in flags.columns:
    agg["hours_" + s] = flags[s].groupby(w["patient_id"]).sum().reindex(ids)
    first = w.loc[flags[s], :].groupby("patient_id")["ICULOS"].min()
    agg["tfirst_" + s] = first.reindex(ids).fillna(H + 1)

w["state"] = np.minimum(flags.sum(axis=1), 3).astype(int)
w["new_run"] = w.groupby("patient_id")["state"].diff().fillna(1).ne(0)
w["run"] = w.groupby("patient_id")["new_run"].cumsum()
runs = w.groupby(["patient_id", "run"]).agg(state=("state", "first"), dur=("ICULOS", "size")).reset_index()
for k in range(4):
    rk = runs[runs["state"] == k].groupby("patient_id")["dur"]
    agg[f"hours_state{k}"] = rk.sum().reindex(ids).fillna(0)
    agg[f"mean_dwell_state{k}"] = rk.mean().reindex(ids).fillna(0)
    agg[f"episodes_state{k}"] = rk.size().reindex(ids).fillna(0)
w["prev"] = w.groupby("patient_id")["state"].shift(1)
has_prev = w["prev"].notna()
agg["n_up"] = ((w["state"] > w["prev"]) & has_prev).groupby(w["patient_id"]).sum().reindex(ids).fillna(0)
agg["n_down"] = ((w["state"] < w["prev"]) & has_prev).groupby(w["patient_id"]).sum().reindex(ids).fillna(0)
agg["max_state"] = w.groupby("patient_id")["state"].max().reindex(ids)
agg["last_state"] = w.groupby("patient_id")["state"].last().reindex(ids)
agg["last_run_len"] = runs.groupby("patient_id")["dur"].last().reindex(ids)
agg["obs_hours"] = w.groupby("patient_id").size().reindex(ids).fillna(0)
for k in range(4):
    agg[f"share_state{k}"] = agg[f"hours_state{k}"] / agg["obs_hours"]
X_beh = agg.join(n_meas).astype(float)

print(X_ti.shape, X_ti.isna().sum().sum())
print(X_beh.shape, X_beh.isna().sum().sum())
# проверка что часы по состояниям = строк в окне
print((X_beh[[f"hours_state{k}" for k in range(4)]].sum(axis=1) == X_beh["obs_hours"]).mean())
X_ti.to_pickle("X_ti.pkl")
X_beh.to_pickle("X_beh.pkl")