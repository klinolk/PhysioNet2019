"""
история H часов, горизонт T часов  разбиение 70/30.
исключаем пациентов, у которых в окне истории меньше 6 часовых строк
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from param import H, LANDMARK_PATH, MIN_ROWS, RAW_PATH, T, patient_table

raw = pd.read_pickle(RAW_PATH)
pat = patient_table(raw)

lm = pat[pat["duration"] > H].copy()
rows = raw[raw["ICULOS"] <= H].groupby("patient_id").size()
lm["obs_rows"] = rows.reindex(lm.index).fillna(0).astype(int)
few = lm["obs_rows"] < MIN_ROWS
print("в риске после часа %d: %d\nисключаем пациентов с короткой историей: %d\nпозже с сепсисом: %d"
      % (H, len(lm), few.sum(), lm.loc[few, "event"].sum()))
lm = lm[~few].copy()

t = lm["duration"] - H
lm["time"] = t.clip(upper=T)
# событие ровно в час T цензурирование иначе вес цензурирования G(T)=0 и IAUC падает
lm["event_T"] = ((lm["event"] == 1) & (t < T)).astype(int)

q = pd.qcut(lm["time"], 4, duplicates="drop").astype(str)
strata = lm["event_T"].astype(str) + "_" + lm["hospital"] + "_" + q
_, test_ids = train_test_split(lm.index, test_size=0.3, stratify=strata, random_state=0)
lm["split"] = "train"
lm.loc[test_ids, "split"] = "test"

print(lm.groupby("split").agg(n=("event_T", "size"), events=("event_T", "sum"), mean_time=("time", "mean")))
print(lm.groupby(["split", "hospital"])["event_T"].agg(["size", "sum"]))
lm.to_pickle(LANDMARK_PATH)