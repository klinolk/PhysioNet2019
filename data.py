from pathlib import Path
import pandas as pd

def load_dataset(folder, hospital):
    frames = []
    for f in sorted(Path(folder).glob("*.psv")):
        df = pd.read_csv(f, sep="|")
        df["patient_id"] = f"{hospital}_{f.stem}"
        df["hospital"] = hospital
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


raw = pd.concat([load_dataset("training/training_setA", "A"),
                 load_dataset("training/training_setB", "B")], ignore_index=True)
raw.to_pickle("sepsis2019_hourly.pkl")

g = raw.groupby("patient_id")
pat = g.agg(hospital=("hospital", "first"),
            n_hours=("ICULOS", "max"),
            age=("Age", "first"), gender=("Gender", "first"),
            unit1=("Unit1", "first"), unit2=("Unit2", "first"),
            hosp_adm=("HospAdmTime", "first"))

first_pos = raw[raw.SepsisLabel == 1].groupby("patient_id")["ICULOS"].min()
pat["event"] = pat.index.isin(first_pos.index).astype(int)
pat["duration"] = first_pos.reindex(pat.index).fillna(pat["n_hours"])

# Подбор H и T
from lifelines import KaplanMeierFitter
for H in (12, 16, 24):
    r = pat[pat["duration"] > H]
    t = r["duration"] - H
    cens = KaplanMeierFitter().fit(t, event_observed=1 - r["event"])  # событие цензурирование
    print(H, len(r), cens.survival_function_at_times([12, 18, 24, 36, 48]).round(2).to_dict())
