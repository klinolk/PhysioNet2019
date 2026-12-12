import pandas as pd
from param import load_raw
from eventlog import build_event_log

lm = pd.read_pickle("landmark.pkl")
ev = build_event_log(load_raw(), lm.index)
X_counts = (
    pd.crosstab(ev["patient_id"], ev["activity"])
    .drop(columns=["start", "end"], errors="ignore")
    .reindex(lm.index)
    .fillna(0)
    .astype(float)
)
X_counts.to_pickle("X_counts.pkl")
print("X_counts:", X_counts.shape, "\nпропусков:", int(X_counts.isna().sum().sum()))