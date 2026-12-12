"""
журнал событий для process mining
одна трасса на пациента по окну истории
время события это час окна
одновременные события упорядочены start, затем все *_off, затем все *_on, затем end
"""
import pandas as pd

from param import FIRST_HOUR, FLAGS, H, LANDMARK_PATH, load_raw, window_flags

BASE = pd.Timestamp("2000-01-01")


def build_event_log(raw, ids):
    """Таблица событий patient_id, activity, ts (сортировка по пациенту и времени)"""
    w, flags, _ = window_flags(raw, ids)
    f = flags.copy()
    f["patient_id"] = w["patient_id"].to_numpy()
    f["hour"] = w["ICULOS"].to_numpy()
    f = f.sort_values(["patient_id", "hour"])

    parts = []
    for i, s in enumerate(FLAGS):
        cur = f[s].astype(int)
        prev = cur.groupby(f["patient_id"]).shift(1, fill_value=0)   # до окна признака нет
        for kind, mask, order in (("off", (cur == 0) & (prev == 1), 1 + i),
                                  ("on", (cur == 1) & (prev == 0), 1 + len(FLAGS) + i)):
            ev = f.loc[mask, ["patient_id", "hour"]].copy()
            ev["activity"] = s + "_" + kind
            ev["order"] = order
            parts.append(ev)

    pid = pd.Index(ids)
    start = pd.DataFrame({"patient_id": pid, "hour": FIRST_HOUR, "activity": "start", "order": 0})
    end = pd.DataFrame({"patient_id": pid, "hour": H, "activity": "end", "order": 1 + 2 * len(FLAGS)})
    ev = pd.concat(parts + [start, end], ignore_index=True)
    ev["ts"] = BASE + pd.to_timedelta(ev["hour"], unit="h") + pd.to_timedelta(ev["order"], unit="s")
    return ev.sort_values(["patient_id", "ts"])[["patient_id", "activity", "ts"]].reset_index(drop=True)


if __name__ == "__main__":
    lm = pd.read_pickle(LANDMARK_PATH)
    ev = build_event_log(load_raw(), lm.index)
    per_case = ev.groupby("patient_id").size()
    print("пациентов:", ev["patient_id"].nunique(), "\nсобытий:", len(ev),
          "\nсобытий на пациента: среднее %.1f, медиана %d" % (per_case.mean(), per_case.median()))
    print("\nчастоты активностей:")
    print(ev["activity"].value_counts().to_string())
    variants = ev.groupby("patient_id")["activity"].agg(tuple).value_counts()
    print("\nразных вариантов трасс:", len(variants))
    print("доля пациентов в 10 самых частых вариантах: %.3f" % (variants.head(10).sum() / variants.sum()))
    for v, n in variants.head(5).items():
        print(n, " -> ".join(v))