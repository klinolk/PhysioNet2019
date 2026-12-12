import pandas as pd

H = 12 # история
T = 24 # горизонт
MIN_ROWS = 6 # минимум часовых строк в окне истории
FIRST_HOUR = 2 # за первый час не было витальных показателей, считаем со второго

VIT = ["HR", "Resp", "Temp", "MAP", "O2Sat"]
FLAGS = ["tachycardia", "tachypnea", "temp_abnormal", "hypotension", "hypoxemia"]

RAW_PATH = "sepsis2019_hourly.pkl"
LANDMARK_PATH = "landmark.pkl"


def load_raw():
    """почасовые данные всех пациентов, отсортированные по пациенту и часу"""
    return pd.read_pickle(RAW_PATH).sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)


def state_flags(df):
    """
    признаки состояний по порогам
    df - столбцы VIT
    пропуск значения - False
    """
    return pd.DataFrame({
        "tachycardia": df["HR"] > 90,
        "tachypnea": df["Resp"] > 20,
        "temp_abnormal": (df["Temp"] > 38) | (df["Temp"] < 36),
        "hypotension": df["MAP"] < 65,
        "hypoxemia": df["O2Sat"] < 92,
    }, index=df.index)


def patient_table(raw):
    """
    строка на пациента (больница, длина пребывания, сепсис, время до сепсиса)
    duration - час первой метки сепсиса, а у пациентов без сепсиса последний час пребывания
    """
    g = raw.groupby("patient_id")
    pat = g.agg(hospital=("hospital", "first"), n_hours=("ICULOS", "max"))
    first_pos = raw.loc[raw["SepsisLabel"] == 1].groupby("patient_id")["ICULOS"].min()
    pat["event"] = pat.index.isin(first_pos.index).astype(int)
    pat["duration"] = first_pos.reindex(pat.index).fillna(pat["n_hours"])
    return pat


def window_flags(raw, ids):
    """
    окно истории для пациентов
      w - часовые строки окна с витальными показателями
      flags - признаки состояний
      n_meas - число реальных измерений каждого показателя в окне
    пропуск значения - признака нет
    """
    mask = raw["patient_id"].isin(ids) & (raw["ICULOS"] <= H) & (raw["ICULOS"] >= FIRST_HOUR)
    w = raw.loc[mask, ["patient_id", "ICULOS"] + VIT].copy()
    n_meas = w.groupby("patient_id")[VIT].count().add_prefix("n_meas_")
    w[VIT] = w.groupby("patient_id")[VIT].ffill(limit=6)
    flags = state_flags(w)
    return w, flags, n_meas