"""
эмбеддинги по сети Петри
ищется только по обучающей выборке (Inductive Miner), затем трасса каждого пациента
проигрывается по сети (token-based replay), и результат превращается в признаки
  fitness, число недостающих и оставшихся токенов, число сработавших переходов,
  маркировка по позициям сети после проигрывания, число срабатываний каждой активности
"""
from collections import Counter

import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.log.obj import Event, EventLog, Trace

from param import LANDMARK_PATH, load_raw
from eventlog import build_event_log

NOISE = 0.2   # порог шума Inductive Miner


def to_log(ev, ids):
    """Таблица событий в объект EventLog"""
    groups = {pid: g for pid, g in ev.groupby("patient_id")}
    log = EventLog()
    for pid in ids:
        trace = Trace()
        trace.attributes["concept:name"] = pid
        for act, ts in zip(groups[pid]["activity"], groups[pid]["ts"]):
            trace.append(Event({"concept:name": act, "time:timestamp": ts.to_pydatetime()}))
        log.append(trace)
    return log


lm = pd.read_pickle(LANDMARK_PATH)
ids = list(lm.index)
train_ids = list(lm.index[lm["split"] == "train"])

ev = build_event_log(load_raw(), ids)
log_all = to_log(ev, ids)
log_train = to_log(ev, train_ids)

net, im, fm = pm4py.discover_petri_net_inductive(log_train, noise_threshold=NOISE)
print("сеть: позиций %d, переходов %d, дуг %d" % (len(net.places), len(net.transitions), len(net.arcs)))
try:
    pm4py.save_vis_petri_net(net, im, fm, "petri_net.png")
except Exception as e:
    print("картинку сети не сохранили:", repr(e))

res = pm4py.conformance_diagnostics_token_based_replay(log_all, net, im, fm)
assert len(res) == len(ids), "число результатов проигрывания не равно числу пациентов"

places = sorted(net.places, key=lambda p: str(p.name))
rows = []
for r in res:
    row = {
        "pn_fitness": r["trace_fitness"],
        "pn_is_fit": float(r["trace_is_fit"]),
        "pn_missing": r["missing_tokens"],
        "pn_remaining": r["remaining_tokens"],
        "pn_consumed": r["consumed_tokens"],
        "pn_produced": r["produced_tokens"],
        "pn_activated": len(r["activated_transitions"]),
        "pn_problem_transitions": len(r["transitions_with_problems"]),
    }
    for act, n in Counter(t.label for t in r["activated_transitions"] if t.label).items():
        row["pn_act_" + act] = n
    marking = r["reached_marking"]
    for p in places:
        row["pn_place_" + str(p.name)] = marking.get(p, 0)
    rows.append(row)

X_petri = pd.DataFrame(rows, index=ids).fillna(0).astype(float)
X_petri = X_petri.loc[:, X_petri.nunique() > 1]          # константные столбцы не нужны
X_petri.to_pickle("X_petri.pkl")

is_train = lm["split"].eq("train").to_numpy()
print("X_petri:", X_petri.shape, "\nпропусков:", int(X_petri.isna().sum().sum()))
print("доля трасс сетей идеально проходят: train %.3f, test %.3f" %
      (X_petri.loc[is_train, "pn_is_fit"].mean() if "pn_is_fit" in X_petri else float("nan"),
       X_petri.loc[~is_train, "pn_is_fit"].mean() if "pn_is_fit" in X_petri else float("nan")))
print("средний fitness: train %.3f, test %.3f" %
      (X_petri.loc[is_train, "pn_fitness"].mean(), X_petri.loc[~is_train, "pn_fitness"].mean()))