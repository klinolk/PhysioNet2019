"""
эмбеддинги по сети Петри с учётом времени
порядок срабатываний повторяется с часами событий и считается сколько токены лежали в позициях
  по позициям: суммарное время токенов, возраст токена на конец окна, число приходов, затухание по времени с последнего прихода
  по переходам: сумма затухающих вкладов срабатываний, часы с последнего срабатывания
"""
from collections import defaultdict, deque

import pandas as pd
import pm4py

from eventlog import BASE, build_event_log
from param import FIRST_HOUR, H, LANDMARK_PATH, load_raw

NOISE = 0.2
HALF_LIVES = (2, 6) # часы заданы заранее


def timed_replay(fired, events, im, places, labels):
    """
    fired - сработавшие переходы по порядку
    events - [(activity, hour)] одной трассы
    """
    tokens = defaultdict(deque) # позиция -> часы прихода лежащих токенов
    dwell, visits, last_in = defaultdict(float), defaultdict(int), {}
    firings = defaultdict(list)
    for p, n in im.items():
        tokens[p].extend([FIRST_HOUR] * n)
        visits[p] += n
        last_in[p] = FIRST_HOUR

    i, now = 0, FIRST_HOUR
    for t in fired:
        if t.label is not None: # время берём у соответствующего события трассы
            while events[i][0] != t.label:
                i += 1
            now = events[i][1]
            i += 1
            firings[t.label].append(now)
        for arc in t.in_arcs: # если токена нет время не добавляем
            if tokens[arc.source]:
                dwell[arc.source] += now - tokens[arc.source].popleft()
        for arc in t.out_arcs:
            tokens[arc.target].append(now)
            visits[arc.target] += 1
            last_in[arc.target] = now

    row = {}
    for p in places:
        name = "pn_" + str(p.name)
        row[name + "_dwell"] = dwell[p] + sum(H - s for s in tokens[p])
        row[name + "_age"] = H - min(tokens[p]) if tokens[p] else 0
        row[name + "_visits"] = visits[p]
        for h in HALF_LIVES:
            row[f"{name}_decay{h}"] = 0.5 ** ((H - last_in[p]) / h) if p in last_in else 0.0
    for a in labels:
        row[f"pn_t_{a}_since"] = H - firings[a][-1] if firings[a] else H - FIRST_HOUR + 1
        for h in HALF_LIVES:
            row[f"pn_t_{a}_decay{h}"] = sum(0.5 ** ((H - s) / h) for s in firings[a])
    return row, {p: len(q) for p, q in tokens.items() if q}


lm = pd.read_pickle(LANDMARK_PATH)
ids = list(lm.index)
ev = build_event_log(load_raw(), ids)
ev["hour"] = (ev["ts"] - BASE) // pd.Timedelta(hours=1)

cols = {"case_id_key": "patient_id", "activity_key": "activity", "timestamp_key": "ts"}
train = ev[ev["patient_id"].isin(lm.index[lm["split"] == "train"])]
net, im, fm = pm4py.discover_petri_net_inductive(train, noise_threshold=NOISE, **cols)

traces = {pid: list(zip(g["activity"], g["hour"])) for pid, g in ev.groupby("patient_id", sort=True)}
order = list(traces)
log = pm4py.convert_to_event_log(pm4py.format_dataframe(
    ev, case_id="patient_id", activity_key="activity", timestamp_key="ts"))
assert [t.attributes["concept:name"] for t in log] == order
res = pm4py.conformance_diagnostics_token_based_replay(log, net, im, fm)

assert len(res) == len(order)

places = sorted(net.places, key=lambda p: str(p.name))
labels = sorted(t.label for t in net.transitions if t.label)
rows, same = [], 0
for pid, r in zip(order, res):
    row, marking = timed_replay(r["activated_transitions"], traces[pid], im, places, labels)
    rows.append(row)
    same += marking == {p: n for p, n in r["reached_marking"].items() if n}

X = pd.DataFrame(rows, index=order).loc[ids].astype(float)
X = X.loc[:, X[lm["split"].eq("train").to_numpy()].nunique() > 1]
X.to_pickle("X_petri_time.pkl")
print("сеть: позиций %d, переходов %d (из них скрытых %d)" %
      (len(places), len(net.transitions), sum(t.label is None for t in net.transitions)))
print("X_petri_time:", X.shape, "пропусков:", int(X.isna().sum().sum()))
print("маркировка совпала с pm4py у %.3f трасс" % (same / len(order)))