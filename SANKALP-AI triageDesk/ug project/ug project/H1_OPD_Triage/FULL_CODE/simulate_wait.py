#!/usr/bin/env python3
"""Stretch goal: expected wait-time reduction vs first-come-first-served (FCFS), using data/arrival_log.csv.

    python FULL_CODE/simulate_wait.py --data data

Discrete-event simulation of the first-contact desk: 2 doctors, OPD opens 08:00, each patient's consult time is
taken from the arrival log. We replay every training day twice:
  * FCFS     - today's system (validated against the log's own fcfs_consult_start_ts)
  * PRIORITY - our triage level orders the queue (L1 > L2/ABSTAIN > L3 > L4 > L5, FCFS within a level), with
               ageing: a patient's effective priority improves by one level every AGEING_MIN minutes waited, so
               nobody starves.
Uses OUT-OF-FOLD predictions on the training days (the model never saw those patients), and true labels to
measure who really was an emergency.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_DOCTORS = 2
AGEING_MIN = 60.0


def simulate(day: pd.DataFrame, prio: np.ndarray | None):
    """Returns consult start minute for each row (order preserved). prio=None -> FCFS."""
    arr = day.arr_min.values
    dur = day.consult_minutes.values
    n = len(day)
    start = np.zeros(n)
    free = [480.0] * N_DOCTORS                     # 08:00 in minutes after midnight
    heapq.heapify(free)
    waiting = []                                   # indices that have arrived and wait
    nxt = 0
    done = 0
    while done < n:
        t = heapq.heappop(free)
        while nxt < n and arr[nxt] <= t:
            waiting.append(nxt)
            nxt += 1
        if not waiting:
            t = max(t, arr[nxt])
            while nxt < n and arr[nxt] <= t:
                waiting.append(nxt)
                nxt += 1
        if prio is None:
            j = waiting.pop(0)
        else:
            eff = [prio[i] - (t - arr[i]) / AGEING_MIN for i in waiting]
            k = min(range(len(waiting)), key=lambda q: (eff[q], arr[waiting[q]]))
            j = waiting.pop(k)
        start[j] = max(t, arr[j])
        heapq.heappush(free, start[j] + dur[j])
        done += 1
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--pred", default=os.path.join(HERE, "reports", "oof_predictions.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "reports", "wait_sim.json"))
    a = ap.parse_args()
    log = pd.read_csv(os.path.join(a.data, "arrival_log.csv"))
    lab = pd.read_csv(os.path.join(a.data, "train_labels.csv"))
    pred = pd.read_csv(a.pred, dtype=str, keep_default_na=False)
    df = log.merge(lab[["visit_id", "triage_level", "true_emergency"]], on="visit_id") \
            .merge(pred[["visit_id", "triage_level"]].rename(columns={"triage_level": "pred"}), on="visit_id")
    ts = pd.to_datetime(df.arrival_ts)
    df["arr_min"] = ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60
    df["fcfs_log_min"] = (pd.to_datetime(df.fcfs_consult_start_ts) - ts.dt.normalize()).dt.total_seconds() / 60
    df["prio"] = df.pred.map(lambda p: 2 if p == "ABSTAIN" else int(p)).astype(float)
    df = df.sort_values(["opd_date", "token_no"]).reset_index(drop=True)

    rows = []
    for date, day in df.groupby("opd_date", sort=True):
        day = day.reset_index(drop=True)
        s_f = simulate(day, None)
        s_p = simulate(day, day.prio.values)
        rows.append(pd.DataFrame(dict(visit_id=day.visit_id, date=date, true_level=day.triage_level,
                                      emerg=day.true_emergency, pred=day.pred, wait_fcfs=s_f - day.arr_min,
                                      wait_prio=s_p - day.arr_min, wait_log=day.fcfs_log_min - day.arr_min)))
    r = pd.concat(rows, ignore_index=True)
    fidelity = float(np.abs(r.wait_fcfs - r.wait_log).mean())

    def stats(m):
        g = r[m]
        return dict(n=int(len(g)), fcfs_mean=round(float(g.wait_fcfs.mean()), 1), fcfs_median=round(float(g.wait_fcfs.median()), 1),
                    prio_mean=round(float(g.wait_prio.mean()), 1), prio_median=round(float(g.wait_prio.median()), 1),
                    fcfs_p90=round(float(g.wait_fcfs.quantile(.9)), 1), prio_p90=round(float(g.wait_prio.quantile(.9)), 1),
                    pct_seen_15min_fcfs=round(float((g.wait_fcfs <= 15).mean() * 100), 1),
                    pct_seen_15min_prio=round(float((g.wait_prio <= 15).mean() * 100), 1))

    by_level = {str(l): stats(r.true_level == l) for l in range(1, 6)}
    res = dict(
        doctors=N_DOCTORS, ageing_minutes_per_level=AGEING_MIN, days=int(r.date.nunique()), visits=int(len(r)),
        fcfs_simulator_fidelity_mean_abs_error_min=round(fidelity, 3),
        true_emergencies=stats(r.emerg == 1), everyone=stats(r.emerg >= 0), by_true_level=by_level,
        per_day=[dict(date=d, emerg_fcfs=round(float(g[g.emerg == 1].wait_fcfs.mean()), 1),
                      emerg_prio=round(float(g[g.emerg == 1].wait_prio.mean()), 1),
                      all_fcfs=round(float(g.wait_fcfs.mean()), 1), all_prio=round(float(g.wait_prio.mean()), 1),
                      visits=int(len(g))) for d, g in r.groupby("date")])
    e = res["true_emergencies"]
    res["headline"] = (f"True emergencies: mean wait {e['fcfs_mean']} min (FCFS) -> {e['prio_mean']} min with triage "
                       f"({(1 - e['prio_mean'] / e['fcfs_mean']) * 100:.0f}% reduction); seen within 15 min "
                       f"{e['pct_seen_15min_fcfs']}% -> {e['pct_seen_15min_prio']}%")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(res["headline"])
    print(f"FCFS simulator reproduces the log within {fidelity:.2f} min on average")
    print("By true level (mean wait FCFS -> PRIORITY):",
          {k: f"{v['fcfs_mean']} -> {v['prio_mean']}" for k, v in by_level.items()})
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
