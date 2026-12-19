#!/usr/bin/env python3
"""Train the H1 triage engine, tune the safety trade-off on out-of-fold predictions, write the test submission.

    python FULL_CODE/train.py --data data --out FULL_CODE/models --submission submission/H1_predictions.csv

Steps
  1. 5-fold out-of-fold (OOF) predictions on the labelled training set.
  2. Tune red-flag thresholds, keep only hard text rules that are safe, and grid-search the safety factor
     `alpha` + abstain bias to maximise the OFFICIAL primary score (evaluate.py) - not plain accuracy.
  3. Honest time-split check: train on 03-22 Aug, test on 23-29 Aug with the tuned settings.
  4. Fit on all training data, save the engine, write reports/metrics.json and the submission.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import evaluate  # noqa: E402  (official scorer, unchanged)
import baseline  # noqa: E402
from triage.engine import TriageEngine  # noqa: E402
from triage.features import Featurizer, build_context  # noqa: E402
from triage.lexicon import HARD_TEXT_RULES  # noqa: E402
from triage.vitals import rules_table  # noqa: E402

RF_CODES = evaluate.RED_FLAG_CODES
MIN_FLAG_POS = 5


def _fit_flag(X, y):
    m = LogisticRegression(C=4.0, solver="liblinear", max_iter=2000)
    m.fit(X, y)
    return m


def fit_models(ctx, lab, codes):
    fz = Featurizer().fit(ctx)
    X = fz.transform(ctx)
    lvl = lab.triage_level.values
    m_level = LogisticRegression(C=3.0, max_iter=3000)
    m_level.fit(X, lvl)
    y_ab = ((lab.assessable.values == 0) | (lab.true_emergency.values == 1)).astype(int)
    m_ab = LogisticRegression(C=2.0, max_iter=3000)
    m_ab.fit(X, y_ab)
    nonem = lvl >= 3
    m_dept = LogisticRegression(C=5.0, max_iter=3000)
    m_dept.fit(X[nonem], lab.department.values[nonem])
    flag_sets = lab.red_flags.fillna("").map(lambda s: set(t for t in s.split(";") if t))
    m_flags = Parallel(n_jobs=-1)(delayed(_fit_flag)(X, np.array([c in s for s in flag_sets], dtype=int)) for c in codes)
    return fz, m_level, m_ab, m_dept, m_flags, codes


def to_submission(visit_ids, recs):
    return pd.DataFrame(dict(
        visit_id=visit_ids,
        triage_level=[str(r["triage_level"]) for r in recs],
        department=[r["department"] for r in recs],
        red_flags=[";".join(r["red_flags"]) for r in recs],
        confidence=[r["confidence"] for r in recs]))


def score_df(sub_df, truth_path_or_df):
    tmp = os.path.join(HERE, "_tmp_sub.csv")
    sub_df.to_csv(tmp, index=False)
    sub = evaluate.load_submission(tmp)
    os.remove(tmp)
    if isinstance(truth_path_or_df, str):
        truth = evaluate.load_truth(truth_path_or_df)
    else:
        tmp2 = os.path.join(HERE, "_tmp_truth.csv")
        truth_path_or_df.to_csv(tmp2, index=False)
        truth = evaluate.load_truth(tmp2)
        os.remove(tmp2)
    return evaluate.score(sub, truth)


def tune_flag_thresholds(p_flags, codes, lab):
    flag_sets = lab.red_flags.fillna("").map(lambda s: set(t for t in s.split(";") if t)).tolist()
    th = {}
    for j, c in enumerate(codes):
        y = np.array([c in s for s in flag_sets])
        best, bt = -1, 0.5
        for t in np.arange(0.1, 0.91, 0.05):
            pr = p_flags[:, j] >= t
            tp = (pr & y).sum()
            f1 = 2 * tp / (pr.sum() + y.sum()) if (pr.sum() + y.sum()) else 0
            if f1 > best:
                best, bt = f1, float(t)
        th[c] = round(bt, 2)
    return th


def hard_text_rule_stats(ctx, lab):
    """Keep a text rule only if P(true emergency | rule fires) is high enough that escalating is cost-optimal."""
    from triage.engine import _hard_text_flags
    em = lab.true_emergency.values
    stats = {}
    for rid, code, desc, _ in HARD_TEXT_RULES:
        idx = [i for i, c in enumerate(ctx) if any(r["id"] == rid for r in _hard_text_flags(c))]
        n = len(idx)
        prec = float(em[idx].mean()) if n else 0.0
        stats[rid] = dict(rule=desc, flag=code, fires=n, p_emergency_when_fired=round(prec, 3),
                          kept=bool(n >= 3 and prec >= 0.25))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    ap.add_argument("--reports", default=os.path.join(HERE, "reports"))
    ap.add_argument("--submission", default="submission/H1_predictions.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reuse-oof", action="store_true",
                    help="skip the k-fold refits and reuse reports/oof_arrays.npz (only valid if features are unchanged)")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.reports, exist_ok=True)

    df = pd.read_csv(os.path.join(a.data, "intake_train.csv"), encoding="utf-8")
    lab = pd.read_csv(os.path.join(a.data, "train_labels.csv"), encoding="utf-8")
    lab = df[["visit_id"]].merge(lab, on="visit_id", how="left")
    truth_path = os.path.join(a.data, "train_labels.csv")
    ctx_all = build_context(df)
    all_flags = lab.red_flags.fillna("").map(lambda s: set(t for t in s.split(";") if t))
    flag_codes = [c for c in RF_CODES if sum(c in s for s in all_flags) >= MIN_FLAG_POS]
    print(f"[{time.time()-t0:5.0f}s] loaded {len(df)} training visits")

    # ------------------------------------------------------------ 1. OOF predictions
    n = len(df)
    p_level, p_ab = np.zeros((n, 5)), np.zeros(n)
    p_dept = None
    p_flags = None
    codes_ref = None
    strat = lab.triage_level.astype(str)
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=42)
    oof_engines_parts = []
    npz = os.path.join(a.reports, "oof_arrays.npz")
    folds = [] if (a.reuse_oof and os.path.exists(npz)) else list(skf.split(df, strat))
    if not folds:
        z = np.load(npz)
        p_level, p_ab, p_dept, p_flags = z["p_level"], z["p_ab"], z["p_dept"], z["p_flags"]
        oof_engines_parts.append(TriageEngine.load(os.path.join(a.out, "engine.pkl")))
        codes_ref = oof_engines_parts[0].flag_codes
        print(f"[{time.time()-t0:5.0f}s] reusing saved out-of-fold probabilities from {npz}")
    for k, (tr, va) in enumerate(folds):
        fz, ml, mab, md, mf, codes = fit_models([ctx_all[i] for i in tr], lab.iloc[tr].reset_index(drop=True), flag_codes)
        eng = TriageEngine(fz, ml, mab, md, mf, codes, {})
        ctx_va, pl, pa, pd_, pf = eng.model_outputs(df.iloc[va])
        p_level[va], p_ab[va] = pl, pa
        if p_dept is None:
            p_dept = np.zeros((n, len(md.classes_)))
            dept_classes = md.classes_
            codes_ref = codes
            p_flags = np.zeros((n, len(codes)))
        p_dept[va] = pd_
        p_flags[va] = pf
        oof_engines_parts.append(eng)
        print(f"[{time.time()-t0:5.0f}s] fold {k+1}/{a.folds} done")

    # ------------------------------------------------------------ 2. tuning
    flag_th = tune_flag_thresholds(p_flags, codes_ref, lab)
    text_stats = hard_text_rule_stats(ctx_all, lab)
    kept_text = [rid for rid, s in text_stats.items() if s["kept"]]
    proto = oof_engines_parts[0]
    proto.flag_thresholds, proto.hard_text_ids = flag_th, set(kept_text)

    np.savez_compressed(os.path.join(a.reports, "oof_arrays.npz"), p_level=p_level, p_ab=p_ab, p_dept=p_dept,
                        p_flags=p_flags)
    grid = []
    best = None
    for rmax in [2, 3, 4]:
        for alpha in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
            for ab in [0.0, 0.3, 0.6, 1.0, 1.5]:
                recs = proto.decide(ctx_all, p_level, p_ab, p_dept, p_flags, alpha=alpha, abstain_bias=ab,
                                    rule_max_level=rmax, explain=False)
                res = score_df(to_submission(df.visit_id, recs), truth_path)
                row = dict(rule_max_level=rmax, alpha=alpha, abstain_bias=ab, primary=res["primary_score"],
                           recall=res["emergency_recall"], safety=res["normalised_safety_score"], n_abstain=res["n_abstain"])
                grid.append(row)
                if best is None or row["primary"] > best["primary"]:
                    best = row
    print(f"[{time.time()-t0:5.0f}s] best OOF setting: {best}")
    proto.rule_max_level = best["rule_max_level"]

    # plain-accuracy model for contrast: argmax level, no rules, no abstain
    recs_acc = proto.decide(ctx_all, p_level, p_ab, p_dept, p_flags, alpha=1.0, abstain_bias=99, explain=False)
    argmax = p_level.argmax(1) + 1
    for r, lv in zip(recs_acc, argmax):
        r["triage_level"] = int(lv)
        r["department"] = r["department"] or "General Medicine"
    res_acc = score_df(to_submission(df.visit_id, recs_acc), truth_path)

    recs_oof = proto.decide(ctx_all, p_level, p_ab, p_dept, p_flags, alpha=best["alpha"], abstain_bias=best["abstain_bias"],
                            explain=False)
    res_oof = score_df(to_submission(df.visit_id, recs_oof), truth_path)
    # model-only (no rule override) for an ablation of the rule layer
    proto_norules = TriageEngine(proto.featurizer, proto.m_level, proto.m_abstain, proto.m_dept, proto.m_flags,
                                 proto.flag_codes, flag_th, hard_text_ids=[])
    ctx_norule = [dict(c, fired=[]) for c in ctx_all]
    recs_nr = proto_norules.decide(ctx_norule, p_level, p_ab, p_dept, p_flags, alpha=best["alpha"],
                                   abstain_bias=best["abstain_bias"], explain=False)
    res_nr = score_df(to_submission(df.visit_id, recs_nr), truth_path)

    base_pred = baseline.predict(df)
    res_base = score_df(base_pred, truth_path)

    # ------------------------------------------------------------ 3. time-split check
    dates = pd.to_datetime(df.arrival_ts)
    tr_idx = np.where(dates < "2026-08-23")[0]
    va_idx = np.where(dates >= "2026-08-23")[0]
    fz, ml, mab, md, mf, codes = fit_models([ctx_all[i] for i in tr_idx], lab.iloc[tr_idx].reset_index(drop=True), flag_codes)
    eng_ts = TriageEngine(fz, ml, mab, md, mf, codes, flag_th, alpha=best["alpha"], abstain_bias=best["abstain_bias"],
                          hard_text_ids=kept_text, rule_max_level=best["rule_max_level"])
    recs_ts = eng_ts.predict_df(df.iloc[va_idx])
    res_ts = score_df(to_submission(df.visit_id.iloc[va_idx].values, recs_ts), lab.iloc[va_idx])
    print(f"[{time.time()-t0:5.0f}s] time-split primary {res_ts['primary_score']:.4f} recall {res_ts['emergency_recall']:.4f}")

    # ------------------------------------------------------------ 4. final model
    fz, ml, mab, md, mf, codes = fit_models(ctx_all, lab, flag_codes)
    engine = TriageEngine(fz, ml, mab, md, mf, codes, flag_th, alpha=best["alpha"], abstain_bias=best["abstain_bias"],
                          hard_text_ids=kept_text, rule_max_level=best["rule_max_level"],
                          meta=dict(trained_on=len(df), alpha=best["alpha"], abstain_bias=best["abstain_bias"],
                                    rule_max_level=best["rule_max_level"],
                                    trained_at=time.strftime("%Y-%m-%d %H:%M")))
    engine.save(os.path.join(a.out, "engine.pkl"))

    test = pd.read_csv(os.path.join(a.data, "intake_test.csv"), encoding="utf-8")
    t1 = time.time()
    recs_test = engine.predict_df(test)
    per_case_ms = (time.time() - t1) / len(test) * 1000
    sub = to_submission(test.visit_id, recs_test)
    os.makedirs(os.path.dirname(a.submission) or ".", exist_ok=True)
    sub.to_csv(a.submission, index=False, encoding="utf-8")
    # also keep the OOF predictions so the dashboard can browse them
    oof_sub = to_submission(df.visit_id, recs_oof)
    oof_sub.to_csv(os.path.join(a.reports, "oof_predictions.csv"), index=False, encoding="utf-8")

    def slim(r):
        keep = ["primary_score", "emergency_recall", "n_true_emergencies", "n_missed_emergencies", "normalised_safety_score",
                "team_cost", "reference_cost_all_level4", "department_accuracy", "red_flag_micro_f1", "red_flag_precision",
                "red_flag_recall", "exact_level_accuracy_non_abstained", "n_abstain", "n_abstain_on_unassessable",
                "n_unassessable_in_truth", "n_under_triage_non_emergency", "n_over_triage", "cost_breakdown",
                "confusion_true_by_pred"]
        return {k: r[k] for k in keep}

    metrics = dict(
        generated=time.strftime("%Y-%m-%d %H:%M"),
        settings=dict(alpha=best["alpha"], abstain_bias=best["abstain_bias"], rule_max_level=best["rule_max_level"],
                      folds=a.folds),
        oof=slim(res_oof), time_split=slim(res_ts), baseline=slim(res_base), plain_accuracy_model=slim(res_acc),
        no_rule_layer=slim(res_nr), tuning_grid=grid, flag_thresholds=flag_th, hard_text_rules=text_stats,
        escalation_rules=rules_table(), latency_ms_per_case_batch=round(per_case_ms, 3),
        test_level_distribution=sub.triage_level.value_counts().to_dict(), n_test=len(test))
    with open(os.path.join(a.reports, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("=" * 70)
    for name, r in [("Baseline (rules only)", res_base), ("Plain-accuracy ML", res_acc), ("Ours w/o rule layer", res_nr),
                    ("OURS (OOF)", res_oof), ("OURS (time split)", res_ts)]:
        print(f"{name:24s} primary {r['primary_score']:.4f} | recall {r['emergency_recall']:.4f} "
              f"({r['n_true_emergencies']-r['n_missed_emergencies']}/{r['n_true_emergencies']}) | safety "
              f"{r['normalised_safety_score']:.4f} | dept {r['department_accuracy']:.3f} | RF-F1 {r['red_flag_micro_f1']:.3f}"
              f" | abstain {r['n_abstain']}")
    print(f"Wrote {a.submission} ({len(sub)} rows), engine to {a.out}, metrics to {a.reports}. "
          f"Total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
