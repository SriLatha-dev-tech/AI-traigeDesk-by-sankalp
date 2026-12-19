"""TriageEngine: ML probabilities -> cost-aware decision -> hard-coded rule override -> abstention.

Decision pipeline for one patient
---------------------------------
1. Clean vitals, run the escalation rules (vitals.py) and the hard text rules (lexicon.py).
2. Models give P(true level = 1..5), P(abstain is safe) = P(unassessable or emergency), department and red-flag probs.
3. Choose the action with the LOWEST EXPECTED COST under the official asymmetric cost table
   (missed emergency = 20, under-triage = 2/level, over-triage = 1/level, abstain = 1.5), with the emergency
   probability inflated by a safety factor `alpha` that is tuned on out-of-fold predictions.
4. RULE OVERRIDE: final level = min(model level, vital-rule level, text-rule level). The model can never
   lower the urgency a rule demands.
5. ABSTAIN ("cannot assess - send to nurse now") when the form is unusable, or when abstaining is the
   cheapest action (the model is unsure AND the case may be an emergency).
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

from .features import INPUT_COLS, build_context
from .lexicon import HARD_TEXT_RULES

EMERGENCY_DEPT = "Emergency/Casualty"
PAED_MEDICAL = {"General Medicine", "Pulmonology/Chest & TB", "Cardiology"}
COST_MISS, COST_UNDER, COST_OVER, COST_OVER_CAP, COST_ABSTAIN = 20.0, 2.0, 1.0, 4.0, 1.5
LEVEL_NAMES = {1: "Resuscitation", 2: "Emergent", 3: "Urgent", 4: "Less urgent", 5: "Non-urgent"}
TARGET_TIME = {1: "Immediately", 2: "<= 10-15 min", 3: "<= 30-60 min", 4: "<= 2 h", 5: "Routine queue"}


def expected_costs(p_level: np.ndarray, p_abstain_ok: np.ndarray, alpha: float, abstain_bias: float):
    """p_level: (n,5) probs of true level 1..5. Returns (n,6) expected cost of [ABSTAIN, L1..L5]."""
    n = p_level.shape[0]
    p = p_level.copy()
    p[:, :2] *= alpha                                 # safety inflation of emergency probability
    p /= p.sum(axis=1, keepdims=True)
    costs = np.zeros((n, 6))
    for k in range(1, 6):
        c = np.zeros(n)
        for t in range(1, 6):
            if t <= 2:
                cc = 0.0 if k <= 2 else COST_MISS
            elif k > t:
                cc = COST_UNDER * (k - t)
            elif k < t:
                cc = min(COST_OVER * (t - k), COST_OVER_CAP)
            else:
                cc = 0.0
            c += p[:, t - 1] * cc
        costs[:, k] = c
    costs[:, 0] = COST_ABSTAIN * (1 - p_abstain_ok) + abstain_bias
    return costs


def _match(phrases, text):
    """A phrase is a string, or a tuple of phrase groups that must ALL match (e.g. fever AND bleeding)."""
    hit = []
    for p in phrases:
        if isinstance(p, (list, tuple)):
            g = [next((k for k in grp if k in text), None) for grp in p]
            if all(g):
                hit += g
        elif p in text:
            hit.append(p)
    return hit


def _hard_text_flags(ctx):
    out = []
    for rid, code, desc, phrases in HARD_TEXT_RULES:
        hit = _match(phrases, ctx["text"])
        if hit:
            out.append(dict(id=rid, level=2, rule=desc, flag=code, matched=hit))
    return out


class TriageEngine:
    def __init__(self, featurizer, m_level, m_abstain, m_dept, m_flags, flag_codes, flag_thresholds,
                 alpha=2.0, abstain_bias=0.0, hard_text_ids=None, meta=None, rule_max_level=4):
        self.featurizer, self.m_level, self.m_abstain, self.m_dept = featurizer, m_level, m_abstain, m_dept
        self.m_flags, self.flag_codes, self.flag_thresholds = m_flags, flag_codes, flag_thresholds
        self.alpha, self.abstain_bias, self.rule_max_level = alpha, abstain_bias, rule_max_level
        self.hard_text_ids = set(hard_text_ids) if hard_text_ids is not None else {r[0] for r in HARD_TEXT_RULES}
        self.meta = meta or {}

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "TriageEngine":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ raw model outputs
    def model_outputs(self, df: pd.DataFrame):
        ctx = build_context(df)
        X = self.featurizer.transform(ctx)
        p_level = np.zeros((len(df), 5))
        p_level[:, [c - 1 for c in self.m_level.classes_]] = self.m_level.predict_proba(X)
        p_ab = self.m_abstain.predict_proba(X)[:, 1]
        p_dept = self.m_dept.predict_proba(X)
        p_flags = np.column_stack([m.predict_proba(X)[:, 1] for m in self.m_flags]) if self.m_flags else \
            np.zeros((len(df), 0))
        return ctx, p_level, p_ab, p_dept, p_flags

    # ------------------------------------------------------------------ decision
    def decide(self, ctx, p_level, p_ab, p_dept, p_flags, alpha=None, abstain_bias=None, rule_max_level=None,
               explain=True):
        alpha = self.alpha if alpha is None else alpha
        rule_max_level = self.rule_max_level if rule_max_level is None else rule_max_level
        abstain_bias = self.abstain_bias if abstain_bias is None else abstain_bias
        costs = expected_costs(p_level, p_ab, alpha, abstain_bias)
        out = []
        for i, c in enumerate(ctx):
            action = int(np.argmin(costs[i]))                 # 0 = ABSTAIN, 1..5 = level
            model_level = int(np.argmin(costs[i, 1:])) + 1
            text_rules = [r for r in _hard_text_flags(c) if r["id"] in self.hard_text_ids]
            vital_rules = [r for r in c["fired"] if r["level"] <= rule_max_level]
            rule_level = min([r["level"] for r in vital_rules] + [r["level"] for r in text_rules] + [9])
            v = c["vitals"]
            unusable = c["uninformative"] and v.n_usable <= 1
            reason = []
            if unusable:
                action = 0
                reason.append("Complaint gives no usable clinical information and <= 1 believable vital sign")
            elif action == 0 and rule_level <= 2:
                action = model_level                           # a critical rule beats "unsure": the override below applies
            if action == 0:
                level = "ABSTAIN"
                if not reason:
                    reason.append("Model is unsure and the case may be an emergency - a nurse should look now")
                if rule_level <= 2:
                    reason.append(f"Critical rule also fired (Level {rule_level}) - nurse must see immediately")
                overridden = False
            else:
                level = min(action, rule_level)
                overridden = rule_level < action
                if overridden:
                    reason.append(f"Escalation rule raised priority from L{action} (model) to L{level}")
            # red flags
            flags = {}
            for j, code in enumerate(self.flag_codes):
                if p_flags.shape[1] and p_flags[i, j] >= self.flag_thresholds.get(code, 0.5):
                    flags[code] = float(p_flags[i, j])
            for r in text_rules:
                flags.setdefault(r["flag"], 1.0)
            if any(r["id"] == "R2_INFANT_FEVER" for r in vital_rules):
                flags["RF_HIGH_FEVER_INFANT"] = 1.0
            if level == "ABSTAIN" or level >= 3:
                flags = {k: s for k, s in flags.items() if s >= 0.999}   # keep only rule-certain flags
            # department
            if level == "ABSTAIN":
                dept = ""
            elif level <= 2:
                dept = EMERGENCY_DEPT
            else:
                order = np.argsort(-p_dept[i])
                dept = next(self.m_dept.classes_[k] for k in order if self.m_dept.classes_[k] != EMERGENCY_DEPT)
                if c["age"] < 12 and dept in PAED_MEDICAL:
                    dept = "Paediatrics"
            p_em = float(p_level[i, :2].sum())
            if level == "ABSTAIN":
                conf = float(p_ab[i]) if not unusable else 0.9
            elif level <= 2:
                conf = max(p_em, 0.95 if overridden else 0.0)
            else:
                conf = float(p_level[i, level - 1])
            rec = dict(triage_level=level, department=dept, red_flags=sorted(flags), confidence=round(min(max(conf, 0), 1), 3),
                       p_emergency=round(p_em, 4))
            if explain:
                rec.update(
                    level_name="Cannot assess - send to nurse now" if level == "ABSTAIN" else LEVEL_NAMES[level],
                    target_time="Now (nurse)" if level == "ABSTAIN" else TARGET_TIME[level],
                    model_level=model_level, rule_level=None if rule_level == 9 else rule_level, overridden=overridden,
                    p_level={str(k + 1): round(float(p_level[i, k]), 4) for k in range(5)},
                    p_abstain_ok=round(float(p_ab[i]), 4),
                    expected_cost={("ABSTAIN" if k == 0 else f"L{k}"): round(float(costs[i, k]), 3) for k in range(6)},
                    vital_rules=vital_rules, text_rules=text_rules,
                    flag_scores={k: round(s, 3) for k, s in flags.items()},
                    evidence={k: v for k, v in c["hits"].items() if k.startswith("RF_")},
                    context_cues={k: v for k, v in c["hits"].items() if k.startswith("ctx_")},
                    vitals=v.as_dict(), age_years=round(c["age"], 2), reasons=reason,
                    top_departments=[(self.m_dept.classes_[k], round(float(p_dept[i, k]), 3))
                                     for k in np.argsort(-p_dept[i])[:3]])
            out.append(rec)
        return out

    # ------------------------------------------------------------------ public API
    def predict_df(self, df, explain=False):
        df = df.copy()
        for col in INPUT_COLS:
            if col not in df.columns:
                df[col] = np.nan
        return self.decide(*self.model_outputs(df), explain=explain)

    def predict_one(self, record: dict) -> dict:
        t0 = time.perf_counter()
        rec = {k: record.get(k) for k in INPUT_COLS}
        for k in ("bp_systolic", "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct", "age_years", "age_months"):
            if rec.get(k) in ("", None):
                rec[k] = np.nan
        res = self.predict_df(pd.DataFrame([rec]), explain=True)[0]
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return res
