"""Turns raw intake rows into (a) per-row structured context and (b) a sparse feature matrix for the models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .lexicon import CONTEXT_LEXICON, RF_LEXICON, is_uninformative, lexicon_hits, normalise
from .vitals import ESCALATION_RULES, apply_escalation_rules, clean_vitals

INPUT_COLS = ["visit_id", "arrival_ts", "age_years", "age_months", "sex", "pregnant", "arrival_mode", "bp_systolic",
              "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct", "chief_complaint", "known_conditions",
              "current_medications"]
LEX_KEYS = list(RF_LEXICON) + list(CONTEXT_LEXICON)
RULE_IDS = [r[0] for r in ESCALATION_RULES]
AGE_EDGES = [0.25, 1, 3, 5, 8, 12, 16, 40, 60]


def _s(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def age_in_years(age_years, age_months):
    try:
        m = float(age_months)
        if not np.isnan(m):
            return m / 12.0
    except (TypeError, ValueError):
        pass
    try:
        return float(age_years)
    except (TypeError, ValueError):
        return 30.0


def build_context(df: pd.DataFrame) -> list[dict]:
    """Per-row structured context: cleaned vitals, fired escalation rules, lexicon hits, assessability."""
    ctx = []
    for r in df.itertuples(index=False):
        age = age_in_years(getattr(r, "age_years", None), getattr(r, "age_months", None))
        preg = _s(getattr(r, "pregnant", "")).strip()
        v = clean_vitals(r.bp_systolic, r.bp_diastolic, r.pulse_bpm, r.temp_c, r.spo2_pct)
        rule_level, fired = apply_escalation_rules(age, preg, v)
        norm = normalise(r.chief_complaint)
        hist = normalise(_s(r.known_conditions) + " ; " + _s(r.current_medications))
        ctx.append(dict(age=age, preg=preg, sex=_s(r.sex), mode=_s(r.arrival_mode), vitals=v, rule_level=rule_level,
                        fired=fired, text=norm, hist=hist, hits=lexicon_hits(norm + " " + hist),
                        uninformative=is_uninformative(norm)))
    return ctx


def numeric_block(ctx: list[dict]) -> np.ndarray:
    rows = []
    for c in ctx:
        v, a = c["vitals"], c["age"]
        f = [a / 80.0] + [float(a < e) for e in AGE_EDGES] + [float(a >= 60)]
        f += [float(c["sex"] == s) for s in ("M", "F", "Other")]
        f += [float(c["preg"] == s) for s in ("Y", "N", "unknown")]
        f += [float(c["mode"] == s) for s in ("walk-in", "brought by family", "ambulance-referred")]
        for val, norm, scale in ((v.sbp, 120, 40), (v.dbp, 78, 20), (v.hr, 88, 30), (v.temp, 37.0, 1.5), (v.spo2, 98, 5)):
            f += [0.0 if val is None else (val - norm) / scale, float(val is None)]
        f += [float(k in v.suspect) for k in ("bp", "hr", "temp", "spo2")]
        f += [v.n_usable / 4.0, float(c["uninformative"]), min(len(c["text"]), 200) / 200.0]
        rl = c["rule_level"]
        f += [float(rl == k) for k in (1, 2, 3, 4)] + [float(rl is None)]
        fired = {x["id"] for x in c["fired"]}
        f += [float(rid in fired) for rid in RULE_IDS]
        f += [float(k in c["hits"]) for k in LEX_KEYS]
        # interactions that matter clinically
        diab = "ctx_diabetes" in c["hits"]
        fever = "ctx_fever" in c["hits"]
        f += [float(diab and a >= 40), float(fever and a < 0.25), float(fever and a < 5), float(fever and a >= 15),
              float(c["uninformative"] and v.n_usable <= 1)]
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)


class Featurizer:
    def __init__(self):
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=150_000,
                                    sublinear_tf=True)
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=60_000,
                                    sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        self.hist = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=3, max_features=3_000,
                                    token_pattern=r"(?u)\b\w+\b")

    def fit(self, ctx):
        texts = [c["text"] for c in ctx]
        self.char.fit(texts)
        self.word.fit(texts)
        self.hist.fit([c["hist"] for c in ctx])
        return self

    def transform(self, ctx):
        texts = [c["text"] for c in ctx]
        num = sparse.csr_matrix(numeric_block(ctx))
        return sparse.hstack([self.char.transform(texts), self.word.transform(texts),
                              self.hist.transform([c["hist"] for c in ctx]) * 0.5, num * 2.0], format="csr")
