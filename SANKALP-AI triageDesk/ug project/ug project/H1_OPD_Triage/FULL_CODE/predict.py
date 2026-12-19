#!/usr/bin/env python3
"""Batch prediction with the trained engine (no retraining).

    python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train import to_submission  # noqa: E402
from triage.engine import TriageEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/intake_test.csv")
    ap.add_argument("--out", default="submission/H1_predictions.csv")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "engine.pkl"))
    a = ap.parse_args()
    engine = TriageEngine.load(a.model)
    df = pd.read_csv(a.input, encoding="utf-8")
    t0 = time.time()
    sub = to_submission(df.visit_id, engine.predict_df(df))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sub.to_csv(a.out, index=False, encoding="utf-8")
    print(f"Wrote {len(sub)} predictions to {a.out} in {time.time() - t0:.1f}s")
    print(sub.triage_level.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
