#!/usr/bin/env python3
"""Nurse-facing triage demo. Standard library HTTP server + the trained engine (no web framework needed).

    python FULL_CODE/app/server.py            # then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(APP)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

import pandas as pd  # noqa: E402

from triage.engine import TriageEngine  # noqa: E402
from triage.lexicon import HARD_TEXT_RULES  # noqa: E402
from triage.vitals import rules_table  # noqa: E402
from voice.elevenlabs_stt import transcribe_audio

STATE = {}


def _clean(o):
    """JSON-safe: NaN -> None, numpy -> python."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_state(data_dir):
    STATE["engine"] = TriageEngine.load(os.path.join(CODE, "models", "engine.pkl"))
    STATE["metrics"] = _load_json(os.path.join(CODE, "reports", "metrics.json"))
    STATE["wait"] = _load_json(os.path.join(CODE, "reports", "wait_sim.json"))
    STATE["samples"] = _load_json(os.path.join(APP, "demo_cases.json")) or []
    test_path = os.path.join(data_dir, "intake_test.csv")
    STATE["test"] = pd.read_csv(test_path, encoding="utf-8") if os.path.exists(test_path) else None
    STATE["audit_path"] = os.path.join(CODE, "reports", "audit_log.csv")


def queue(n):
    df = STATE["test"]
    if df is None:
        return []
    day = random.choice(sorted(df.arrival_ts.str[:10].unique()))
    d = df[df.arrival_ts.str[:10] == day].sort_values("arrival_ts")
    start = random.randint(0, max(0, len(d) - n))
    d = d.iloc[start:start + n].reset_index(drop=True)
    recs = STATE["engine"].predict_df(d, explain=False)
    out = []
    for i, (r, rec) in enumerate(zip(d.itertuples(index=False), recs)):
        out.append(dict(token=i + 1, visit_id=r.visit_id, arrival=str(r.arrival_ts)[11:16], age=r.age_years, sex=r.sex,
                        complaint=str(r.chief_complaint) if isinstance(r.chief_complaint, str) else "",
                        level=rec["triage_level"], department=rec["department"], red_flags=rec["red_flags"],
                        p_emergency=rec["p_emergency"]))
    return dict(date=day, patients=out)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(_clean(body)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "json" in ctype or "html" in ctype else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(APP, "static", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html")
        if path == "/api/meta":
            eng = STATE["engine"]
            return self._send(200, dict(
                rules=rules_table(),
                text_rules=[dict(id=r, flag=c, rule=d, phrases=p, active=r in eng.hard_text_ids) for r, c, d, p in HARD_TEXT_RULES],
                rule_max_level=eng.rule_max_level,
                metrics=STATE["metrics"], wait=STATE["wait"], samples=STATE["samples"], engine=eng.meta))
        if path == "/api/queue":
            n = 30
            if "n=" in self.path:
                try:
                    n = max(5, min(80, int(self.path.split("n=")[1].split("&")[0])))
                except ValueError:
                    pass
            return self._send(200, queue(n))
        return self._send(404, {"error": "not found"})

   

    def do_POST(self):

        if self.path == "/api/transcribe":
            length = int(self.headers.get("Content-Length", 0))

            if length <= 0:
                return self._send(400, {"error": "No audio received"})

            if length > 10 * 1024 * 1024:
                return self._send(413, {"error": "Audio file is too large"})

            audio_data = self.rfile.read(length)

            content_type = self.headers.get(
                "Content-Type", "audio/webm"
            ).split(";")[0].strip()

            try:
                transcript = transcribe_audio(audio_data, content_type)
                return self._send(200, {"text": transcript})

            except Exception as e:
                print("Transcription error:", e)
                return self._send(
                    502,
                    {"error": "Transcription failed. Please use text input."}
                )

        length = int(self.headers.get("Content-Length", 0))

        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "invalid JSON"})

        if self.path == "/api/triage":
            try:
                return self._send(200, STATE["engine"].predict_one(body))
            except Exception as e:
                return self._send(200, dict(
                    triage_level="ABSTAIN",
                    level_name="System error - assess manually",
                    department="",
                    red_flags=[],
                    reasons=[f"Engine error: {e}"],
                    confidence=0
                ))

        if self.path == "/api/feedback":
            new = not os.path.exists(STATE["audit_path"])

            with open(STATE["audit_path"], "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)

                if new:
                    w.writerow([
                        "time", "complaint", "ai_level",
                        "nurse_level", "action", "reason"
                    ])

                w.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    body.get("complaint", "")[:200],
                    body.get("ai_level"),
                    body.get("nurse_level"),
                    body.get("action"),
                    body.get("reason", "")[:200]
                ])

            return self._send(200, {"ok": True})

        return self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    load_state(a.data)
    print(f"OPD Triage Assistant running on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
