#!/usr/bin/env bash
# One-click: train (if needed), simulate wait times, start the demo at http://localhost:8000
set -e
cd "$(dirname "$0")/.."
[ -f FULL_CODE/models/engine.pkl ] || python3 FULL_CODE/train.py --data data --submission submission/H1_predictions.csv
[ -f FULL_CODE/reports/wait_sim.json ] || python3 FULL_CODE/simulate_wait.py --data data
python3 FULL_CODE/app/server.py --port 8000
