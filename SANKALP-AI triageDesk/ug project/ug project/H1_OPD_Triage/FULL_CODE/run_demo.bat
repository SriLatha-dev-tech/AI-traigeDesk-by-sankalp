@echo off
REM One-click: train (if needed), simulate wait times, start the demo at http://localhost:8000
cd /d "%~dp0.."
if not exist FULL_CODE\models\engine.pkl python FULL_CODE\train.py --data data --submission submission\H1_predictions.csv
if not exist FULL_CODE\reports\wait_sim.json python FULL_CODE\simulate_wait.py --data data
start "" http://localhost:8000
python FULL_CODE\app\server.py --port 8000
