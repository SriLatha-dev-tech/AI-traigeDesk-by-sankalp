# H1 · OPD Triage Assistant (safety-first, nurse-in-the-loop)

A clinician-assisting triage tool for an overloaded government OPD: 800 walk-ins a day, 2 doctors, one nurse with ≤ 60 s per patient.
From the intake form and a free-text complaint in any of the languages patients actually use, it returns:

* a **triage level 1–5**, or **ABSTAIN: "cannot assess, send to nurse now"**
* the **department** to send the patient to
* the **red-flag symptoms** it detected, with the exact phrases that triggered each one
* which **hard-coded escalation rules** fired and whether they **overrode** the model

> All data is synthetic (TalentAP Mega Hackathon 2026). The rubric is simplified and **not for clinical use**. The tool recommends; the nurse decides.

---

## Results (official `evaluate.py`)

| System | Emergency recall | Missed emergencies | **Primary score** | Safety | Dept acc. | Red-flag F1 |
|---|---|---|---|---|---|---|
| Pack baseline (rules + keywords) | 55.4 % | 381 / 855 | 0.465 | 0.420 | 64.9 % | 0.365 |
| Plain-accuracy ML (argmax, no rules, no abstain) | 80.7 % | 165 / 855 | 0.853 | 0.849 | 95.6 % | 0.860 |
| Our model without the rule layer | 96.6 % | 29 / 855 | 0.933 | 0.932 | 96.2 % | 0.842 |
| **Ours: cost-aware ML + rule layer + abstain** | **97.5 %** | **21 / 855** | **0.933** | 0.928 | 95.7 % | 0.860 |
| Ours, honest time split (train 3–22 Aug → test 23–29 Aug) | 97.2 % | 6 / 215 | 0.927 | 0.925 | 95.4 % | 0.822 |

* Training-set rows use **5-fold out-of-fold predictions**: no visit is scored by a model that saw it in training.
* Abstained on 635 visits, which includes **all 413 truly unassessable** forms.
* Speed: ~8 ms for one patient in the UI and ~0.3 ms per patient in batch, on a laptop CPU. No GPU and no internet needed.
* **Stretch goal: wait times.** We replayed every training day with 2 doctors and the logged consult times, using our out-of-fold triage. Mean wait for **true emergencies fell from 34 min (FCFS) to 0.6 min (−98 %)**, and the share seen within 15 min rose from **37 % to 99.8 %**. The FCFS replay reproduces the log's own timestamps exactly. The cost is borne by Level 5 patients (35 → 71 min). Ageing (+1 priority level per 60 min waited) stops anyone being starved.

The test submission is `submission/H1_predictions.csv` (8,872 rows, all 5 columns, validated with `evaluate.load_submission`).

### Why plain accuracy is the wrong target
A missed emergency costs **20**, while over-triaging a mild case costs **1 per level**. The accuracy-optimal model (argmax) has a high exact-level accuracy but misses 165 emergencies. Our model doesn't pick the most likely level. It picks the level with the **lowest expected cost** under the official cost table, and a safety factor α (tuned on out-of-fold data, see the Performance tab) inflates the emergency probability first. We deliberately accept cheap over-triage to avoid expensive misses.

---

## How a decision is made

```
intake form ──► 1. vital plausibility check ──► 2. ML probabilities ──► 3. cost-aware choice ──► 4. HARD RULE OVERRIDE ──► 5. abstain? ──► 6. nurse accepts / overrides (audit log)
```

1. **Vital plausibility check** (`triage/vitals.py`): 98.6 in the °C box → °F, converted; 391 → 39.1; 3.7 → 37; BP 0/0 → not measured; systolic < diastolic → swapped back; pulse 922 → 92 (repeated digit); SpO₂ 990/999 → 99. Anything else that's impossible is ignored and shown to the nurse to re-measure.
2. **ML models** (`triage/features.py`, `triage/engine.py`): character 2–5-gram and word n-gram TF-IDF on the complaint. That handles English, Hinglish, Devanagari and Bengali/Telugu/Tamil/Marathi in Latin script without a translator, and it copes with typos ("feevr", "dastttt"). On top: a multilingual lexicon of ~360 red-flag phrases plus ~90 context phrases, the cleaned vitals with missing/suspect indicators, age bands, pregnancy, arrival mode, known conditions and medicines. Logistic-regression heads predict P(level 1–5), P(abstaining is safe), the department, and each of the 28 red-flag codes.
3. **Cost-aware choice**: expected cost of each of ABSTAIN, L1…L5 under the official cost table. The lowest wins.
4. **Mandatory hard-coded escalation rules** (shown in the demo's *Safety rules* tab). Final level = min(model, rules), so the model can never lower what a rule demands.
   * **Vital rules (primer §3/§8)**: SpO₂ < 85 → L1; age-specific shock BP (PALS) → L1; child bradycardia → L1; SpO₂ < 92, temp ≤ 35, age-banded tachycardia, adult HR ≥ 131 or ≤ 40, SBP ≤ 90 or ≥ 220, pregnancy BP ≥ 160/110, febrile or cold infant < 3 months → L2.
   * **Text rules (never-miss phrases)**: snakebite, poisoning, seizure, stroke, suicidal, scorpion, reduced fetal movement, post-partum or pregnancy bleeding, GI bleed, anaphylaxis, hypoglycaemia, thunderclap headache, testicular torsion, eye emergency, and fever + bleeding (dengue warning) → at least L2. A text rule is switched on only if P(true emergency | rule fires) on the training data is high enough that escalating is cost-optimal.
   * Amber (L3) vital rules were also tested as hard overrides. Tuning showed they only add over-triage cost, so they stay as model features. Tuning picked `rule_max_level = 2`.
5. **Abstention**: forced when the complaint is uninformative ("?", "OPD", "dikhana hai", blank) **and** there is ≤ 1 believable vital (primer §7). It is also chosen when it is the cheapest action: the model is unsure **and** the case may be an emergency.
6. **Human in the loop**: every result has *Accept* and *Override*, and both are written to `FULL_CODE/reports/audit_log.csv`.

---

## Setup and run

Needs Python 3.9+ and `numpy pandas scipy scikit-learn joblib`. No web framework: the demo server is Python's standard library.

```bash
pip install -r FULL_CODE/requirements.txt
```

Put the pack's data files in `data/` at the project root (`intake_train.csv`, `train_labels.csv`, `intake_test.csv`, `arrival_log.csv`, …). `data/` and the trained model are git-ignored, as the rules require.

**1. Train, tune and write the submission** (~14 min on a laptop. Writes `FULL_CODE/models/engine.pkl`, `FULL_CODE/reports/metrics.json` and `submission/H1_predictions.csv`):
```bash
python FULL_CODE/train.py --data data --submission submission/H1_predictions.csv
```
If you change only the decision layer or the text rules, add `--reuse-oof` to skip the 5-fold refits (~6 min).

**2. Wait-time simulation** (stretch goal, ~10 s):
```bash
python FULL_CODE/simulate_wait.py --data data
```

**3. Start the demo**, then open http://localhost:8000:
```bash
python FULL_CODE/app/server.py --port 8000
```
On Windows, `FULL_CODE\run_demo.bat` does steps 1–3 and opens the browser. On Mac/Linux, use `bash FULL_CODE/run_demo.sh`.

**Optional:**
```bash
python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv
```
```bash
python FULL_CODE/evaluate.py --submission FULL_CODE/reports/oof_predictions.csv --truth data/train_labels.csv
```

---

## 5-minute demo script

1. **Problem (30 s).** 800 patients, 2 doctors, first-come-first-served: a chest-pain patient waits behind 40 fevers.
2. **Triage desk → "Classic chest pain"** (Hinglish): L2, Emergency, *Chest pain cardiac* flag with the phrases that triggered it. Point at the ~10 ms latency.
3. **"Atypical heart attack ('gas')"**: an elderly diabetic who only says *ghabrahat, gas, pasina*. Still caught.
4. **"Under-reporter, SpO₂ 84"**: the patient says *thodi si khansi, koi badi baat nahi*. The model alone says L4, then the red banner appears: **ESCALATION RULE OVERRIDE → L1** (`R1_SPO2_CRIT`). *This is the mandatory rule layer.*
5. **"Febrile infant, temp in °F"**: 100.8 typed in the °C box is converted to 38.2 °C, and the infant-fever rule escalates to L2.
6. **"Over-reporter (toothache)"**: *EMERGENCY! bahut tez dard* → L5 Dental. We don't panic on adjectives.
7. **"Unassessable form"**: "?" with BP 0/0 and SpO₂ 999 → **CANNOT ASSESS – SEND TO NURSE NOW**.
8. **Nurse decision**: click *Override* to show the human stays in charge and the action is audited.
9. **Live queue**: the same 30 test-day arrivals in FCFS order vs triage order. The emergencies jump to the top.
10. **Performance**: **emergency recall 97.5 %** (time split 97.2 %), the plain-accuracy vs cost-aware table, the α tuning curve, and the confusion matrix with the remaining misses in red.
11. **Wait time**: emergencies 34 → 0.6 min. Be honest that Level 5 patients wait longer.
12. **Responsibility**: assisting, not replacing. Limits and next steps.

---

## Project layout

```
README.md                 this file
submission/H1_predictions.csv
FULL_CODE/
  triage/vitals.py        plausibility checks + HARD-CODED escalation rules (primer §3, §8)
  triage/lexicon.py       multilingual red-flag lexicon + hard text rules + uninformative-text list
  triage/features.py      context building + sparse feature matrix
  triage/engine.py        TriageEngine: models → cost-aware decision → rule override → abstain → explanation
  train.py                5-fold OOF, tuning on the official score, time-split check, final fit, submission
  predict.py              batch inference with the saved engine
  simulate_wait.py        FCFS vs triage discrete-event simulation (stretch goal)
  app/server.py           zero-dependency HTTP server + JSON API (/api/triage, /api/queue, /api/meta, /api/feedback)
  app/static/index.html   nurse UI: triage desk, live queue, safety rules, performance, wait time, responsibility
  app/demo_cases.json     12 scripted demo patients
  evaluate.py, baseline.py, PACK_README.md   from the organisers' pack (unchanged)
  reports/                metrics.json, wait_sim.json, oof_predictions.csv (generated)
  run_demo.bat / run_demo.sh
```

---

## Assumptions, limits and honest caveats

* Only the intake form is used: no labs, ECG or imaging. Respiratory rate isn't recorded, so breathing problems come from the text and SpO₂.
* Labels describe the **true** clinical state, but we only see the recorded one. Some emergencies are invisible on the form (e.g. a complaint of "OPD" with normal vitals). The remaining misses are mostly rare-language phrasings.
* Some lexicon and text-rule phrases were added after reading the training set's missed emergencies. The out-of-fold and time-split numbers therefore carry slight optimism for those rules. The hidden test score is the unbiased check.
* Prioritising emergencies makes Level 5 patients wait longer (35 → 71 min on average). Ageing limits this, and the hospital should set the ageing rate.
* A real deployment would need prospective validation, clinical governance sign-off, drift monitoring (e.g. monsoon fever season), language coverage beyond what we saw in training, and a regular review of nurse overrides.
