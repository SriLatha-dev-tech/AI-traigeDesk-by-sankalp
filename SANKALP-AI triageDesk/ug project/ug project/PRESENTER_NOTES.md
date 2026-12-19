# Presenter Notes: OPD Triage Assistant (H1)

How to explain the project to students and judges: what the model is, how it works, which files to show, and how to demo the UI.

---

## 0. The 30-second pitch (say this first)

> "A government OPD sees 800 patients a day with 2 doctors. Patients are seen in arrival order, so a heart attack waits behind 40 people with fever. A nurse has 30 seconds to decide who is urgent.
> We built an assistant that reads the intake form and the patient's complaint in Hindi, Hinglish, Bengali, Telugu, Tamil or English. It gives a triage level from 1 to 5, a department, and the danger signs it found. It is built to be **safe**: missing an emergency costs 20 times more than being over-careful. Hard-coded rules override the AI on dangerous vital signs. When it cannot tell, it says 'send to nurse now'. The nurse always has the final say."

Key numbers to remember:

| What | Number |
|---|---|
| Emergencies caught (recall) | **97.5 %** (834 of 855) |
| Same, on a week the model never saw | **97.2 %** |
| Official primary score | **0.933** (pack baseline 0.465) |
| Emergency wait time | **34 min → 0.6 min** |
| Time per patient | **~8 ms** |

---

## 1. The problem in simple words

- **Triage** means deciding who needs a doctor first.
- The 5 levels:

| Level | Name | Example | See doctor within |
|---|---|---|---|
| 1 | Resuscitation | unconscious, SpO₂ 80 | immediately |
| 2 | Emergent | chest pain, snakebite, stroke | 10–15 min |
| 3 | Urgent | suspected fracture, high fever 39.5 | 30–60 min |
| 4 | Less urgent | fever needing a blood test, cut needing stitches | 2 h |
| 5 | Non-urgent | cold, prescription refill, glasses | routine |

- **"True emergency"** = Level 1 or 2. About 4 % of patients.
- **What makes it hard:**
  1. **Messy language.** "mujhe 3 din se bukhar hai", "seene mein dard", Devanagari, Bengali in English letters, typos, ALL CAPS.
  2. **Messy vitals.** Temperature 98.6 typed in the °C box, BP 0/0, SpO₂ 999, pulse 922.
  3. **Patients mislead.** "thoda sa" can hide something serious, and "EMERGENCY!!" can be a toothache. A heart attack in an elderly diabetic may be described only as "gas".

---

## 2. The most important idea: asymmetric cost

**Teach this first. It is the heart of the project.**

The official scorer (`evaluate.py`) charges a cost for every mistake:

| Mistake | Cost |
|---|---|
| Missed a true emergency (gave it Level 3, 4 or 5) | **20** |
| Under-triage of a non-emergency | 2 per level |
| Over-triage (too urgent) | 1 per level (max 4) |
| Abstain ("send to nurse") on a normal patient | 1.5 |
| Abstain on an emergency or an unreadable form | 0 |

**Lesson for students:** a model tuned for plain *accuracy* does badly here. It picks the *most likely* level, but a 10 % chance of an emergency is already too dangerous to ignore.

Show them this table (from our results):

| System | Emergencies caught | Missed | Score |
|---|---|---|---|
| Plain-accuracy ML | 80.7 % | 165 | 0.853 |
| **Our cost-aware ML** | **97.5 %** | **21** | **0.933** |

Both use the same AI. The only difference is **how we turn probabilities into a decision.**

### Example on the board

The model says a patient's probabilities are: Level 2 = 10 %, Level 4 = 90 %.

- **If we say Level 4:** 10 % × 20 (missed emergency) = **2.0** expected cost
- **If we say Level 2:** 90 % × 2 (over-triage by 2 levels) = **1.8** expected cost

→ Choose **Level 2**, even though Level 4 is far more likely. **This is decision theory, not just prediction.**

We also multiply the emergency probability by a **safety factor α = 1.5**. α was chosen automatically by trying many values and keeping the one with the best official score.

---

## 3. What model is used and how it works

### 3.1 Not a large language model

We used **classical machine learning**:

- **Text → numbers:** TF-IDF on **character n-grams (2–5 letters)** and **word n-grams (1–2 words)**
- **Classifier:** **Logistic Regression** (scikit-learn)

**Why this choice (judges will ask):**

| Reason | Explanation |
|---|---|
| Works in all the languages | Character pieces like "dard", "seen", "bukh" match even with typos ("feevr") and mixed scripts. No translator needed. |
| Fast | ~8 ms per patient on an ordinary PC. The nurse has under 60 s. |
| Offline and cheap | No GPU, no internet. A district hospital can run it. |
| Gives probabilities | We need probabilities for the cost calculation. |
| Explainable | We can show which phrases and rules caused the decision. |

### 3.2 What TF-IDF char n-grams means (simple explanation)

"seene mein dard" is broken into small pieces: `se`, `see`, `seen`, `een`, `ne m`, `dar`, `dard` … Each piece gets a weight: frequent in this complaint but rare overall = more important. So the complaint becomes a long list of numbers that a model can learn from.

### 3.3 Other features added

- **Cleaned vitals** (BP, pulse, temperature, SpO₂), plus "is missing" and "looked wrong" markers
- **Age bands** (< 3 months, < 1 y, < 5 y, … ≥ 60), sex, pregnancy, arrival mode (ambulance patients are 30 % emergencies; walk-ins 2 %)
- **Known conditions and medicines** ("sugar", "BP", "insulin", "chemo")
- **A multilingual danger lexicon:** ~360 red-flag phrases such as "saanp ne kaata", "seene mein jakdan", "jhatke", "kalai kaat" and "बेहोश", plus ~90 context phrases ("thoda sa", "emergency", "my son"…)
- **Which vital-sign rules fired**

### 3.4 Four model "heads" (all Logistic Regression)

1. **Level model:** probability of true level 1, 2, 3, 4 and 5
2. **Abstain model:** probability that abstaining is safe (the form is unreadable or the patient is an emergency)
3. **Department model:** which of the 12 departments (trained on non-emergency patients)
4. **Red-flag models:** one small model per danger sign (28 of them), each with its own tuned threshold

---

## 4. The 6-step decision pipeline (draw this on the board)

```
Intake form
   │
1. CLEAN VITALS      98.6 → °F → 37 °C,  BP 0/0 → missing,  SpO₂ 999 → 99,  pulse 922 → 92
   │
2. ML MODELS         probabilities for each level, department, red flags
   │
3. COST-AWARE CHOICE pick the level with the LOWEST expected cost
   │
4. HARD RULES        critical vitals / never-miss words → force Level 1 or 2
   │                 final level = the MORE URGENT of (model, rules)
5. ABSTAIN?          unreadable form → "CANNOT ASSESS – SEND TO NURSE NOW"
   │
6. NURSE DECIDES     Accept or Override → saved to an audit log
```

### Step 4: the mandatory rule layer (the problem statement requires showing this)

**Vital-sign rules** (always override the AI):

- SpO₂ < 85 → **Level 1**
- Systolic BP < 80 (adults), or below the child limit → **Level 1**
- Heart rate < 60 in a child under 8 → **Level 1**
- SpO₂ < 92, temperature ≤ 35, very fast or slow pulse for the age, BP ≤ 90 or ≥ 220, pregnant with BP ≥ 160/110, fever in a baby under 3 months → **Level 2**

**Text rules** (never-miss phrases, at least Level 2): snakebite, poison or pesticide, fits, stroke signs, suicidal, scorpion, baby not moving, bleeding after delivery, vomiting blood, lip/face swelling, low sugar, sudden worst headache, testicle pain, lime in the eye, fever + bleeding gums (dengue).

**Smart detail to mention:** each text rule is switched on only if the training data shows that escalating is worth it. We also tested making the amber (Level 3) vital rules hard overrides. That only added unnecessary over-triage, so they stay as model inputs. **We tested our own rules instead of assuming they help.**

### Step 5: abstention

- The complaint is meaningless ("?", "OPD", "dikhana hai", blank) **and** at most one believable vital → **ABSTAIN**
- Or the model is unsure **and** the patient might be an emergency → ABSTAIN is the cheapest option
- Result: abstained on 635 patients, including **all 413** genuinely unreadable forms

---

## 5. How we know it works (evaluation)

- **5-fold out-of-fold testing:** the data is split into 5 parts. Each part is predicted by a model trained on the other 4. Every patient is scored by a model that **never saw them**.
- **Time-split test:** train on 3–22 August, test on 23–29 August, like real deployment. Recall **97.2 %**, score **0.927**.
- **The official `evaluate.py` is used for every number.** We did not write our own scorer.

---

## 6. Which files to explain (in this order)

All are in `H1_OPD_Triage/`.

| # | File | What to say | Time |
|---|---|---|---|
| 1 | `README.md` | Overview, results table, how to run | 30 s |
| 2 | `FULL_CODE/triage/vitals.py` | **Show this one.** `clean_vitals()` fixes wrong entries. `ESCALATION_RULES` is the hard-coded rule list: each line is one rule (ID, level, description, condition). | 1–2 min |
| 3 | `FULL_CODE/triage/lexicon.py` | Multilingual danger phrases. `HARD_TEXT_RULES` lists the never-miss phrases. | 1 min |
| 4 | `FULL_CODE/triage/features.py` | Turns a form into numbers: TF-IDF text + vitals + age + lexicon hits. | 1 min |
| 5 | `FULL_CODE/triage/engine.py` | **The brain.** `expected_costs()` is the cost formula. `decide()` runs choose → rule override → abstain → explanation. | 2 min |
| 6 | `FULL_CODE/train.py` | Trains the models, runs the 5-fold test, tunes α against the official score, runs the time-split test, writes the submission. | 1 min |
| 7 | `FULL_CODE/simulate_wait.py` | Replays each day with 2 doctors: arrival order vs triage order (stretch goal). | 30 s |
| 8 | `FULL_CODE/app/server.py` + `app/static/index.html` | The web app: a small Python server plus one HTML page. | 30 s |
| 9 | `submission/H1_predictions.csv` | The final answer file for the 8,872 test patients. | 10 s |

Files from the organisers (unchanged): `evaluate.py`, `baseline.py`, `PACK_README.md`.

**If you only have time for 2 files:** `vitals.py` (the rules) and `engine.py` (the cost-aware decision).

---

## 7. Live UI demo, step by step (about 5 minutes)

**Start it** (PowerShell, one line):
```
cd "C:\Users\gopia\Downloads\ug project\H1_OPD_Triage"; Start-Process "http://localhost:8000"; python FULL_CODE/app/server.py --port 8000
```
Refresh the browser once if it opens before the server is ready. Before the demo, make the browser full screen and zoom to about 110 % so students can read it.

Point at the **green "Emergency recall 97.5 %" pill** in the top-right corner. It is always visible on purpose.

### Tab 1: Triage desk (click the demo-case buttons)

| Click | What happens | What to say |
|---|---|---|
| **Classic chest pain** | Level 2, Emergency, red flag *Chest pain cardiac* with the matched words | "It reads Hinglish and shows **why**: the phrases that triggered the flag. Look at the speed at the bottom: a few milliseconds." |
| **Atypical heart attack ('gas')** | Level 2 | "An elderly diabetic who only says *ghabrahat, gas, pasina*. A tired nurse might send her to the queue. The model learned this atypical pattern." |
| **Under-reporter, SpO₂ 84** | Level 1 and a **red OVERRIDE banner**: "model said Level 4, rules require Level 1" | **Pause here, it's the most important moment.** "The patient says 'just a little cough, I have to go to work'. The AI believed her and said Level 4. Our hard-coded rule saw SpO₂ 84 and forced Level 1. **Rules always beat the AI on dangerous vitals.**" |
| **Febrile infant, temp in °F** | Level 2, with the note "100.8 looks like °F, converted to 38.2 °C" | "Data entry mistakes are fixed before the rules run. A baby under 3 months with fever is always an emergency." |
| **Snakebite, no symptoms yet** | Level 2 | "Any snakebite is an emergency, even if the patient says 'just give me medicine'." |
| **Over-reporter (toothache)** | Level 5, Dental | "'EMERGENCY! Very bad pain!' It's a toothache. We don't panic at loud words." |
| **Unassessable form** | Purple **CANNOT ASSESS – SEND TO NURSE NOW** | "The complaint is '?' and the vitals are impossible. The system admits it doesn't know. That's safer than guessing." |
| **Child diarrhoea (Devanagari)** | Level 2, severe dehydration | "It reads Hindi script too." |
| **Dengue warning (Telugu)** | Level 2 via the dengue text rule | "Telugu in English letters: fever + bleeding gums = dengue warning sign." |

**On any result, scroll down and explain the two bar charts:**
- *Probability of true level:* what the AI thinks
- *Expected cost of each option:* the lowest bar wins; then the rules can only make it more urgent

**Show human control:** choose *Override to… 3*, type a reason, click **Save override**. "The nurse is always in charge, and every override is saved to `reports/audit_log.csv` for review."

**Optional live test** (tested; gives Level 2 + *Resp distress*): age 65, M, brought by family, BP 130/80, pulse 118, temp 37.2, SpO₂ 89, complaint `saans bahut phool rahi hai, bol nahi pa rahe, hont neele`, then press **Ctrl+Enter**.
Tip: always type the vitals when typing live. With a vague complaint and **no vitals**, the model can under-call; the rules need numbers to work. That itself is a good teaching point.

### Tab 2: Live queue

Click **Load another slice of the morning**. "These are 30 real test-day arrivals. On the left is today's arrival order. On the right is our order: the emergencies jump to the top."

### Tab 3: Safety rules

"This is the mandatory escalation layer. Every rule is visible. **OVERRIDE** means the rule beats the AI. The text-rule table shows how often each rule fired in the data and how often it was really an emergency."

### Tab 4: Performance

1. The big green tile: **97.5 % of emergencies caught.**
2. The table: "Plain accuracy catches only 80.7 %. Same AI, smarter decision = 97.5 %."
3. The α chart: "We tuned the safety factor on the official score, not on accuracy."
4. The confusion matrix: "The **red cells** are the emergencies we still miss. We show them openly."
5. Time split: "On a week the model never saw: 97.2 %."

### Tab 5: Wait time

"We replayed every day with the same 2 doctors. Emergencies used to wait **34 minutes**. With triage they wait **under 1 minute**. The honest trade-off: Level 5 patients wait longer, 35 → 71 minutes. The ageing rule moves anyone waiting too long up the queue."

### Tab 6: Responsibility

"It assists the nurse; it doesn't replace her. There are hard rules, it can abstain, every decision is explained and logged, and all the data is synthetic and not for clinical use."

---

## 8. Questions students and judges may ask

**Q: Why not use ChatGPT or another large language model?**
A: It would be slow, need internet, cost money per patient, and not give calibrated probabilities. Our model runs in milliseconds, offline, on a basic PC. It also reaches 97.5 % emergency recall, which shows the simpler model is enough.

**Q: Why Logistic Regression and not deep learning?**
A: 21,000 records with repeated phrasing patterns. A linear model on character n-grams is strong here, fast and explainable. Its probabilities work well for the cost calculation.

**Q: What if the AI is wrong?**
A: (1) Hard rules catch dangerous vitals and never-miss words. (2) It abstains when unsure. (3) The nurse can override, and every override is logged.

**Q: Don't you over-triage a lot?**
A: Yes, on purpose. Over-triage costs 1 per level, while a missed emergency costs 20. Most of our remaining cost is over-triage, which is the safe kind of mistake.

**Q: Why do 21 emergencies still get missed?**
A: Some are invisible on the form, e.g. a complaint of just "OPD" with normal vitals. Others are rare phrasings in less common languages. More multilingual data would help.

**Q: How did you handle wrong vital entries?**
A: The plausibility checks in `vitals.py`: °F conversion, missing decimal points, BP 0/0 treated as not measured, swapped BP boxes, repeated digits, SpO₂ 999. Anything still impossible is ignored and flagged for the nurse to re-measure.

**Q: Is your result honest?**
A: Every number comes from the official `evaluate.py`, using patients the model never trained on, plus a separate future-week test. One caveat we state openly: some danger phrases were added after studying missed cases, so the hidden test score is the truly unbiased check.

**Q: Could this be used in a real hospital tomorrow?**
A: No. The data is synthetic and the rubric is simplified. A real deployment needs clinical validation, approval from doctors, monitoring for changes such as monsoon fever season, and more languages.

---

## 9. Mini glossary for students

| Term | Meaning |
|---|---|
| **Triage** | Sorting patients by urgency |
| **Recall / sensitivity** | Of all true emergencies, what share did we catch? |
| **Under-triage** | Giving a patient a lower urgency than they need (dangerous) |
| **Over-triage** | Giving a patient a higher urgency than they need (wastes some time, safe) |
| **Abstain** | The system says "I can't tell, a human must check" |
| **TF-IDF** | A way to turn text into numbers by weighting important word pieces |
| **n-gram** | A piece of n letters or n words |
| **Logistic Regression** | A simple model that outputs probabilities |
| **Expected cost** | Probability of each outcome × its cost, added up |
| **Out-of-fold** | Testing each record with a model that didn't train on it |
| **Red flag** | A danger sign that makes a patient at least Level 2 |
| **FCFS** | First-come-first-served: the current system |
| **Human-in-the-loop** | A person reviews and can change every AI decision |
