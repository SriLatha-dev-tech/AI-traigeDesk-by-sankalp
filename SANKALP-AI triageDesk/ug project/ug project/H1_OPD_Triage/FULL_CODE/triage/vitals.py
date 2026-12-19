"""Vital-sign cleaning and the MANDATORY hard-coded escalation rule layer (primer Sections 3 and 8).

Every rule here is deterministic, auditable and overrides the ML model: the final level is
min(model_level, rule_level). Rules run on RECORDED vitals after a plausibility check, because
recorded vitals can be mis-entered (98.6 in a degC column, BP 0/0, SpO2 999, pulse 922).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def _num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


@dataclass
class CleanVitals:
    sbp: float | None = None
    dbp: float | None = None
    hr: float | None = None
    temp: float | None = None
    spo2: float | None = None
    notes: list = field(default_factory=list)      # human-readable data-quality notes for the nurse
    suspect: list = field(default_factory=list)    # vitals that were present but unbelievable

    @property
    def n_usable(self):
        return sum(v is not None for v in (self.sbp, self.hr, self.temp, self.spo2))

    def as_dict(self):
        return dict(sbp=self.sbp, dbp=self.dbp, hr=self.hr, temp=self.temp, spo2=self.spo2,
                    notes=self.notes, suspect=self.suspect, n_usable=self.n_usable)


def clean_vitals(bp_s, bp_d, pulse, temp, spo2) -> CleanVitals:
    v = CleanVitals()
    s, d = _num(bp_s), _num(bp_d)
    if s is not None and d is not None and s == 0 and d == 0:
        v.notes.append("BP 0/0 treated as 'not measured'")
        s = d = None
    if s is not None and d is not None and s < d:
        s, d = d, s
        v.notes.append("BP systolic/diastolic swapped (entered in the wrong boxes)")
    if s is not None:
        if 50 <= s <= 260:
            v.sbp = s
        elif s > 0:
            v.suspect.append("bp")
            v.notes.append(f"Systolic {s:g} is not physically plausible - ignored")
    if d is not None and 20 <= d <= 160:
        v.dbp = d

    p = _num(pulse)
    if p is not None:
        if 25 <= p <= 250:
            v.hr = p
        elif 250 < p <= 2500 and 25 <= p // 10 <= 250:
            v.hr = float(p // 10)
            v.notes.append(f"Pulse {p:g} looks like a repeated digit - read as {v.hr:g}")
        else:
            v.suspect.append("hr")
            v.notes.append(f"Pulse {p:g} is not plausible - re-check manually")

    t = _num(temp)
    if t is not None:
        if 30 <= t <= 45:
            v.temp = t
        elif 86 <= t <= 113:
            v.temp = round((t - 32) * 5 / 9, 1)
            v.notes.append(f"Temperature {t:g} looks like degF - converted to {v.temp:g} degC")
        elif 300 <= t <= 450:
            v.temp = t / 10
            v.notes.append(f"Temperature {t:g} is missing a decimal point - read as {v.temp:g} degC")
        elif 3.0 <= t <= 4.5:
            v.temp = t * 10
            v.notes.append(f"Temperature {t:g} has a misplaced decimal point - read as {v.temp:g} degC")
        else:
            v.suspect.append("temp")
            v.notes.append(f"Temperature {t:g} is not plausible - re-check manually")

    o = _num(spo2)
    if o is not None:
        if 50 <= o <= 100:
            v.spo2 = o
        elif o in (990, 999):
            v.spo2 = 99.0
            v.notes.append(f"SpO2 {o:g} is a typo - read as 99%")
        elif o == 0:
            v.notes.append("SpO2 0 treated as 'not measured'")
        else:
            v.suspect.append("spo2")
            v.notes.append(f"SpO2 {o:g} is not plausible - re-check with the oximeter")
    return v


def pals_hypotension(age_years: float) -> float:
    if age_years < 1 / 12:
        return 60
    if age_years < 1:
        return 70
    return 70 + 2 * int(age_years)


# --------------------------------------------------------------------------- the escalation rules
# Each rule: (id, level, human description, predicate(age, preg, v) -> bool).  Shown verbatim in the demo.
def _lt(x, t):
    return x is not None and x < t


def _le(x, t):
    return x is not None and x <= t


def _ge(x, t):
    return x is not None and x >= t


def _gt(x, t):
    return x is not None and x > t


ESCALATION_RULES = [
    # ---- Level 1: resuscitation
    ("R1_SPO2_CRIT", 1, "SpO2 < 85% (any age)", lambda a, p, v: _lt(v.spo2, 85)),
    ("R1_SHOCK_ADULT", 1, "Systolic BP < 80 mmHg, age >= 10 y", lambda a, p, v: a >= 10 and _lt(v.sbp, 80)),
    ("R1_SHOCK_CHILD", 1, "Systolic BP below PALS limit, child < 10 y (<60 / <70 / <70+2*age)",
     lambda a, p, v: a < 10 and _lt(v.sbp, pals_hypotension(a))),
    ("R1_BRADY_CHILD", 1, "Heart rate < 60 /min, child < 8 y", lambda a, p, v: a < 8 and _lt(v.hr, 60)),
    # ---- Level 2: danger-zone vitals
    ("R2_SPO2", 2, "SpO2 < 92% (any age)", lambda a, p, v: _lt(v.spo2, 92)),
    ("R2_HYPOTHERMIA", 2, "Temperature <= 35.0 degC (any age)", lambda a, p, v: _le(v.temp, 35.0)),
    ("R2_HR_INFANT", 2, "Heart rate > 180, age < 3 months", lambda a, p, v: a < 0.25 and _gt(v.hr, 180)),
    ("R2_HR_TODDLER", 2, "Heart rate > 160, age 3 months - 3 y", lambda a, p, v: 0.25 <= a < 3 and _gt(v.hr, 160)),
    ("R2_HR_CHILD", 2, "Heart rate > 140, age 3 - 8 y", lambda a, p, v: 3 <= a < 8 and _gt(v.hr, 140)),
    ("R2_HR_SCHOOL", 2, "Heart rate > 120 or <= 40, age 8 - 16 y",
     lambda a, p, v: 8 <= a < 16 and (_gt(v.hr, 120) or _le(v.hr, 40))),
    ("R2_HR_ADULT", 2, "Heart rate >= 131 or <= 40, age >= 16 y (NEWS2)",
     lambda a, p, v: a >= 16 and (_ge(v.hr, 131) or _le(v.hr, 40))),
    ("R2_SBP_LOW", 2, "Systolic BP <= 90 mmHg, age >= 10 y", lambda a, p, v: a >= 10 and _le(v.sbp, 90)),
    ("R2_SBP_HIGH", 2, "Systolic BP >= 220 mmHg, age >= 16 y", lambda a, p, v: a >= 16 and _ge(v.sbp, 220)),
    ("R2_PREG_BP", 2, "Pregnant with BP >= 160 systolic or >= 110 diastolic",
     lambda a, p, v: p == "Y" and (_ge(v.sbp, 160) or _ge(v.dbp, 110))),
    ("R2_INFANT_FEVER", 2, "Infant < 3 months with temperature >= 38.0 degC (RF_HIGH_FEVER_INFANT)",
     lambda a, p, v: a < 0.25 and _ge(v.temp, 38.0)),
    ("R2_INFANT_COLD", 2, "Infant < 3 months with temperature < 36.0 degC", lambda a, p, v: a < 0.25 and _lt(v.temp, 36.0)),
    # ---- Level 3: amber vitals
    ("R3_SPO2", 3, "SpO2 92-93%", lambda a, p, v: v.spo2 is not None and 92 <= v.spo2 <= 93),
    ("R3_FEVER", 3, "Temperature >= 39.1 degC, age >= 3 months", lambda a, p, v: a >= 0.25 and _ge(v.temp, 39.1)),
    ("R3_HR_ADULT", 3, "Heart rate 111-130, age >= 16 y", lambda a, p, v: a >= 16 and v.hr is not None and 111 <= v.hr <= 130),
    ("R3_PREG_BP", 3, "Pregnant with BP 140-159 / 90-109",
     lambda a, p, v: p == "Y" and (_ge(v.sbp, 140) or _ge(v.dbp, 90))),
    # ---- Infants are never level 5
    ("R4_INFANT_FLOOR", 4, "Infant < 3 months is never Level 5", lambda a, p, v: a < 0.25),
]


def apply_escalation_rules(age: float, preg: str, v: CleanVitals):
    """Returns (rule_level or None, [fired rules]). rule_level is the most urgent level any rule demands."""
    fired = [dict(id=rid, level=lvl, rule=desc) for rid, lvl, desc, fn in ESCALATION_RULES if fn(age, preg, v)]
    return (min(f["level"] for f in fired) if fired else None), fired


def rules_table():
    return [dict(id=rid, level=lvl, rule=desc) for rid, lvl, desc, _ in ESCALATION_RULES]
