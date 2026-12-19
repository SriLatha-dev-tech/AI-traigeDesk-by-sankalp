"""Multilingual red-flag lexicon (English, Hinglish, transliterated Hindi, Devanagari, Bengali/Telugu/Tamil/Marathi
in Latin script). Used three ways:
  1. as features for the ML models,
  2. to highlight the exact phrases that triggered a flag (explainability for the nurse),
  3. as a high-precision TEXT escalation layer for a handful of never-miss emergencies (HARD_TEXT_RULES).
"""
from __future__ import annotations

import re
import unicodedata

RF_LEXICON = {
    "RF_CHEST_PAIN_CARDIAC": ["chest pain", "chest mein dard", "seene mein", "seene pe", "sine mein", "chhati", "chest heav",
                              "chhest", "chest tight", "pressure in chest", "seene mein jakdan", "baayen haath", "left hand",
                              "left arm", "ghabrahat", "ghabrahat", "buke byatha", "bke byatha", "nenju vali", "chaati noppi",
                              "chhatit dukh", "thanda pasina", "profuse sweating", "sweating a lot", "pasina pasina",
                              "सीने", "छाती", "घबराहट"],
    "RF_STROKE_SIGNS": ["face deviated", "mouth tilted", "muh tedha", "munh tedha", "face droop", "slurred", "paralysis",
                        "cannot lift arm", "not working since", "bolne mein dikkat", "talk properly", "lakwa", "haath mein jaan nahi",
                        "मुँह टेढ़ा", "लकवा", "हाथ में जान नहीं"],
    "RF_RESP_DISTRESS": ["cannot breathe", "can't breathe", "gasping", "struggling to breathe", "saans nahi", "saans nahin",
                         "saans ukhad", "pasli", "paskiyan", "chest going in", "atak gay", "choking", "bol nahi pa",
                         "neeli", "blue lips", "shash nile", "shws gheta", "saans le pa", "साँस नहीं", "चोक"],
    "RF_ALTERED_SENSORIUM": ["unconscious", "not responding", "behosh", "hosh nahi", "hosh mein nahi", "confused",
                             "pehchaan nahi", "ajeeb baatein", "talking irrelevant", "not recognising", "kuch yaad nahi",
                             "jawab nahi", "aankh nahi khol", "bahki", "gurthu pattatledu", "बेहोश", "होश नहीं", "बहकी"],
    "RF_SEIZURE": ["fits", "fiits", "jhatke", "convuls", "seizure", "mirgi", "daura", "jerking", "valippu", "khichuni",
                   "झटके", "दौरा"],
    "RF_SEVERE_BLEEDING": ["vomiting blood", "blood in vomit", "khoon ki ulti", "black stool", "kaali tatti", "latrine kaali",
                           "nalla motion", "khoon band nahi", "khoon ruk", "bleeding a lot", "khoon beh", "irumalla nraya ratham",
                           "coughing blood", "खून की उल्टी"],
    "RF_PREGNANCY_BLEEDING": ["bleeding in pregnancy", "spotting", "pet se hoon, khoon", "khoon aa raha", "after delivery",
                              "prasavam", "delivery ke baad", "neeche se khoon"],
    "RF_ECLAMPSIA_SIGNS": ["blurring of vision", "dhundhla", "swelling of face", "munh aur pair pe sujan", "flashes of light",
                           "mukh haat phule", "pet ke upar dard", "upper stomach"],
    "RF_REDUCED_FETAL_MOVEMENT": ["baby not moving", "bachcha hil", "hilna kam", "asaiyala", "baal halat nahi"],
    "RF_POISONING": ["poison", "pesticide", "insecticide", "zeher", "zehar", "keede maarne", "keetnashak", "kerosene",
                     "mitti ka tel", "chuha maar", "rat killer", "phosphate wali", "dawai chhid", "spraying", "chhidakte",
                     "overdose", "goliyan kha", "jhaag", "ज़हर", "कीटनाशक", "दवा छिड़क"],
    "RF_SNAKEBITE": ["snake", "saanp", "saap", "sap chav", "paamu", "paambu", "shaap", "साँप", "सांप"],
    "RF_SCORPION_STING": ["scorpion", "bichhu", "bichhoo", "bichhhoo", "vinchu", "बिच्छू"],
    "RF_SEVERE_DEHYDRATION": ["aankhen andar", "aankhen dhans", "sunken eyes", "peshab bahut kam", "peshab nahi",
                              "very little urine", "sust padi", "paani bhi nahi pee", "10-12 baar dast", "das baarah",
                              "chakkar khake gir", "आँखें धँस"],
    "RF_HIGH_FEVER_INFANT": [],
    "RF_CHILD_DANGER_SIGNS": ["doodh nahi pee", "dudh khachhe na", "breastfeed", "kuch bhi nahi pee", "kuch nahi pee",
                              "vomiting everything", "jo bhi khaye ulti", "sust padi", "lethargic", "दूध नहीं पी"],
    "RF_SEPSIS_SIGNS": ["chemo", "cancer", "hands and feet cold", "haath pair thande", "badan thanda", "cold clammy",
                        "peshab bahut kam", "very little urine"],
    "RF_MENINGITIS_SIGNS": ["neck stiff", "gardan akad", "cannot bend neck", "neck rigid", "गर्दन अकड़"],
    "RF_DENGUE_WARNING": ["gums bleeding", "masoodon se khoon", "chigulla nunchi raktam", "mukku nunchi raktam",
                          "naak se khoon", "baar baar ulti", "vomiting everything", "jo bhi khaye ulti", "pet byatha",
                          "latrine kaali", "kaali tatti"],
    "RF_SUICIDAL": ["suicide", "end life", "ending life", "marne ka", "marne ke", "jeena nahi", "jeene ki ichha",
                    "does not want to live", "kalai kaat", "cut own wrist", "self harm", "मरने"],
    "RF_ACUTE_PSYCHOSIS_AGITATION": ["awaazein", "hearing voices", "aggressive", "maarne daud", "tod-phod", "tod phod",
                                     "breaking things", "violent", "threatening"],
    "RF_TRAUMA_MAJOR": ["accident", "hit by truck", "takkar", "chhat se gir", "ped se gir", "fell from roof",
                        "fell from tree", "from height", "uchhal ke gir", "bike se gir", "motorcycle se gir", "sar pe ghaav",
                        "cut on head", "thalaiyila adi"],
    "RF_ANAPHYLAXIS": ["lips and face swollen", "hont aur muh sooj", "jeebh aur hont", "throat closing", "pitti",
                       "gala band", "पित्ती"],
    "RF_DKA_SIGNS": ["sugar 500", "sugar bhot badhi", "sugar bahut badh", "tez saans", "sugar wale"],
    "RF_HYPOGLYCAEMIA": ["sugar kam", "sugar low", "sugar seems low", "after insulin", "sugar ki goli", "sugar tablet",
                         "kaanp"],
    "RF_HEAT_STROKE": ["dhoop mein", "hot field", "working in sun", "lu lag", "heat stroke"],
    "RF_ACUTE_ABDOMEN": ["pet patthar", "hernia andar nahi", "gaanth andar", "ek taraf bahut tez dard", "severe pain one side",
                         "cannot even move", "kallu maadhiri", "pet phool", "distended", "no stool"],
    "RF_THUNDERCLAP_HEADACHE": ["sar phat", "worst headache", "worst of life", "sudden severe headache",
                                "achanak sar mein bahut tez", "hothat matha"],
    "RF_TESTICULAR_TORSION": ["andkosh", "testicle", "testis", "scrotum"],
    "RF_EYE_EMERGENCY": ["chuna", "chun porechhe", "chemical in eye", "acid in eye", "tezaab", "dikhna band", "roshni achanak",
                         "रोशनी अचानक"],
    "RF_BURNS_MAJOR": ["burnt", "burns", "jal gay", "pure gech", "jhulas"],
}

# Context lexicons (features only)
CONTEXT_LEXICON = {
    "ctx_fever": ["fever", "bukhar", "bukhaar", "temperature", "taap", "jor", "jwaram", "jvaram", "badan garam", "body hot",
                  "feverish", "बुखार", "tqap", "taap yet"],
    "ctx_diabetes": ["sugar", "diabet", "dm", "insulin", "metformin", "glimepiride", "madhumeh"],
    "ctx_heart": ["heart", "cardiac", "angina", "mi ", "aspirin", "atorva", "clopidogrel"],
    "ctx_pregnant": ["pregnan", "pet se", "garbh", "mahine ka pet", "karpam", "garbhar", "month pregnancy"],
    "ctx_chronic": ["weeks", "hafte", "months", "mahine se", "saal se", "years", "purana"],
    "ctx_refill": ["refill", "dawai khatam", "dawai lene", "medicine finish", "certificate", "report dikhan", "checkup",
                   "check up", "routine"],
    "ctx_minimiser": ["thoda sa", "thoda", "halka", "koi badi baat nahi", "can manage", "have to go to work",
                      "kaam pe jaana", "peddaga emi ledu", "tamon kichhu na", "little bit", "mild"],
    "ctx_exaggerate": ["emergency", "jaldi", "bahut tez", "very very severe", "cannot tolerate", "jaan nikal",
                       "bahut buri halat", "serious"],
    "ctx_child_voice": ["mere bete", "meri beti", "bachch", "baby", "my son", "my daughter", "my girl", "my boy", "child",
                        "isko", "pillavaadiki", "meyer", "cheleke"],
    "ctx_injury": ["injury", "chot", "gir gay", "fell", "fall", "kat gaya", "cut", "sprain", "moch", "fracture"],
}

UNINFORMATIVE = {"", "-", "--", "---", ".", "..", "...", "....", "?", "??", "???", "na", "n/a", "nan", "nil", "opd",
                 "opd ticket", "same", "check", "checkup?", "xx", "xxx", "asdf", "dikhana hai", "doctor se milna hai",
                 "dr ko dikhana hai", "doctor ko dikhana hai", "pt lang not understood", "patient not able to explain",
                 "language not understood", "test", "ok"}

# Extra phrases (Devanagari / Bengali / Tamil / Telugu / Marathi) seen in missed emergencies during development.
_EXTRA = {
    "RF_CHEST_PAIN_CARDIAC": ["buk bhaari", "byatha bam haate", "gunde noppi", "chematalu", "neerasam", "nenju vali",
                              "छाती में दर्द", "सीने में दर्द", "घबराहट", "chhatit"],
    "RF_RESP_DISTRESS": ["shash nite khub koshto", "shash koshto", "nenju ulla pogudhu", "moochu vidumbodhu",
                         "saans lene mein taklif", "shortness of breath", "ayasam", "साँस लेने में"],
    "RF_PREGNANCY_BLEEDING": ["प्रसव के बाद", "prasav ke baad", "गर्भ है", "नीचे से खून", "delivery ke baad khoon"],
    "RF_SEVERE_BLEEDING": ["rokto bomi", "खाँसी के साथ बहुत खून", "khansi mein bahut khoon", "blood coming with cough",
                           "khoon ki uti", "kaali latrine", "katori bhar", "खून की उल्टी"],
    "RF_SUICIDAL": ["कलाई काट", "wants to die", "want to die", "jeena nahi chahta", "jeena nahi chahti"],
    "RF_HYPOGLYCAEMIA": ["thanda psn", "shaking and sweating"],
    "RF_ANAPHYLAXIS": ["jeebh aur hont sooj", "hont sooj", "lips swollen", "tongue swollen"],
    "RF_CHILD_DANGER_SIGNS": ["paal kudikkala", "thanni kudikkala", "not taking feeds", "kuch bhi nahi pee"],
    "RF_SEVERE_DEHYDRATION": ["eyes sunken", "vry little urine", "very little urine", "no urine"],
    "RF_SEPSIS_SIGNS": ["no urine since", "peshab bhot kam", "peshab nahi"],
    "RF_TRAUMA_MAJOR": ["टक्कर", "कई जगह चोट", "accident"],
    "RF_BURNS_MAJOR": ["pure gecheh", "pure gech", "जल गय"],
    "RF_ALTERED_SENSORIUM": ["drowsy", "neend mein hai", "bulane par halka"],
    "RF_DENGUE_WARNING": ["बार-बार उल्टी", "sab ulti", "vomiting again and again", "nose bleeding", "gums bled"],
}
for _k, _v in _EXTRA.items():
    RF_LEXICON[_k] = list(dict.fromkeys(RF_LEXICON[_k] + _v))

_FEVER = ["fever", "bukhar", "bukhaar", "temperature", "taap", "jor ", "jwaram", "jvaram", "kaaichal", "badan garam",
          "body hot", "बुखार", "ज्वर"]
_BLEED = ["gums blee", "gums bled", "gum bleed", "masood", "chigulla nunchi raktam", "mukku nunchi raktam", "nose blee",
          "naak se khoon", "kaali tatti", "latrine kaali", "kaali latrine", "black stool", "nalla motion",
          "मसूड़ों से खून", "नाक से खून"]

# High-precision TEXT escalation rules (minimum Level 2), each with its own short phrase list, shown in the demo.
# train.py measures P(true emergency | rule fires) on the training data and switches a rule ON only when it is
# high enough that escalating is cheaper than the risk of missing (see reports/metrics.json -> hard_text_rules).
HARD_TEXT_RULES = [
    ("T2_SNAKEBITE", "RF_SNAKEBITE", "Any snakebite (snake / saanp / saap / paambu / sap chavla / साँप)",
     ["snake", "saanp", "saap ne", "sap chav", "paamu", "paambu", "shaap", "साँप", "सांप"]),
    ("T2_POISON", "RF_POISONING", "Pesticide / rat poison / kerosene / tablet overdose",
     ["pesticide", "insecticide", "zeher", "zehar", "keede maarne", "keetnashak", "kerosene", "mitti ka tel", "chuha maar",
      "rat killer", "phosphate wali", "overdose", "ज़हर", "जहर", "कीटनाशक"]),
    ("T2_SEIZURE", "RF_SEIZURE", "Fits / convulsions now or in the last hours (jhatke, daura, valippu)",
     ["fits", "fiits", "jhatke", "convuls", "seizure", "daura pada", "jerking", "valippu", "khichuni", "झटके"]),
    ("T2_STROKE", "RF_STROKE_SIGNS", "Face droop, one-sided weakness, slurred speech",
     ["face deviated", "mouth tilted", "muh tedha", "munh tedha", "face droop", "slurred", "paralysis", "lakwa",
      "मुँह टेढ़ा", "लकवा"]),
    ("T2_SUICIDAL", "RF_SUICIDAL", "Self-harm or suicidal intent",
     ["suicide", "jeene ki ichha", "marne ke khayal", "kalai kaat", "cut own wrist", "wants to die", "want to die",
      "does not want to live", "कलाई काट", "मरने"]),
    ("T2_SCORPION", "RF_SCORPION_STING", "Scorpion sting (bichhu / vinchu)",
     ["scorpion", "bichhu", "bichhoo", "vinchu", "बिच्छू"]),
    ("T2_FETAL", "RF_REDUCED_FETAL_MOVEMENT", "Baby not moving in late pregnancy",
     ["baby not moving", "bachcha hil", "hilna kam", "asaiyala", "baal halat nahi"]),
    ("T2_PPH", "RF_PREGNANCY_BLEEDING", "Heavy bleeding after delivery / bleeding in pregnancy",
     ["prasav ke baad", "प्रसव के बाद", "after delivery", "prasavam", "bleeding in pregnancy", "spotting and bleeding"]),
    ("T2_GI_BLEED", "RF_SEVERE_BLEEDING", "Vomiting blood, black stools, coughing a lot of blood",
     ["khoon ki ulti", "khoon ki uti", "vomiting blood", "rokto bomi", "kaali tatti", "black stool", "katori bhar",
      "खून की उल्टी"]),
    ("T2_ANAPHYLAXIS", "RF_ANAPHYLAXIS", "Lip / tongue / face swelling or throat closing",
     ["hont sooj", "hont aur muh sooj", "lips and face swollen", "throat closing", "jeebh aur hont"]),
    ("T2_HYPO", "RF_HYPOGLYCAEMIA", "Diabetic with low-sugar symptoms (sugar kam / after insulin)",
     ["sugar kam ho", "sugar low", "sugar seems low", "after insulin", "sugar ki goli li"]),
    ("T2_THUNDERCLAP", "RF_THUNDERCLAP_HEADACHE", "Sudden worst-ever headache (sar phat raha)",
     ["sar phat", "worst headache", "worst of life", "sudden severe headache", "hothat matha"]),
    ("T2_TORSION", "RF_TESTICULAR_TORSION", "Sudden severe testicular pain", ["andkosh", "testicle", "testicular"]),
    ("T2_EYE", "RF_EYE_EMERGENCY", "Lime/chemical in eye or sudden loss of vision",
     ["chuna", "chun porechhe", "dikhna band", "roshni achanak", "रोशनी अचानक"]),
    ("T2_DENGUE_BLEED", "RF_DENGUE_WARNING", "Fever WITH bleeding gums / nose bleed / black stools (dengue warning)",
     [(_FEVER, _BLEED)]),
]

_rep = re.compile(r"(.)\1{2,}")


def normalise(text) -> str:
    if text is None:
        return ""
    s = str(text)
    if s.lower() == "nan":
        return ""
    s = unicodedata.normalize("NFC", s).lower()
    s = _rep.sub(r"\1\1", s)              # "aaaaa" -> "aa", "!!!!" -> "!!"
    return re.sub(r"\s+", " ", s).strip()


def is_uninformative(norm: str) -> bool:
    t = norm.strip(" .!?-")
    return norm in UNINFORMATIVE or t in UNINFORMATIVE or len(re.sub(r"[^a-zऀ-෿]", "", norm)) < 3


def lexicon_hits(norm: str) -> dict:
    """{code: [matched phrases]} for every red flag / context group with at least one hit."""
    out = {}
    for code, kws in list(RF_LEXICON.items()) + list(CONTEXT_LEXICON.items()):
        hit = [k for k in kws if k in norm]
        if hit:
            out[code] = hit
    return out
