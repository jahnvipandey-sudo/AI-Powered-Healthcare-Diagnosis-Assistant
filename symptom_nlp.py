"""
HealthAI - NLP Symptom Extraction & Normalization
=================================================
Parses free-text clinical queries, conversational inputs, and delimited symptom strings:
  - "I have fever, headache, body pain and cough"
  - "fever + headache"
  - "I have a very high temperature and severe stomach ache"
Extracts canonical symptoms, handles medical synonyms, and identifies unrecognized terms.
"""

import re
import difflib
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
FEATURE_FILE = MODEL_DIR / "symptom_columns.pkl"

try:
    symptom_columns = joblib.load(FEATURE_FILE)
except Exception:
    symptom_columns = []

# Comprehensive synonym and phrase mappings to canonical symptom features
EXPANDED_SYNONYMS = {
    # Temperature / Fever
    "very high temperature": "high_fever",
    "high temperature": "high_fever",
    "running temperature": "high_fever",
    "running a fever": "high_fever",
    "high fever": "high_fever",
    "feverish": "high_fever",
    "febrile": "high_fever",
    "pyrexia": "high_fever",
    "fever": "high_fever",
    "mild fever": "mild_fever",
    "low grade fever": "mild_fever",
    "slight fever": "mild_fever",

    # Gastrointestinal / Abdominal
    "stomach ache": "stomach_pain",
    "stomachache": "stomach_pain",
    "stomach pain": "stomach_pain",
    "belly pain": "belly_pain",
    "belly ache": "belly_pain",
    "abdominal pain": "abdominal_pain",
    "tummy ache": "stomach_pain",
    "tummy pain": "stomach_pain",
    "stomach cramps": "abdominal_pain",
    "abdominal cramps": "abdominal_pain",
    "acidity": "acidity",
    "acid reflux": "acidity",
    "heartburn": "acidity",
    "indigestion": "indigestion",
    "upset stomach": "indigestion",
    "vomiting": "vomiting",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "emesis": "vomiting",
    "nausea": "nausea",
    "nauseous": "nausea",
    "feeling sick": "nausea",
    "queasy": "nausea",
    "diarrhea": "diarrhoea",
    "diarrhoea": "diarrhoea",
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "loose stools": "diarrhoea",
    "watery stool": "diarrhoea",
    "constipation": "constipation",
    "bloody stool": "bloody_stool",
    "blood in stool": "bloody_stool",

    # Respiratory / ENT
    "cough": "cough",
    "coughing": "cough",
    "dry cough": "cough",
    "wet cough": "cough",
    "productive cough": "cough",
    "phlegm": "phlegm",
    "sputum": "phlegm",
    "coughing blood": "blood_in_sputum",
    "blood in sputum": "blood_in_sputum",
    "sneezing": "continuous_sneezing",
    "continuous sneezing": "continuous_sneezing",
    "sneezing constantly": "continuous_sneezing",
    "runny nose": "runny_nose",
    "cold": "continuous_sneezing",
    "common cold": "continuous_sneezing",
    "blocked nose": "congestion",
    "stuffy nose": "congestion",
    "congestion": "congestion",
    "sinus pressure": "sinus_pressure",
    "sinus headache": "sinus_pressure",
    "sore throat": "throat_irritation",
    "throat irritation": "throat_irritation",
    "throat pain": "throat_irritation",
    "scratchy throat": "throat_irritation",
    "shortness of breath": "breathlessness",
    "breathlessness": "breathlessness",
    "difficulty breathing": "breathlessness",
    "trouble breathing": "breathlessness",
    "dyspnea": "breathlessness",
    "hard to breathe": "breathlessness",
    "cannot breathe": "breathlessness",
    "chest pain": "chest_pain",
    "chest pressure": "chest_pain",
    "tightness in chest": "chest_pain",

    # Neurological / Pain / Constitutional
    "headache": "headache",
    "head ache": "headache",
    "head pain": "headache",
    "migraine": "headache",
    "throbbing head": "headache",
    "body pain": "muscle_pain",
    "body ache": "muscle_pain",
    "body aches": "muscle_pain",
    "muscle pain": "muscle_pain",
    "muscle ache": "muscle_pain",
    "muscle aches": "muscle_pain",
    "myalgia": "muscle_pain",
    "joint pain": "joint_pain",
    "joint ache": "joint_pain",
    "aching joints": "joint_pain",
    "arthralgia": "joint_pain",
    "back pain": "back_pain",
    "backache": "back_pain",
    "lower back pain": "back_pain",
    "neck pain": "neck_pain",
    "stiff neck": "stiff_neck",
    "fatigue": "fatigue",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "exhausted": "fatigue",
    "weakness": "weakness",
    "weak": "weakness",
    "lethargy": "lethargy",
    "lethargic": "lethargy",
    "malaise": "malaise",
    "chills": "chills",
    "shivering": "shivering",
    "shivers": "shivering",
    "sweating": "sweating",
    "excessive sweating": "sweating",
    "night sweats": "sweating",
    "dizziness": "dizziness",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "lightheadedness": "dizziness",
    "vertigo": "dizziness",
    "loss of balance": "loss_of_balance",
    "loss of appetite": "loss_of_appetite",
    "decreased appetite": "loss_of_appetite",
    "not feeling hungry": "loss_of_appetite",
    "weight loss": "weight_loss",
    "losing weight": "weight_loss",
    "weight gain": "weight_gain",

    # Skin / Dermatological
    "itching": "itching",
    "itchy": "itching",
    "pruritus": "itching",
    "skin rash": "skin_rash",
    "rash": "skin_rash",
    "rashes": "skin_rash",
    "skin eruption": "nodal_skin_eruptions",
    "nodal skin eruptions": "nodal_skin_eruptions",
    "skin peeling": "skin_peeling",
    "blister": "blister",
    "blisters": "blister",
    "red spots": "red_spots_over_body",
    "red spots over body": "red_spots_over_body",
    "yellowing of eyes": "yellowing_of_eyes",
    "yellow eyes": "yellowing_of_eyes",
    "yellow skin": "yellowish_skin",
    "yellowish skin": "yellowish_skin",
    "jaundice": "yellowing_of_eyes",
    "blackheads": "blackheads",
    "dischromic patches": "dischromic__patches",

    # Sensory / Other
    "loss of smell": "loss_of_smell",
    "cannot smell": "loss_of_smell",
    "loss of taste": "loss_of_taste",
    "cannot taste": "loss_of_taste",
    "blurred vision": "blurred_and_distorted_vision",
    "blurry vision": "blurred_and_distorted_vision",
    "burning urination": "burning_micturition",
    "burning micturition": "burning_micturition",
    "pain while urinating": "burning_micturition",
    "frequent urination": "continuous_feel_of_urine",
    "dark urine": "dark_urine",
    "anxiety": "anxiety",
    "anxious": "anxiety",
    "depression": "depression",
    "depressed": "depression",
    "mood swings": "mood_swings"
}

# Stop-words and conversational filler phrases to remove before token analysis
CONVERSATIONAL_FILLERS = [
    r"\bi have\b", r"\bi am having\b", r"\bi feel\b", r"\bi am feeling\b",
    r"\bi am suffering from\b", r"\bi got\b", r"\bpatient has\b",
    r"\bsymptoms are\b", r"\bsymptom is\b", r"\bsince yesterday\b",
    r"\bsince few days\b", r"\bfor the past\b", r"\bdays\b", r"\bsevere\b",
    r"\bextreme\b", r"\bmild\b", r"\balso\b", r"\band\b", r"\bwith\b"
]


def clean_text(raw_text: str) -> str:
    """Lowercases, removes punctuation noise, and normalizes spaces."""
    t = str(raw_text).lower()
    t = re.sub(r"[^\w\s\+\-\,\;]", " ", t)
    return " ".join(t.split())


def extract_symptoms_from_text(user_input: str) -> dict:
    """
    NLP extraction pipeline:
      1. Scans multi-word medical phrases from largest to smallest.
      2. Segment remaining text by delimiters (+, commas, 'and', semicolons).
      3. Normalizes terms against canonical features and medical synonyms.
      4. Detects unrecognized terms rather than silently discarding them.
    """
    raw_cleaned = clean_text(user_input)
    matched_symptoms = []
    matched_phrases = []
    text_remaining = f" {raw_cleaned} "

    # 1. Multi-word phrase matching (ordered by length descending)
    sorted_synonyms = sorted(EXPANDED_SYNONYMS.keys(), key=lambda x: len(x), reverse=True)

    for phrase in sorted_synonyms:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, text_remaining):
            canonical = EXPANDED_SYNONYMS[phrase]
            if canonical in symptom_columns and canonical not in matched_symptoms:
                matched_symptoms.append(canonical)
                matched_phrases.append(phrase)
            # Remove matched phrase from remaining text
            text_remaining = re.sub(pattern, " ", text_remaining)

    # 2. Check canonical symptom columns directly in remaining text
    for col in symptom_columns:
        clean_col = col.replace("__", " ").replace("_", " ")
        pattern = r"\b" + re.escape(clean_col) + r"\b"
        if re.search(pattern, text_remaining):
            if col not in matched_symptoms:
                matched_symptoms.append(col)
                matched_phrases.append(clean_col)
            text_remaining = re.sub(pattern, " ", text_remaining)

    # 3. Analyze leftover tokens for unrecognized / unknown symptoms
    # Remove conversational filler words
    residual = text_remaining
    for filler in CONVERSATIONAL_FILLERS:
        residual = re.sub(filler, " ", residual)
    residual_tokens = [t.strip() for t in re.split(r"[\,\+\;\s]+", residual) if len(t.strip()) > 3]

    unrecognized = []
    ignored_words = {
        "have", "from", "feel", "past", "days", "week", "weeks", "today",
        "since", "some", "like", "much", "very", "pain", "ache", "sore", "body", "high"
    }

    for tok in residual_tokens:
        if tok not in ignored_words and tok not in unrecognized:
            # Check if close fuzzy match to any canonical column
            close = difflib.get_close_matches(tok, [c.replace("_", "") for c in symptom_columns], n=1, cutoff=0.88)
            if not close:
                unrecognized.append(tok)

    # Human-readable labels for matched symptoms
    readable_matched = [
        s.replace("__", " ").replace("_", " ").title()
        for s in matched_symptoms
    ]

    return {
        "original_input": user_input,
        "matched_symptoms": matched_symptoms,
        "matched_readable": readable_matched,
        "matched_phrases": matched_phrases,
        "unrecognized_terms": unrecognized,
        "count": len(matched_symptoms)
    }


if __name__ == "__main__":
    print("Testing NLP Symptom Extractor...")
    test_cases = [
        "high fever",
        "fever + headache",
        "I have fever, headache, body pain and cough",
        "I have a very high temperature and severe stomach ache",
        "stomach ache and loose motions",
        "I feel dizzy and have joint pain with randomunknownword123"
    ]
    for tc in test_cases:
        res = extract_symptoms_from_text(tc)
        print(f"\nInput: '{tc}'")
        print(f"Matched: {res['matched_symptoms']} ({res['matched_readable']})")
        print(f"Unrecognized: {res['unrecognized_terms']}")
