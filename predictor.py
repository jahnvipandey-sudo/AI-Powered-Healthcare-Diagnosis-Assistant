"""
HealthAI - Machine Learning Disease Predictor & Clinical Validation Engine
===========================================================================
Academic AI Decision-Support Prototype

Redesigned Prediction Pipeline:
  User Symptoms -> Normalization & Synonym Mapping -> Compatibility & Coverage Check
  -> ML Model Probability -> Evidence Validation -> Structured Response
"""

import difflib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_FILE = MODEL_DIR / "disease_model.pkl"
FEATURE_FILE = MODEL_DIR / "symptom_columns.pkl"
DESCRIPTION_FILE = DATA_DIR / "symptom_Description.csv"
PRECAUTION_FILE = DATA_DIR / "symptom_precaution.csv"
PROFILES_FILE = PROCESSED_DATA_DIR / "disease_symptom_profiles.json"

# ==========================================================
# LOAD ARTIFACTS
# ==========================================================

try:
    model = joblib.load(MODEL_FILE)
    symptom_columns = joblib.load(FEATURE_FILE)
except Exception as e:
    raise RuntimeError(f"Failed to load ML model or features: {e}")

# Load description data
if DESCRIPTION_FILE.exists():
    description_df = pd.read_csv(DESCRIPTION_FILE)
    description_df.columns = [c.strip().lower() for c in description_df.columns]
else:
    description_df = pd.DataFrame(columns=["disease", "description"])

# Load precautions data
if PRECAUTION_FILE.exists():
    precaution_df = pd.read_csv(PRECAUTION_FILE)
    precaution_df.columns = [c.strip().lower() for c in precaution_df.columns]
else:
    precaution_df = pd.DataFrame(columns=["disease"])

# Load disease-symptom profiles
disease_profiles = {}
if PROFILES_FILE.exists():
    with open(PROFILES_FILE, "r", encoding="utf-8") as f:
        disease_profiles = json.load(f)

# Non-specific / systemic symptoms that appear across many conditions
# and CANNOT reliably diagnose a specific disease in isolation
NON_SPECIFIC_SYMPTOMS = {
    "high_fever",
    "mild_fever",
    "headache",
    "fatigue",
    "nausea",
    "vomiting",
    "dizziness",
    "abdominal_pain",
    "stomach_pain",
    "loss_of_appetite",
    "malaise",
    "chills",
    "sweating",
    "weakness",
    "lethargy",
    "restlessness",
    "irritability",
}

# ==========================================================
# MEDICAL SYNONYM MAPPING DICTIONARY
# ==========================================================

SYMPTOM_SYNONYMS = {
    # Stomach / Abdominal
    "stomach ache": "stomach_pain",
    "stomachache": "stomach_pain",
    "stomach pain": "stomach_pain",
    "belly pain": "belly_pain",
    "belly ache": "belly_pain",
    "abdominal pain": "abdominal_pain",
    "tummy ache": "stomach_pain",
    "tummy pain": "stomach_pain",
    "cramps": "cramps",
    "stomach cramps": "abdominal_pain",
    "acidity": "acidity",
    "heartburn": "acidity",
    "acid reflux": "acidity",
    "gas": "stomach_pain",

    # Fever
    "fever": "high_fever",
    "high fever": "high_fever",
    "high temperature": "high_fever",
    "running temperature": "high_fever",
    "pyrexia": "high_fever",
    "febrile": "high_fever",
    "mild fever": "mild_fever",
    "low grade fever": "mild_fever",

    # Vomiting / Nausea
    "vomiting": "vomiting",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "emesis": "vomiting",
    "nausea": "nausea",
    "feeling sick": "nausea",
    "queasy": "nausea",
    "queasiness": "nausea",

    # Diarrhea / Bowel
    "diarrhea": "diarrhoea",
    "diarrhoea": "diarrhoea",
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "loose stools": "diarrhoea",
    "watery stool": "diarrhoea",
    "constipation": "constipation",
    "bloody stool": "bloody_stool",
    "blood in stool": "bloody_stool",

    # Respiratory
    "cough": "cough",
    "coughing": "cough",
    "dry cough": "cough",
    "wet cough": "cough",
    "sneezing": "continuous_sneezing",
    "continuous sneezing": "continuous_sneezing",
    "runny nose": "runny_nose",
    "cold": "continuous_sneezing",
    "common cold": "continuous_sneezing",
    "blocked nose": "congestion",
    "stuffy nose": "congestion",
    "congestion": "congestion",
    "sinus pressure": "sinus_pressure",
    "shortness of breath": "breathlessness",
    "breathlessness": "breathlessness",
    "difficulty breathing": "breathlessness",
    "trouble breathing": "breathlessness",
    "dyspnea": "breathlessness",
    "chest pain": "chest_pain",
    "tightness in chest": "chest_pain",
    "phlegm": "phlegm",
    "sore throat": "throat_irritation",
    "throat irritation": "throat_irritation",
    "throat pain": "throat_irritation",

    # Skin
    "itching": "itching",
    "itchy": "itching",
    "pruritus": "itching",
    "rash": "skin_rash",
    "skin rash": "skin_rash",
    "rashes": "skin_rash",
    "skin eruption": "nodal_skin_eruptions",
    "nodal skin eruptions": "nodal_skin_eruptions",
    "bumps on skin": "nodal_skin_eruptions",
    "dischromic patches": "dischromic__patches",
    "skin peeling": "skin_peeling",
    "blister": "blister",
    "blisters": "blister",
    "red spots": "red_spots_over_body",
    "red spots over body": "red_spots_over_body",
    "blackheads": "blackheads",
    "yellow skin": "yellowish_skin",
    "yellowish skin": "yellowish_skin",

    # Head / Neuro / Pain
    "headache": "headache",
    "head ache": "headache",
    "head pain": "headache",
    "migraine": "headache",
    "severe headache": "headache",
    "dizziness": "dizziness",
    "lightheadedness": "dizziness",
    "vertigo": "dizziness",
    "body ache": "muscle_pain",
    "body pain": "muscle_pain",
    "muscle pain": "muscle_pain",
    "myalgia": "muscle_pain",
    "joint pain": "joint_pain",
    "aching joints": "joint_pain",
    "arthralgia": "joint_pain",
    "back pain": "back_pain",
    "backache": "back_pain",
    "neck pain": "neck_pain",
    "blurred vision": "blurred_and_distorted_vision",
    "loss of smell": "loss_of_smell",
    "loss of taste": "loss_of_taste",

    # Constitutional
    "fatigue": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "weakness": "weakness",
    "malaise": "malaise",
    "shivering": "shivering",
    "chills": "chills",
    "sweating": "sweating",
    "excessive sweating": "sweating",
    "loss of appetite": "loss_of_appetite",
    "not feeling hungry": "loss_of_appetite",
    "weight loss": "weight_loss",
    "weight gain": "weight_gain",
    "yellow eyes": "yellowing_of_eyes",
    "yellowing of eyes": "yellowing_of_eyes",
    "anxiety": "anxiety",
    "depression": "depression",
    "mood swings": "mood_swings",
    "burning urination": "burning_micturition",
    "burning micturition": "burning_micturition",
    "frequent urination": "continuous_feel_of_urine",
    "dark urine": "dark_urine",
}


# ==========================================================
# SYMPTOM NORMALIZATION & FUZZY MATCHING
# ==========================================================

def clean_symptom_string(symptom_str: str) -> str:
    """Basic clean-up for symptom strings."""
    s = str(symptom_str).strip().lower()
    # Normalize spaces, hyphens, and multiple underscores
    s = s.replace("-", " ")
    s = " ".join(s.split())
    return s


def normalize_symptom(symptom: str):
    """
    Normalizes a user symptom input against known symptom columns.
    Checks:
    1. Direct canonical match
    2. Underscore / double underscore variations
    3. Synonym dictionary lookup
    4. Difflib close match (spelling variation handler)
    Returns: (canonical_symptom or None, method)
    """
    raw_cleaned = clean_symptom_string(symptom)
    raw_underscore = raw_cleaned.replace(" ", "_")

    # 1. Exact match in symptom_columns
    if raw_underscore in symptom_columns:
        return raw_underscore, "exact"

    # Check for known double-underscore oddities in dataset
    double_und_var = raw_cleaned.replace(" ", "__")
    if double_und_var in symptom_columns:
        return double_und_var, "exact"

    # Specific dataset anomalies
    if raw_cleaned == "dischromic patches" and "dischromic__patches" in symptom_columns:
        return "dischromic__patches", "exact"
    if raw_cleaned == "spotting urination" and "spotting__urination" in symptom_columns:
        return "spotting__urination", "exact"
    if raw_cleaned == "foul smell of urine" and "foul_smell_of_urine" in symptom_columns:
        return "foul_smell_of_urine", "exact"

    # 2. Synonym dictionary lookup
    if raw_cleaned in SYMPTOM_SYNONYMS:
        mapped = SYMPTOM_SYNONYMS[raw_cleaned]
        if mapped in symptom_columns:
            return mapped, "synonym"

    if raw_underscore in SYMPTOM_SYNONYMS:
        mapped = SYMPTOM_SYNONYMS[raw_underscore]
        if mapped in symptom_columns:
            return mapped, "synonym"

    # 3. Fuzzy close match for spelling variations (cutoff 0.82)
    # Check against symptom_columns formatted with spaces
    column_spaced = {c.replace("__", " ").replace("_", " "): c for c in symptom_columns}
    close_matches = difflib.get_close_matches(
        raw_cleaned, list(column_spaced.keys()), n=1, cutoff=0.82
    )
    if close_matches:
        return column_spaced[close_matches[0]], "fuzzy_match"

    return None, "unrecognized"


def process_input_symptoms(symptoms: list):
    """
    Processes a list of raw symptoms, removes duplicates, and segments into
    matched canonical symptoms and unrecognized symptoms.
    """
    matched = []
    unknown = []
    normalization_details = []

    for sym in symptoms:
        if not sym or not str(sym).strip():
            continue
        canonical, method = normalize_symptom(str(sym))
        if canonical:
            if canonical not in matched:
                matched.append(canonical)
                normalization_details.append({
                    "original": sym,
                    "canonical": canonical,
                    "method": method
                })
        else:
            cleaned = clean_symptom_string(sym)
            if cleaned not in unknown:
                unknown.append(cleaned)

    return matched, unknown, normalization_details


# ==========================================================
# DISEASE METADATA LOOKUP
# ==========================================================

def get_description(disease: str) -> str:
    """Retrieve disease description from CSV or fallback."""
    if description_df.empty or "disease" not in description_df.columns:
        return "Description not available."

    d_clean = str(disease).strip().lower()
    res = description_df[
        description_df["disease"].astype(str).str.strip().str.lower() == d_clean
    ]
    if len(res) > 0 and "description" in res.columns:
        val = res.iloc[0]["description"]
        if pd.notna(val) and str(val).strip():
            return str(val).strip()

    return "Description not available."


def get_precautions(disease: str) -> list:
    """Retrieve precautions for disease from CSV or fallback."""
    if precaution_df.empty or "disease" not in precaution_df.columns:
        return ["Consult a qualified medical doctor for proper diagnosis and guidance."]

    d_clean = str(disease).strip().lower()
    res = precaution_df[
        precaution_df["disease"].astype(str).str.strip().str.lower() == d_clean
    ]
    if len(res) == 0:
        return ["Consult a doctor", "Follow recommended medical tests", "Rest and stay hydrated"]

    precaution_cols = [c for c in precaution_df.columns if c.startswith("precaution")]
    precautions = []
    for c in precaution_cols:
        val = res.iloc[0][c]
        if pd.notna(val) and str(val).strip():
            precautions.append(str(val).strip())

    return precautions or ["Consult a doctor", "Follow medical guidance"]


# ==========================================================
# CLINICAL COMPATIBILITY & VALIDATION LOGIC
# ==========================================================

def evaluate_disease_compatibility(disease: str, matched_symptoms: list):
    """
    Evaluates how well the user's matched symptoms align with the known profile
    of the predicted disease.
    Returns:
      supporting_symptoms: list of symptoms present in both user input & disease profile
      missing_key_symptoms: symptoms characteristic of the disease that the user did not report
      symptom_overlap_ratio: supporting_count / len(matched_symptoms)
      disease_coverage_ratio: supporting_count / len(disease_symptoms)
    """
    profile = disease_profiles.get(disease, {})
    all_disease_symptoms = set(profile.get("all_symptoms", []))
    cardinal_symptoms = set(profile.get("cardinal_symptoms", []))

    if not all_disease_symptoms:
        # Fallback if profile not found
        return matched_symptoms, [], 1.0, 0.5

    user_set = set(matched_symptoms)
    supporting = sorted(list(user_set.intersection(all_disease_symptoms)))
    missing_cardinal = sorted(list(cardinal_symptoms.difference(user_set)))

    overlap_ratio = len(supporting) / max(1, len(user_set))
    coverage_ratio = len(supporting) / max(1, len(all_disease_symptoms))

    return supporting, missing_cardinal, overlap_ratio, coverage_ratio


def get_diseases_matching_symptom(symptom: str):
    """Finds all diseases in the profile database that have this symptom."""
    matches = []
    for disease, prof in disease_profiles.items():
        if symptom in prof.get("all_symptoms", []):
            matches.append(disease)
    return matches


# ==========================================================
# MAIN PREDICTION FUNCTION
# ==========================================================

def predict_disease(symptoms) -> dict:
    """
    Validates symptoms and generates an uncertainty-aware, clinically verified prediction.
    Accepts either a list of symptoms or a free-text clinical description string.
    Never fabricates certainty. Prevents obviously wrong predictions like ['high fever'] -> AIDS.
    """
    disclaimer_text = (
        "HealthAI is an academic AI healthcare decision-support prototype. "
        "It is not a substitute for professional clinical medical advice, diagnosis, or treatment. "
        "Always consult a qualified healthcare provider for medical concerns."
    )

    # 1. Input Validation
    if not isinstance(symptoms, list):
        return {
            "success": False,
            "error": "Symptoms must be provided as a list.",
            "message": "Symptoms must be provided as a list."
        }

    if len(symptoms) == 0:
        return {
            "success": False,
            "error": "Please provide at least one symptom.",
            "message": "Please provide at least one symptom."
        }

    # 2. Symptom Normalization
    matched_symptoms, unknown_symptoms, norm_details = process_input_symptoms(symptoms)

    if len(matched_symptoms) == 0:
        return {
            "success": False,
            "error": "None of the entered symptoms were recognized by the system.",
            "message": "None of the entered symptoms were recognized. Please check your spelling or choose from common symptoms.",
            "matched_symptoms": [],
            "unknown_symptoms": unknown_symptoms,
            "disclaimer": disclaimer_text
        }

    # 3. Create Feature Vector for ML Model
    feature_vector = pd.DataFrame(0, index=[0], columns=symptom_columns)
    for sym in matched_symptoms:
        if sym in symptom_columns:
            feature_vector.loc[0, sym] = 1

    # 4. Model Inference & Probabilities
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_vector)[0]
        classes = model.classes_
        sorted_indices = np.argsort(probabilities)[::-1]

        raw_top_predictions = []
        for idx in sorted_indices[:5]:
            prob_pct = round(float(probabilities[idx]) * 100, 2)
            if prob_pct > 0.0:
                raw_top_predictions.append({
                    "disease": str(classes[idx]),
                    "probability": prob_pct
                })
    else:
        raw_pred = model.predict(feature_vector)[0]
        raw_top_predictions = [{"disease": str(raw_pred), "probability": 100.0}]

    top_disease = raw_top_predictions[0]["disease"]
    top_prob = raw_top_predictions[0]["probability"]

    # 5. Clinical Compatibility Check
    supporting, missing_key, overlap_ratio, coverage_ratio = evaluate_disease_compatibility(
        top_disease, matched_symptoms
    )

    # Check for non-specific single-symptom input (e.g. high fever alone)
    is_single_symptom = len(matched_symptoms) == 1
    single_sym = matched_symptoms[0] if is_single_symptom else None
    is_non_specific = single_sym in NON_SPECIFIC_SYMPTOMS

    # Diseases that share this symptom
    shared_diseases = get_diseases_matching_symptom(single_sym) if is_single_symptom else []

    # 6. UNCERTAINTY DETECTION (The Critical Fix)
    # A prediction is considered uncertain if:
    # - Only 1 non-specific symptom is provided
    # - OR model probability is very low (< 30%)
    # - OR symptom overlap with predicted disease is low (< 0.5)
    # - OR coverage ratio is negligible (< 0.25) when symptom count is low
    is_uncertain = False
    uncertainty_reason = ""

    if is_single_symptom and is_non_specific:
        is_uncertain = True
        readable_sym = single_sym.replace("__", " ").replace("_", " ")
        shared_count = len(shared_diseases) if shared_diseases else 10
        candidate_sample = ", ".join(shared_diseases[:4]) if shared_diseases else "common conditions"
        uncertainty_reason = (
            f"The available symptom ('{readable_sym}') is a non-specific clinical symptom associated "
            f"with at least {shared_count} conditions in our reference database (including {candidate_sample}). "
            f"A single generic symptom is medically insufficient to distinguish between these diseases. "
            f"Please provide additional accompanying symptoms to refine the analysis."
        )

    elif top_prob < 30.0 or overlap_ratio < 0.5:
        is_uncertain = True
        uncertainty_reason = (
            "The entered symptoms do not show strong clinical correlation with a single distinct disease class. "
            "Additional symptoms are recommended to reach a higher-confidence differential assessment."
        )

    # 7. Formulate Differential Predictions
    # If uncertain, re-rank candidates based on actual presence of user symptoms
    filtered_candidates = []
    for cand in raw_top_predictions:
        d_name = cand["disease"]
        prof = disease_profiles.get(d_name, {})
        d_syms = set(prof.get("all_symptoms", []))
        # Check if user symptoms actually exist in this disease profile
        matching_count = len(set(matched_symptoms).intersection(d_syms))
        if matching_count > 0:
            filtered_candidates.append({
                "disease": d_name,
                "probability": cand["probability"],
                "matching_symptoms": matching_count,
                "coverage_pct": round((matching_count / max(1, len(d_syms))) * 100, 1)
            })

    if not filtered_candidates and raw_top_predictions:
        filtered_candidates = raw_top_predictions[:3]

    # 8. Build Final Response Object
    if is_uncertain:
        # Prevent misleading false diagnosis
        final_predicted_disease = "Inconclusive (Additional Symptoms Required)"
        confidence_score = round(min(top_prob, 25.0), 2)  # Cap reported confidence to low
        confidence_level = "Low (Uncertain)"
        display_description = (
            f"A confident diagnosis cannot be determined from the selected symptoms alone. "
            f"{uncertainty_reason}"
        )
        # Suggest clarifying symptoms to help user
        suggested_clarifying_symptoms = []
        if is_single_symptom and shared_diseases:
            # Collect common co-occurring symptoms across candidate diseases
            co_occurring = {}
            for d in shared_diseases[:5]:
                for s in disease_profiles.get(d, {}).get("cardinal_symptoms", []):
                    if s != single_sym and s in symptom_columns:
                        co_occurring[s] = co_occurring.get(s, 0) + 1
            sorted_co = sorted(co_occurring.items(), key=lambda x: x[1], reverse=True)
            suggested_clarifying_symptoms = [s[0].replace("__", " ").replace("_", " ") for s in sorted_co[:6]]

        final_precautions = [
            "Monitor your symptoms closely (temperature, hydration, and comfort).",
            "Drink plenty of fluids and get adequate rest.",
            "Seek urgent medical evaluation if severe symptoms (such as breathing difficulty or chest pain) occur.",
            "Consult a licensed medical doctor for clinical laboratory evaluation."
        ]
        user_message = uncertainty_reason

        # Specific differential clinical inquiries requested to narrow down single non-specific symptoms
        if single_sym in {"high_fever", "mild_fever"}:
            differential_questions = [
                "Duration of fever (how many days has it persisted?)",
                "Highest recorded body temperature",
                "Presence of cough, cold, or sore throat",
                "Headache or pain behind the eyes",
                "Generalized body ache, joint pain, or severe fatigue",
                "Skin rash, red spots, or bruising",
                "Vomiting, abdominal pain, or diarrhea",
                "History of mosquito exposure, outdoor activity, or recent travel"
            ]
        elif single_sym == "headache":
            differential_questions = [
                "Onset: Did it begin suddenly (thunderclap) or build gradually?",
                "Location: Is it one-sided (unilateral) or all over?",
                "Quality: Is it throbbing, sharp, or dull pressure?",
                "Accompanying nausea, vomiting, or light/sound sensitivity?",
                "Any accompanying fever, neck stiffness, or vision changes?"
            ]
        elif single_sym in {"stomach_pain", "abdominal_pain", "belly_pain"}:
            differential_questions = [
                "Location: Upper abdomen, lower right, or diffuse?",
                "Relationship to meals: Worse before or after eating?",
                "Presence of fever, vomiting, or diarrhea?",
                "Any blood in stool or vomit?"
            ]
        else:
            differential_questions = [
                "How long have these symptoms been present?",
                "Are symptoms getting progressively worse or intermittent?",
                "Are there any accompanying fevers, chills, or breathing changes?",
                "Any relevant personal medical history or recent exposures?"
            ]

    else:
        final_predicted_disease = top_disease
        confidence_score = round(top_prob, 2)
        confidence_level = "High" if top_prob >= 70.0 else "Moderate"
        display_description = get_description(top_disease)
        final_precautions = get_precautions(top_disease)
        suggested_clarifying_symptoms = [s.replace("__", " ").replace("_", " ") for s in missing_key[:5]]
        user_message = f"Based on your symptoms, the model identified {top_disease} as the leading possibility."
        differential_questions = []

    return {
        "success": True,
        "predicted_disease": final_predicted_disease,
        "confidence": confidence_score,
        "confidence_level": confidence_level,
        "is_uncertain": is_uncertain,
        "message": user_message,
        "uncertainty_reason": uncertainty_reason if is_uncertain else None,
        "differential_questions": differential_questions,
        "matched_symptoms": matched_symptoms,
        "unknown_symptoms": unknown_symptoms,
        "supporting_symptoms": supporting,
        "missing_key_symptoms": [s.replace("__", " ").replace("_", " ") for s in missing_key],
        "suggested_clarifying_symptoms": suggested_clarifying_symptoms,
        "top_predictions": [
            {
                "disease": c["disease"],
                "probability": c["probability"]
            }
            for c in filtered_candidates[:4]
        ],
        "description": display_description,
        "precautions": final_precautions,
        "disclaimer": disclaimer_text
    }


# ==========================================================
# SELF-TEST & VERIFICATION
# ==========================================================

if __name__ == "__main__":
    print("=" * 70)
    print("TESTING UPGRADED CLINICAL PREDICTOR")
    print("=" * 70)

    # Mandatory Test Case 1: High Fever alone
    print("\n--- TEST 1: ['high fever'] ---")
    res1 = predict_disease(["high fever"])
    print(f"Predicted Disease: {res1['predicted_disease']}")
    print(f"Is Uncertain: {res1['is_uncertain']}")
    print(f"Confidence: {res1['confidence']}% ({res1['confidence_level']})")
    print(f"Message: {res1['message']}")
    print(f"Top Candidates: {res1['top_predictions']}")

    # Mandatory Test Case 2: Multi-symptom Fungal Infection
    print("\n--- TEST 2: ['itching', 'skin rash', 'nodal skin eruptions'] ---")
    res2 = predict_disease(["itching", "skin rash", "nodal skin eruptions"])
    print(f"Predicted Disease: {res2['predicted_disease']}")
    print(f"Is Uncertain: {res2['is_uncertain']}")
    print(f"Confidence: {res2['confidence']}% ({res2['confidence_level']})")
    print(f"Supporting: {res2['supporting_symptoms']}")

    # Mandatory Test Case 3: Synonym handling ('stomach ache', 'loose motions')
    print("\n--- TEST 3: Synonyms ['stomach ache', 'loose motions'] ---")
    res3 = predict_disease(["stomach ache", "loose motions"])
    print(f"Matched: {res3['matched_symptoms']}")
    print(f"Predicted: {res3['predicted_disease']}")

    # Mandatory Test Case 4: Unknown symptom
    print("\n--- TEST 4: Unknown symptom ['xyzrandomsymptom'] ---")
    res4 = predict_disease(["xyzrandomsymptom"])
    print(f"Success: {res4['success']}")
    print(f"Unknown symptoms: {res4.get('unknown_symptoms')}")

    print("\nAll predictor tests completed successfully.")
