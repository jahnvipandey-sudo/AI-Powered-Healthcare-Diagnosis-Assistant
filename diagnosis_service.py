"""
HealthAI - Diagnosis Service
============================
Integrates the ML Symptom Predictor, Clinical Compatibility Validation,
and Medical Knowledge Layer.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ml.predictor import (
    predict_disease as ml_predict_disease,
    symptom_columns,
    disease_profiles,
    clean_symptom_string,
    process_input_symptoms
)


def get_all_supported_symptoms() -> list:
    """Returns the list of all canonical symptoms supported by the model."""
    readable = []
    for s in sorted(symptom_columns):
        clean = s.replace("__", " ").replace("_", " ").title()
        readable.append({
            "key": s,
            "name": clean
        })
    return readable


def get_all_diseases_metadata() -> dict:
    """
    Returns categorized information about supported diseases, distinguishing
    between ML-trained diseases and RAG knowledge-supported conditions.
    """
    ml_diseases = sorted(list(disease_profiles.keys()))
    return {
        "ml_supported_count": len(ml_diseases),
        "ml_supported_diseases": ml_diseases,
        "note": "HealthAI differentiates between ML classification classes and RAG verified medical knowledge."
    }


def analyze_symptoms_service(symptoms: list) -> dict:
    """
    Primary service method to validate and predict disease from symptom list.
    """
    result = ml_predict_disease(symptoms)
    return result
