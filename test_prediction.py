"""
HealthAI - Automated Prediction Pipeline Tests
==============================================
Validates symptom intelligence, synonym mapping, uncertainty detection,
and clinical compatibility rules.
"""

import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ml.predictor import predict_disease, normalize_symptom


class TestPredictionPipeline(unittest.TestCase):

    def test_mandatory_high_fever_not_aids(self):
        """
        CRITICAL TEST: Single non-specific symptom ('high fever') must NOT
        blindly predict an unrelated condition such as AIDS.
        Must return an uncertainty-aware response and request additional symptoms.
        """
        result = predict_disease(["high fever"])

        self.assertTrue(result["success"])
        self.assertNotEqual(result["predicted_disease"], "AIDS",
                            "High fever alone must NOT return AIDS!")
        self.assertTrue(result["is_uncertain"],
                        "High fever alone must be flagged as uncertain!")
        self.assertEqual(result["confidence_level"], "Low (Uncertain)")
        self.assertIn("Inconclusive", result["predicted_disease"])
        self.assertIn("high fever", result["message"].lower())
        self.assertGreater(len(result["top_predictions"]), 0)

    def test_multi_symptom_fungal_infection(self):
        """Multi-symptom presentation should predict Fungal infection confidently."""
        symptoms = ["itching", "skin rash", "nodal skin eruptions"]
        result = predict_disease(symptoms)

        self.assertTrue(result["success"])
        self.assertEqual(result["predicted_disease"], "Fungal infection")
        self.assertFalse(result["is_uncertain"])
        self.assertIn("itching", result["supporting_symptoms"])
        self.assertIn("nodal_skin_eruptions", result["supporting_symptoms"])
        self.assertIn("skin_rash", result["supporting_symptoms"])

    def test_synonym_normalization(self):
        """Medical synonyms must map correctly to canonical symptom features."""
        # 'stomach ache' -> 'stomach_pain'
        canonical, method = normalize_symptom("stomach ache")
        self.assertEqual(canonical, "stomach_pain")

        # 'loose motions' -> 'diarrhoea'
        canonical2, method2 = normalize_symptom("loose motions")
        self.assertEqual(canonical2, "diarrhoea")

        # 'throwing up' -> 'vomiting'
        canonical3, method3 = normalize_symptom("throwing up")
        self.assertEqual(canonical3, "vomiting")

    def test_unknown_symptom(self):
        """Unsupported symptoms must be reported rather than silently converted."""
        result = predict_disease(["xyznonexistentsymptom123"])

        self.assertFalse(result["success"])
        self.assertIn("xyznonexistentsymptom123", result["unknown_symptoms"])

    def test_empty_symptoms_list(self):
        """Empty symptoms list should fail gracefully with 400 validation."""
        result = predict_disease([])

        self.assertFalse(result["success"])
        self.assertIn("at least one symptom", result["message"].lower())

    def test_invalid_input_type(self):
        """Non-list input must be rejected."""
        result = predict_disease("high fever")

        self.assertFalse(result["success"])
        self.assertIn("must be provided as a list", result["message"].lower())

    def test_dengue_presentation(self):
        """Classic Dengue symptom cluster should resolve correctly."""
        symptoms = ["high fever", "joint pain", "headache", "pain behind the eyes"]
        result = predict_disease(symptoms)

        self.assertTrue(result["success"])
        # Should identify Dengue as the leading candidate or top candidate
        top_disease = result["predicted_disease"]
        top_candidates = [p["disease"] for p in result["top_predictions"]]
        self.assertTrue(
            top_disease == "Dengue" or "Dengue" in top_candidates,
            f"Expected Dengue in predictions, got: {top_disease}, {top_candidates}"
        )


if __name__ == "__main__":
    unittest.main()
