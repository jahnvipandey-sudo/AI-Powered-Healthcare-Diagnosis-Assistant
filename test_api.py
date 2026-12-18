"""
HealthAI - Automated REST API Integration Tests
===============================================
Comprehensive endpoint validation for Flask REST API.
"""

import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.app import app


class TestRestAPI(unittest.TestCase):

    def setUp(self):
        self.app = app
        self.client = self.app.test_client()

    def test_health_endpoint(self):
        """GET /api/health returns 200 and healthy status."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")

    def test_symptoms_directory_endpoint(self):
        """GET /api/symptoms returns canonical symptom list."""
        response = self.client.get("/api/symptoms")
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertGreater(data["count"], 100)
        self.assertIsInstance(data["symptoms"], list)

    def test_diseases_directory_endpoint(self):
        """GET /api/diseases returns categorized disease metadata."""
        response = self.client.get("/api/diseases")
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["data"]["ml_supported_count"], 41)

    def test_prediction_endpoint_valid_multi_symptom(self):
        """POST /api/predict with characteristic multi-symptoms."""
        payload = {
            "symptoms": ["itching", "skin rash", "nodal skin eruptions"]
        }
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["predicted_disease"], "Fungal infection")
        self.assertFalse(data["is_uncertain"])
        self.assertIn("itching", data["matched_symptoms"])

    def test_prediction_endpoint_mandatory_high_fever_not_aids(self):
        """
        CRITICAL TEST: POST /api/predict with ['high fever'] must NOT return AIDS.
        Must return 200 with is_uncertain=True and an uncertainty notice.
        """
        payload = {
            "symptoms": ["high fever"]
        }
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertNotEqual(data["predicted_disease"], "AIDS",
                            "POST /api/predict with 'high fever' must never return AIDS!")
        self.assertTrue(data["is_uncertain"])
        self.assertIn("Inconclusive", data["predicted_disease"])
        self.assertIn("high fever", data["message"].lower())

    def test_prediction_endpoint_empty_symptoms(self):
        """POST /api/predict with empty symptoms list returns 400."""
        payload = {"symptoms": []}
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 400)

        data = response.get_json()
        self.assertFalse(data["success"])

    def test_prediction_endpoint_missing_payload(self):
        """POST /api/predict without payload returns 400."""
        response = self.client.post("/api/predict", json={})
        self.assertEqual(response.status_code, 400)

    def test_prediction_endpoint_unknown_symptom(self):
        """POST /api/predict with unrecognized symptom returns 400."""
        payload = {"symptoms": ["totallyunknownsymptomabc"]}
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 400)

        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertIn("totallyunknownsymptomabc", data["unknown_symptoms"])

    def test_chat_endpoint_general_query(self):
        """POST /api/chat answers general questions."""
        payload = {"message": "How does HealthAI work?"}
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("machine learning", data["message"].lower())

    def test_chat_endpoint_emergency_triage(self):
        """POST /api/chat with severe chest pain flags emergency."""
        payload = {"message": "I have severe chest pain and cannot breathe"}
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertTrue(data["is_emergency"])
        self.assertIn("emergency", data["message"].lower())

    def test_chat_endpoint_empty_message(self):
        """POST /api/chat with empty message returns 400."""
        response = self.client.post("/api/chat", json={"message": ""})
        self.assertEqual(response.status_code, 400)

    def test_rag_query_endpoint(self):
        """POST /api/rag/query returns retrieved medical documents."""
        payload = {"query": "How is Dengue transmitted?"}
        response = self.client.post("/api/rag/query", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertGreater(len(data["sources"]), 0)

    def test_extract_symptoms_endpoint(self):
        """POST /api/extract-symptoms correctly extracts canonical symptoms from text."""
        payload = {"text": "I have high fever, bad headache and severe cough"}
        response = self.client.post("/api/extract-symptoms", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("high_fever", data["extracted_symptoms"])
        self.assertIn("headache", data["extracted_symptoms"])
        self.assertIn("cough", data["extracted_symptoms"])

    def test_extract_symptoms_empty_payload(self):
        """POST /api/extract-symptoms with empty text returns 400."""
        response = self.client.post("/api/extract-symptoms", json={"text": ""})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
