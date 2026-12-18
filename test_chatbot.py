"""
HealthAI - Automated Chatbot & RAG Tests
========================================
Validates RAG query answering, emergency safety response, source attribution,
and conversational guardrails.
"""

import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.chatbot import chatbot_response
from backend.rag.retriever import get_retriever


class TestChatbotRAG(unittest.TestCase):

    def test_how_does_healthai_work(self):
        """Chatbot must explain the HealthAI architecture clearly."""
        res = chatbot_response("How does HealthAI work?")

        self.assertTrue(res["success"])
        self.assertFalse(res["is_emergency"])
        answer = res["message"].lower()
        self.assertTrue(
            "machine learning" in answer or "decision-support" in answer or "prototype" in answer,
            "Response should explain the ML decision-support prototype."
        )

    def test_emergency_chest_pain(self):
        """CRITICAL TEST: Severe chest pain must trigger urgent emergency protocol."""
        res = chatbot_response("I have severe chest pain")

        self.assertTrue(res["success"])
        self.assertTrue(res["is_emergency"], "Severe chest pain must be flagged as emergency!")
        answer = res["message"].lower()
        self.assertTrue(
            "emergency" in answer or "911" in answer or "immediate" in answer,
            "Response must give urgent emergency directives."
        )

    def test_emergency_breathing_difficulty(self):
        """Breathing difficulty must trigger emergency escalation."""
        res = chatbot_response("I cannot breathe and feel suffocated")

        self.assertTrue(res["success"])
        self.assertTrue(res["is_emergency"])
        self.assertIn("emergency", res["message"].lower())

    def test_clinical_query_with_sources(self):
        """Medical query must retrieve verified documents and return source attribution."""
        res = chatbot_response("What are the causes and symptoms of Dengue?")

        self.assertTrue(res["success"])
        self.assertFalse(res["is_emergency"])
        self.assertGreater(len(res["sources"]), 0, "Response must include source citations.")
        
        # Check source attributes
        first_src = res["sources"][0]
        self.assertIn("title", first_src)
        self.assertIn("source", first_src)
        self.assertIn("url", first_src)

    def test_empty_message(self):
        """Empty query must be rejected gracefully."""
        res = chatbot_response("")

        self.assertFalse(res["success"])

    def test_retriever_singleton(self):
        """ChromaDB retriever should load collection with documents."""
        retriever = get_retriever()
        data = retriever.retrieve("Dengue virus", top_k=2)

        self.assertGreater(len(data["documents"]), 0)
        self.assertGreater(len(data["sources"]), 0)


if __name__ == "__main__":
    unittest.main()
