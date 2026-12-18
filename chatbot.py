"""
HealthAI - Medical Chatbot Assistant
====================================
Retrieval-Augmented Generation (RAG) Architecture:
  Query -> ChromaDB Retrieval -> LLM / Clinical Synthesis -> Medical Safety Check -> Response
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.rag.generator import answer_medical_query


def chatbot_response(message: str, history: list = None) -> dict:
    """
    Processes a chat message through the HealthAI RAG architecture.
    Returns a rich response dictionary containing:
      - message / answer
      - sources (attribution)
      - is_emergency flag
      - disclaimer
    """
    clean_msg = str(message).strip()
    if not clean_msg:
        return {
            "success": False,
            "message": "Please enter a question or health topic.",
            "sources": []
        }

    rag_result = answer_medical_query(clean_msg, conversation_history=history)

    return {
        "success": True,
        "message": rag_result["answer"],
        "answer": rag_result["answer"],
        "is_emergency": rag_result.get("is_emergency", False),
        "sources": rag_result.get("sources", []),
        "disclaimer": rag_result.get("disclaimer", "")
    }


if __name__ == "__main__":
    print("Testing upgraded RAG Chatbot...")
    test_queries = [
        "How does HealthAI work?",
        "What are the symptoms and causes of Dengue?",
        "I have severe chest pain and cannot breathe",
        "What does high fever mean?"
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        res = chatbot_response(q)
        print("Emergency:", res["is_emergency"])
        print("Sources:", len(res["sources"]))
        print("Answer Preview:\n", res["message"][:200] + "...")
