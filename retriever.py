"""
HealthAI - RAG Medical Knowledge Retriever
==========================================
Retrieves contextually relevant clinical documents from ChromaDB.
Includes safety / emergency detection.
"""

from pathlib import Path
import chromadb
from chromadb.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_DIR = PROJECT_ROOT / "database" / "chroma_db"
COLLECTION_NAME = "healthai_knowledge"

# Emergency trigger keywords
EMERGENCY_KEYWORDS = [
    "severe chest pain",
    "crushing chest pain",
    "chest pain",
    "heart attack",
    "can't breathe",
    "cannot breathe",
    "difficulty breathing",
    "short of breath",
    "suffocating",
    "gasping for air",
    "stroke",
    "paralysis",
    "facial droop",
    "slurred speech",
    "unconscious",
    "loss of consciousness",
    "fainting",
    "severe bleeding",
    "coughing up blood",
    "suicide",
    "kill myself",
    "want to die",
    "end my life",
    "self harm",
    "anaphylaxis",
    "throat closing",
    "swollen tongue",
    "sepsis",
    "blood poisoning"
]


class MedicalKnowledgeRetriever:
    def __init__(self):
        self.db_dir = DB_DIR
        self.client = None
        self.collection = None
        self._initialize_collection()

    def _initialize_collection(self):
        try:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.db_dir))
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"Warning: Failed to initialize ChromaDB retriever: {e}")
            self.collection = None

    def detect_emergency(self, query: str) -> bool:
        """Checks if a user query contains emergency symptoms or crisis indicators."""
        q_lower = query.lower().strip()
        for kw in EMERGENCY_KEYWORDS:
            if kw in q_lower:
                return True
        return False

    def retrieve(self, query: str, top_k: int = 3) -> dict:
        """
        Retrieves relevant medical documents and source citations for a query.
        Returns:
          is_emergency: bool
          documents: list of text chunks
          sources: list of source citations (title, source, url)
          metadatas: list of metadata dicts
        """
        is_emergency = self.detect_emergency(query)

        if not self.collection:
            self._initialize_collection()

        if not self.collection:
            return {
                "is_emergency": is_emergency,
                "documents": [],
                "sources": [],
                "metadatas": []
            }

        try:
            # If emergency, also explicitly fetch emergency docs
            query_filter = None
            if is_emergency:
                query_filter = {"is_emergency": "True"}

            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where=query_filter
            )

            # If filtered emergency query returned empty, query without filter
            if not results["documents"] or not results["documents"][0]:
                results = self.collection.query(
                    query_texts=[query],
                    n_results=top_k
                )

            docs = results["documents"][0] if results["documents"] else []
            metas = results["metadatas"][0] if results["metadatas"] else []

            # Format source attributions
            sources = []
            seen_sources = set()
            for meta in metas:
                title = meta.get("title", "Medical Information")
                src = meta.get("source", "HealthAI Medical Reference")
                url = meta.get("url", "https://www.who.int")
                src_key = f"{title}-{src}"
                if src_key not in seen_sources:
                    seen_sources.add(src_key)
                    sources.append({
                        "title": title,
                        "source": src,
                        "url": url,
                        "category": meta.get("category", "general"),
                        "is_ml_supported": meta.get("is_ml_supported", "False") == "True"
                    })

            return {
                "is_emergency": is_emergency,
                "documents": docs,
                "sources": sources,
                "metadatas": metas
            }

        except Exception as e:
            print(f"Error during retrieval: {e}")
            return {
                "is_emergency": is_emergency,
                "documents": [],
                "sources": [],
                "metadatas": []
            }


# Singleton instance
retriever_instance = MedicalKnowledgeRetriever()


def get_retriever():
    return retriever_instance
