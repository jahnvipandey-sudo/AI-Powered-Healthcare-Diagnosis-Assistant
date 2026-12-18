"""
HealthAI - ChromaDB Knowledge Base Ingestion
============================================
Indexes authoritative medical documents from knowledge_base/ into local ChromaDB.
"""

import json
from pathlib import Path
import chromadb
from chromadb.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"
DB_DIR = PROJECT_ROOT / "database" / "chroma_db"

COLLECTION_NAME = "healthai_knowledge"


def get_chroma_client():
    """Returns a persistent ChromaDB client."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DB_DIR))


def build_document_text(data: dict) -> str:
    """Builds a rich searchable text representation of a medical document."""
    parts = []

    title = data.get("title") or data.get("disease_name") or data.get("symptom_name") or "Medical Information"
    parts.append(f"Title: {title}")

    category = data.get("category", "general")
    parts.append(f"Category: {category}")

    if data.get("summary"):
        parts.append(f"Summary: {data['summary']}")

    if data.get("overview"):
        parts.append(f"Overview: {data['overview']}")

    if data.get("what_it_means"):
        parts.append(f"Clinical Meaning: {data['what_it_means']}")

    if data.get("causes"):
        parts.append(f"Causes: {data['causes']}")

    if data.get("symptoms"):
        syms = data["symptoms"]
        if isinstance(syms, list):
            parts.append(f"Symptoms: {', '.join(syms)}")

    if data.get("common_causes"):
        causes = data["common_causes"]
        if isinstance(causes, list):
            parts.append(f"Common Causes: {', '.join(causes)}")

    if data.get("prevention"):
        prev = data["prevention"]
        if isinstance(prev, list):
            parts.append(f"Prevention: {'; '.join(prev)}")

    if data.get("when_to_seek_care"):
        parts.append(f"When to seek care: {data['when_to_seek_care']}")

    if data.get("when_to_see_doctor"):
        care = data["when_to_see_doctor"]
        if isinstance(care, list):
            parts.append(f"When to see a doctor: {'; '.join(care)}")

    if data.get("emergency_actions"):
        act = data["emergency_actions"]
        if isinstance(act, list):
            parts.append(f"Emergency Actions: {'; '.join(act)}")

    if data.get("red_flags"):
        rf = data["red_flags"]
        if isinstance(rf, list):
            parts.append(f"Red Flags / Warning Signs: {'; '.join(rf)}")

    if data.get("content"):
        parts.append(f"Details: {data['content']}")

    return "\n".join(parts)


def ingest_knowledge_base(force_reindex: bool = False):
    """
    Scans the knowledge_base directory and indexes all documents into ChromaDB.
    """
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    current_count = collection.count()
    if current_count > 0 and not force_reindex:
        print(f"ChromaDB collection '{COLLECTION_NAME}' already contains {current_count} documents. Skipping reindex.")
        return collection

    print(f"Ingesting medical documents from {KB_DIR} into ChromaDB...")

    json_files = list(KB_DIR.glob("**/*.json"))
    if not json_files:
        print("Warning: No JSON files found in knowledge base!")
        return collection

    documents = []
    metadatas = []
    ids = []

    for file_path in json_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            doc_id = data.get("id") or file_path.stem
            doc_text = build_document_text(data)

            title = data.get("title") or data.get("disease_name") or data.get("symptom_name") or file_path.stem
            category = data.get("category", "general")
            source = data.get("source", "HealthAI Medical Reference")
            url = data.get("url", "https://www.who.int")
            is_emergency = str(data.get("is_emergency", False))
            is_ml_supported = str(data.get("is_ml_supported", False))

            metadata = {
                "id": doc_id,
                "title": title,
                "category": category,
                "source": source,
                "url": url,
                "is_emergency": is_emergency,
                "is_ml_supported": is_ml_supported,
                "file_path": str(file_path.relative_to(PROJECT_ROOT))
            }

            documents.append(doc_text)
            metadatas.append(metadata)
            ids.append(doc_id)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    if documents:
        # Upsert documents
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        print(f"Successfully indexed {len(documents)} medical documents into ChromaDB.")

    return collection


if __name__ == "__main__":
    coll = ingest_knowledge_base(force_reindex=True)
    print("Ingestion test complete. Total docs in vector store:", coll.count())
